"""Getrennte Seed-Läufe auf einem eingefrorenen Datenbestand, ohne Rollout."""

from __future__ import annotations

import hashlib
import json
import shutil
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from .datasets import digest, inventory, preflight, provenance_fields
from .mining import reference_model
from .project import Project, ProjectError


def _inputs(project: Project) -> str:
    # Role and audio alone cannot distinguish a satellite from a local clip.
    rows = []
    for row in inventory(project):
        if row["role"] in {"unlabelled", "derived_positive"}:
            continue
        path = Path(row["path"])
        if path.is_relative_to(project.recordings) or path.is_relative_to(project.path("tts")):
            path = path.relative_to(project.root)
        else:
            path = path.resolve()
        rows.append((row["role"], str(path), row["sha256"], provenance_fields(row)))
    marker = project.path("tts", ".piper.json")
    models = [digest(marker) if marker.is_file() else None]
    if project.config["training"]["trigger_mining"]:
        model = reference_model(project)
        manifest = model.with_suffix(".json")
        models.extend([digest(model), digest(manifest) if manifest.is_file() else None])
    for pin in project.config["training"]["distillation"]["teachers"]:
        teacher = project.resolve(pin["model"])
        if not teacher.is_file() or digest(teacher) != pin["sha256"]:
            raise ProjectError(f"Teacher fehlt oder wurde verändert: {teacher}")
        models.append(pin["sha256"])
    return hashlib.sha256(json.dumps([sorted(rows), models], sort_keys=True).encode()).hexdigest()


def _downloads(project: Project, root: Path, cache: dict) -> str:
    """Bind the shared inputs actually used, excluding archives and unrelated speech presets."""
    negatives = project.config["negatives"]
    roots = [root / "rirs", root / "background"]
    roots.extend(root / "speech" / name for name in negatives["speech_presets"])
    roots.extend(root / "negative_datasets" / name for name in {*negatives["feature_sets"], "dinner_party_eval"})
    signature = hashlib.sha256()
    for folder in sorted(roots):
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            # The feature sets can span tens of GB. Reuse unchanged digests within one run.
            st = path.stat()
            key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            if key not in cache:
                cache[key] = digest(path)
            signature.update(json.dumps([str(path.relative_to(root)), cache[key]]).encode())
    return signature.hexdigest()


def _copy_imports(project: Project, child: Project) -> None:
    ledger = project.path("dataset-import.jsonl")
    if ledger.is_file():
        with child.path(ledger.name).open("w", encoding="utf-8") as out:
            for line in ledger.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                path = Path(row["target"])
                if path.is_relative_to(project.recordings) or path.is_relative_to(project.path("tts")):
                    row["target"] = str(child.root / path.relative_to(project.root))
                out.write(json.dumps(row) + "\n")
        child.path(ledger.name).chmod(0o600)


def prepare(
    project: Project, output: Path, seeds: list[int], profile: str, downloads: Path | None = None
) -> list[Project]:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ProjectError("Mindestens ein Seed, ohne Wiederholungen, erforderlich")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ProjectError("Seeds müssen ganze Zahlen in 0..4294967295 sein")
    output.mkdir(parents=True, exist_ok=True)
    projects = []
    for seed in seeds:
        root = output / f"{profile}_seed{seed}"
        if root.exists():
            raise ProjectError(f"Experiment existiert bereits: {root}")
    dataset = preflight(project)
    inputs = _inputs(project)
    shared = downloads or project.downloads
    binding = _downloads(project, shared, {}) if downloads is not None or shared.is_dir() else None
    for seed in seeds:
        child = Project((output / f"{profile}_seed{seed}").resolve(), deepcopy(project.config))
        child.config["collector"].update(url="", token_file="")
        for key in ("folders", "hard_folders", "negative_folders"):
            child.config["recordings"][key] = []
        child.config["tts"]["voices"] = []
        child.config["training"].update(seed=seed, model_profile=profile, mining_rounds=0)
        reference = str(reference_model(project)) if child.config["training"]["trigger_mining"] else ""
        child.config["deployment"] = {
            "enabled": False,
            "reference_model": reference,
            "command": [],
            "compare_only": True,
        }
        for pin in child.config["training"]["distillation"]["teachers"]:
            pin["model"] = str(project.resolve(pin["model"]))
        for section, keys in (
            ("negatives", ("speech_folders", "background_folders")),
            ("augmentation", ("background_folders", "rir_folders")),
        ):
            for key in keys:
                child.config[section][key] = [str(project.resolve(p).resolve()) for p in project.config[section][key]]
        child.validate()
        child.root.mkdir()
        for folder in ("recordings", "tts"):
            source = project.path(folder)
            if source.is_dir():
                shutil.copytree(source, child.path(folder))
        _copy_imports(project, child)
        child.path("wakeword.yaml").write_text(child.render_config(), encoding="utf-8")
        child.path("dataset-origin.json").write_text(
            json.dumps(
                {
                    "project": str(project.root),
                    "seed": seed,
                    "profile": profile,
                    "dataset": dataset,
                    "inputs": inputs,
                    "config": digest(child.path("wakeword.yaml")),
                },
                indent=2,
            )
        )
        projects.append(child)
    plan = {"projects": [str(p.root) for p in projects], "downloads": binding}
    (output / "plan.json").write_text(json.dumps(plan, indent=2))
    return projects


def run(output: Path, downloads: Path, log=print) -> list[dict]:
    from .pipeline import run as train

    path = output / "plan.json"
    plan = json.loads(path.read_text())
    cache = {}

    def verify(project: Project, origin: dict):
        if digest(project.path("wakeword.yaml")) != origin.get("config") or _inputs(project) != origin.get("inputs"):
            raise ProjectError("Experimentdaten oder Konfiguration verändert, bitte neu vorbereiten")
        current = _downloads(project, downloads, cache)
        if plan["downloads"] is None:
            # Shared downloads can first be supplied to 'experiment run'.
            plan["downloads"] = current
            path.write_text(json.dumps(plan, indent=2))
        if current != plan["downloads"]:
            raise ProjectError("Gemeinsam genutzte Downloads seit der Vorbereitung verändert")

    results = []
    for folder in plan["projects"]:
        project = Project.load(folder)
        if project.config["deployment"]["enabled"]:
            raise ProjectError("Experiment darf keinen automatischen Rollout aktivieren")
        origin = json.loads(project.path("dataset-origin.json").read_text())
        verify(project, origin)
        log(f"Experiment: {project.root.name}")
        report = train(project, downloads, rounds=0, log=log)
        verify(project, origin)
        results.append({"project": folder, "seed": project.config["training"]["seed"], "report": asdict(report)})
        (output / "results.json").write_text(json.dumps(results, indent=2))
    return results
