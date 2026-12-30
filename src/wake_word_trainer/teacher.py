"""Optionaler PyTorch-Teacher mit eigenem Log-Mel-Frontend, unabhängig vom Lab."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import audio
from .gpu import lease, torch_device
from .project import Project, ProjectError

FORMAT = "wake-word-trainer-logmel-v1"


def _threads(requested: int) -> int:
    return min(requested, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else requested


@dataclass(frozen=True)
class Parameters:
    sample_rate: int = 16000
    segment_seconds: float = 1.5
    n_fft: int = 400
    hop_length: int = 160
    win_length: int = 400
    n_mels: int = 40
    fmin: float = 20.0
    fmax: float = 7600.0


def network(dropout: float = 0.2, architecture: str = "legacy_v2"):
    import torch
    import torch.nn as nn

    if architecture == "temporal_v1":

        class Block(nn.Module):
            def __init__(self, dilation):
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Conv1d(64, 64, 7, padding=3 * dilation, dilation=dilation, groups=64),
                    nn.GroupNorm(8, 64),
                    nn.SiLU(),
                    nn.Conv1d(64, 64, 1),
                )

            def forward(self, x):
                return x + self.layers(x)

        class Temporal(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = nn.Sequential(nn.Conv1d(40, 64, 5, padding=2), nn.GroupNorm(8, 64), nn.SiLU())
                self.blocks = nn.Sequential(*(Block(d) for d in (1, 2, 4, 8)))
                self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 1))

            def forward(self, samples):
                x = self.blocks(self.stem(samples.squeeze(1)))
                return self.head(torch.cat((x.mean(-1), x.amax(-1)), dim=1))

        return Temporal()
    if architecture != "legacy_v2":
        raise ProjectError("Unbekannte Teacher-Architektur")

    # Zustandsnamen und Architektur des reparierten Log-Mel-v2-Teachers.
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 24, 3, padding=1),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                nn.MaxPool2d((2, 2)),
                nn.Conv2d(24, 48, 3, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.MaxPool2d((2, 2)),
                nn.Conv2d(48, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        def forward(self, samples):
            return self.net(samples)

    return Net()


class Frontend:
    """Trainingstreue STFT-Log-Mel-Features; niemals microfrontend-MMAPs einlesen."""

    def __init__(self, params: Parameters):
        self.params = params
        if params.sample_rate != audio.RATE or params.win_length > params.n_fft:
            raise ProjectError("Teacher benötigt 16 kHz und win_length <= n_fft")
        self.length = round(params.segment_seconds * params.sample_rate)
        if self.length < params.win_length or not 0 <= params.fmin < params.fmax <= params.sample_rate / 2:
            raise ProjectError("Ungültige Log-Mel-Parameter")
        self.window = np.hanning(params.win_length).astype(np.float32)
        mels = np.linspace(
            2595 * np.log10(1 + params.fmin / 700), 2595 * np.log10(1 + params.fmax / 700), params.n_mels + 2
        )
        hz = 700 * (10 ** (mels / 2595) - 1)
        bins = np.floor((params.n_fft + 1) * hz / params.sample_rate).astype(int)
        self.filters = np.zeros((params.n_mels, params.n_fft // 2 + 1), np.float32)
        for i in range(1, params.n_mels + 1):
            left, center, right = bins[i - 1 : i + 2]
            center, right = max(center, left + 1), max(right, center + 1)
            for j in range(left, center):
                self.filters[i - 1, j] = (j - left) / float(center - left)
            for j in range(center, right):
                self.filters[i - 1, j] = (right - j) / float(right - center)

    def clip(self, samples: np.ndarray) -> np.ndarray:
        p = self.params
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(samples, p.win_length)[:: p.hop_length]
        spec = np.fft.rfft(frames * self.window[None, :], n=p.n_fft, axis=-1)
        power = (spec.real**2 + spec.imag**2).astype(np.float32)
        return np.log(np.maximum(power @ self.filters.T, 1e-10)).T.astype(np.float32)

    def windows(self, samples: np.ndarray, hop_seconds: float = 0.1) -> np.ndarray:
        if not len(samples) or not np.isfinite(samples).all():
            raise ProjectError("Leere oder ungültige Teacher-Audiodaten")
        samples = np.pad(samples, (0, max(0, self.length - len(samples))))
        last = len(samples) - self.length
        starts = list(range(0, last + 1, max(1, round(hop_seconds * self.params.sample_rate))))
        if starts[-1] != last:
            starts.append(last)
        # Überlappende Fenster teilen dieselben STFT-Frames. Nur ein nicht am
        # Frame-Raster liegendes Fenster braucht seine eigene Transformation.
        full = self.clip(samples)
        frame_count = 1 + (self.length - self.params.win_length) // self.params.hop_length
        return np.stack(
            [
                full[:, s // self.params.hop_length : s // self.params.hop_length + frame_count]
                if s % self.params.hop_length == 0
                else self.clip(samples[s : s + self.length])
                for s in starts
            ]
        )


def save(path: Path, model, params: Parameters, **metadata) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": FORMAT,
            "feature_space": "logmel",
            "features": asdict(params),
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            **metadata,
        },
        path,
    )
    path.chmod(0o600)


def import_checkpoint(source: Path, config: Path, target: Path) -> None:
    import torch
    import yaml

    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    if settings.get("data", {}).get("negative_mmap_roots"):
        raise ProjectError("Legacy-Teacher mit gemischten Feature-Räumen wird nicht als Log-Mel-Teacher importiert")
    features = dict(settings["features"])
    features["fmin"] = features.pop("fmin_hz", 20.0)
    features["fmax"] = features.pop("fmax_hz", 7600.0)
    params = Parameters(**features)
    Frontend(params)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    model = network()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    save(target, model, params, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


class Teacher:
    def __init__(self, path: Path, threads: int = 2, device: str = "auto"):
        import torch

        torch.set_num_threads(_threads(threads))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != FORMAT or checkpoint.get("feature_space") != "logmel":
            raise ProjectError("Kein portabler Log-Mel-Teacher; zuerst teacher import mit der Original-Konfiguration")
        self.train_sha256 = frozenset(checkpoint.get("train_sha256", ()))
        self.eval_sha256 = frozenset(checkpoint.get("eval_sha256", ()))
        self.strict_wake_word = checkpoint.get("strict_wake_word") is True
        self.frontend = Frontend(Parameters(**checkpoint["features"]))
        architecture = checkpoint.get("architecture", "legacy_v2")
        if architecture == "temporal_v1" and self.frontend.params.n_mels != 40:
            raise ProjectError("Temporal-Teacher benötigt 40 Mel-Bänder")
        self.model = network(architecture=architecture)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        guard = lease("teacher-initialize") if device != "cpu" else contextlib.nullcontext()
        with guard:
            self.device = torch_device(device)
            self.model.to(self.device)
        self.model.eval()
        self.metadata = {
            "model": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "feature_space": "logmel",
            "device": str(self.device),
            "architecture": architecture,
            "target_phrases": checkpoint.get("target_phrases", []),
        }

    def __call__(self, samples: np.ndarray) -> dict:
        import torch

        features = self.frontend.windows(samples)
        scores = []
        guard = lease("teacher-scoring") if self.device.type == "cuda" else contextlib.nullcontext()
        with guard, torch.inference_mode():
            for start in range(0, len(features), 128):
                batch = torch.from_numpy(features[start : start + 128]).unsqueeze(1).to(self.device)
                scores.extend(torch.sigmoid(self.model(batch)).cpu().numpy().reshape(-1).tolist())
        return {
            **self.metadata,
            "peak": float(np.max(scores)),
            "p95": float(np.quantile(scores, 0.95)),
            "windows": len(scores),
        }


def _strict_tts(project: Project, indexed: dict) -> tuple[list[Path], list[Path]]:
    """Bind each Piper WAV to the generated phrase and its actual content."""
    from .audit import transcript_matches
    from .consensus import _strict_tokens
    from .tts import _per_phrase

    root = project.path("tts")
    files = audio.wavs(root / "positive", root / "negative")
    marker = root / ".piper.json"
    if not files and not marker.exists() and not marker.is_symlink():
        return [], []
    if not marker.is_file() or marker.is_symlink():
        raise ProjectError("Strenges Teacher-Training benötigt tts/.piper.json für synthetische Quellen")
    try:
        manifest = json.loads(marker.read_text(encoding="utf-8"))
        inputs = manifest["inputs"]
        hashes = manifest["files"]
        sets = inputs["sets"]
        version = inputs["version"]
    except (OSError, ValueError, TypeError, KeyError) as err:
        raise ProjectError("Ungültiges Piper-Manifest für Teacher-Training") from err
    settings = project.config["tts"]
    expected = {
        "positive": [settings["phrases"], settings["samples"]],
        "negative": [settings["negative_phrases"], settings["negative_samples"]],
    }
    if (
        version != 1
        or sets != expected
        or inputs.get("scales") != [str(scale) for scale in settings["length_scales"]]
        or not isinstance(hashes, dict)
    ):
        raise ProjectError("Piper-Manifest passt nicht zu den konfigurierten Phrasen und Mengen")
    target = project.config["wake_word"]
    accepted = {"positive": [], "negative": []}
    remaining = set(files)
    if set(hashes) != {str(p.relative_to(root)) for p in files}:
        raise ProjectError("Fehlende oder unbekannte TTS-Dateien im Piper-Manifest")
    for role, (phrases, total) in expected.items():
        if not phrases or total <= 0:
            continue
        for i, (phrase, count) in enumerate(zip(phrases, _per_phrase(total, phrases), strict=True)):
            folder = root / role / f"{i:02d}"
            clips = audio.wavs(folder)
            if len(clips) != count:
                raise ProjectError(f"Piper-Menge stimmt nicht mit Manifest überein: {folder}")
            for clip in clips:
                row = indexed.get(str(clip.resolve()))
                if not row or hashes[str(clip.relative_to(root))] != row["sha256"] or clip.resolve() != clip:
                    raise ProjectError(f"Piper-Datei stimmt nicht mit Manifest überein: {clip}")
            remaining.difference_update(clips)
            if role == "positive" and _strict_tokens(phrase) != _strict_tokens(target):
                continue
            if role == "negative" and clips and transcript_matches(phrase, [target]):
                raise ProjectError("Aktivierungswort in synthetischen Teacher-Negativen")
            accepted[role].extend(clips)
    if remaining:
        raise ProjectError("TTS-Dateien ohne eindeutige Piper-Zuordnung")
    if audio.wavs(root / "positive") and not accepted["positive"]:
        raise ProjectError("Keine synthetische Aufnahme der kanonischen Teacher-Phrase")
    return accepted["positive"], accepted["negative"]


def training_sources(
    project: Project,
    include_corpus: bool = False,
    negative_limit: int = 6000,
    extra_positive: list[Path] | None = None,
    extra_eval_positive: list[Path] | None = None,
    *,
    strict_wake_word: bool = False,
    _directory: Path | None = None,
    downloads: Path | None = None,
) -> dict:
    """Nur WAV-Quellen: externer Holdout folgt demselben Split wie beim Student."""
    from .datasets import conflicts, digest, imported_provenance, inventory, provenance_report, validate_wav

    if negative_limit < 1:
        raise ProjectError("Teacher-Korpuslimit muss positiv sein")
    if strict_wake_word and (extra_positive or extra_eval_positive):
        raise ProjectError("Strenges Teacher-Training erlaubt keine ungeprüften Zusatzordner")
    for folder in [*(extra_positive or []), *(extra_eval_positive or [])]:
        if not folder.is_dir() or not audio.wavs(folder):
            raise ProjectError(f"Zusätzliche Teacher-Quelle fehlt oder ist leer: {folder}")
    # Reuse the project's content cache and explicit import provenance, but
    # evaluate conflicts in the roles actually selected for this Teacher.
    inventory_rows = inventory(project, rehash=strict_wake_word)
    indexed = {str(Path(row["path"]).resolve()): row for row in inventory_rows}
    provenance = imported_provenance(project)
    imported_hashes = {}
    for target, sha in provenance:
        imported_hashes.setdefault(target, set()).add(sha)
    sources = {
        "train_positive": audio.wavs(project.recordings / "train", *(extra_positive or [])),
        "train_negative": audio.wavs(project.recordings / "negative" / "train"),
        "eval_positive": audio.wavs(project.recordings / "eval", *(extra_eval_positive or [])),
        "eval_negative": audio.wavs(project.recordings / "negative" / "eval"),
    }
    if strict_wake_word and not all(sources.values()):
        raise ProjectError("Strenger Teacher benötigt reale positive und negative Aufnahmen in Training und Bewertung")
    reserved = []
    if include_corpus:
        from .features import _holdout, speech_clips

        hashes = {row["path"]: row["sha256"] for row in indexed.values()}
        sources["train_positive"] += audio.wavs(project.recordings / "hard")
        minimum = float(project.config["tts"]["min_positive_duration_seconds"])
        if strict_wake_word:
            positive, negative = _strict_tts(project, indexed)
        else:
            positive = audio.wavs(project.path("tts", "positive"))
            negative = audio.wavs(project.path("tts", "negative"))
        sources["train_positive"] += [p for p in positive if len(audio.read(p)) / audio.RATE >= minimum]
        sources["train_negative"] += negative
        for key in ("speech_folders", "background_folders"):
            if strict_wake_word and key == "speech_folders":
                paths = speech_clips(project, downloads or project.downloads)
            else:
                paths = audio.wavs(*[project.resolve(p) for p in project.config["negatives"][key]])
                cap = int(project.config["negatives"]["speech_clips"]) if key == "speech_folders" else 0
                if 0 < cap < len(paths):
                    paths = [paths[int(i * len(paths) / cap)] for i in range(cap)]
            originals = paths
            if strict_wake_word:
                # Downloaded speech presets are outside the ordinary inventory.
                for path in originals:
                    if str(path) not in hashes:
                        hashes[str(path)] = digest(path)
            paths, validation, test = _holdout(originals, float(project.config["negatives"]["eval_share"]), hashes)
            if len(paths) > negative_limit:
                paths = [paths[int(i * len(paths) / negative_limit)] for i in range(negative_limit)]
            if strict_wake_word:
                # _holdout chooses a single representative per hash. Restore
                # every selected origin for the group checks before deduplication.
                used = {hashes[str(path)] for path in paths}
                held = {hashes[str(path)] for path in validation + test}
                paths = [p for p in originals if hashes[str(p)] in used]
                reserved.extend(p for p in originals if hashes[str(p)] in held)
            sources["train_negative"] += paths
    # Check every selected origin before content deduplication; an alias must
    # not conceal a group overlap. External Teacher-only paths use the same
    # target+hash ledger binding as ordinary imported recordings.
    items = []
    seen_paths = set()
    changed = []
    excluded = set(project.config["collector"].get("excluded_sha256", []))
    synthetic = {r["sha256"] for r in inventory_rows if r["role"].startswith("synthetic_")}
    for role, paths in {**sources, "eval_reserved_negative": reserved}.items():
        for path in paths:
            target = str(path.resolve())
            if (role, target) in seen_paths:
                continue
            seen_paths.add((role, target))
            validate_wav(path)
            sha = indexed[target]["sha256"] if target in indexed else digest(path)
            item = {"path": str(path), "role": role, "sha256": sha, **provenance.get((target, sha), {})}
            if strict_wake_word:
                if sha in excluded:
                    raise ProjectError(f"Teacher-Quelle in collector.excluded_sha256: {path}")
                if path.is_relative_to(project.recordings) and (sha in synthetic or str(path) != target):
                    raise ProjectError(f"Keine eindeutige reale Teacher-Aufnahme: {path}")
                samples = audio.read(path)
                if not len(samples) or not np.isfinite(samples).all():
                    raise ProjectError(f"Leere oder ungültige Teacher-Audiodaten: {path}")
                item["pcm_sha256"] = hashlib.sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest()
            items.append(item)
            if imported_hashes.get(target, {sha}) != {sha}:
                changed.append({"reason": "import_changed", "path": str(path)})
    issues = conflicts(items) + changed
    if strict_wake_word:
        # A rewrapped WAV can have the same decoded signal under a different file hash.
        decoded = [{"sha256": item["pcm_sha256"], "role": item["role"]} for item in items]
        issues.extend({**issue, "identity": "pcm_sha256"} for issue in conflicts(decoded))
    report = {
        "scope": "teacher_selected_sources_before_content_deduplication",
        "files": len(items),
        "issues": issues,
        "provenance": provenance_report(items, issues),
    }
    directory = _directory or (
        project.path("teacher", "strict-preflight") if strict_wake_word else project.path("teacher")
    )
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in (
        ("dataset-manifest.jsonl", "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)),
        ("dataset-check.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n"),
    ):
        target = directory / name
        target.write_text(body, encoding="utf-8")
        target.chmod(0o600)
    if issues:
        detail = f"{issues[0]['reason']} ({len(issues)})" if _directory else str(directory / "dataset-check.json")
        raise ProjectError(
            "Teacher-Training verweigert: Konflikte in verschiedenen Datenrollen, "
            "Training/Bewertung-Überschneidungen oder veränderte Importe; "
            f"{detail}"
        )
    seen = set()
    result = {}
    for role in sources:
        result[role] = []
    for item in items:
        if item["role"] not in result:
            continue  # External validation/test files protect the split and never enter the optimizer or real metrics.
        identity = (item["role"], item["sha256"])
        if identity not in seen:
            seen.add(identity)
            result[item["role"]].append(Path(item["path"]))
    return result


def source_balance(
    project: Project,
    sources: dict,
    extra_positive: list[Path] | None = None,
    extra_positive_weight: float = 3.0,
    *,
    downloads: Path | None = None,
) -> tuple[np.ndarray, float, dict]:
    """Fester Anteil pro Quelle statt Verdünnung eigener Mikrofonaufnahmen."""
    from collections import Counter

    from .recordings import LOCAL

    paths = sources["train_positive"] + sources["train_negative"]
    groups = []
    speech = [project.resolve(p).resolve() for p in project.config["negatives"]["speech_folders"]]
    speech.extend(
        ((downloads or project.downloads) / "speech" / p).resolve()
        for p in project.config["negatives"]["speech_presets"]
    )
    for index, path in enumerate(paths):
        positive = index < len(sources["train_positive"])
        if positive and any(path.is_relative_to(folder) for folder in extra_positive or []):
            group = "teacher_extra_positive"
        elif path.is_relative_to(project.path("tts")):
            group = "tts" if positive else "tts_negative"
        elif path.is_relative_to(project.recordings):
            if positive:
                group = "own_hard" if path.is_relative_to(project.recordings / "hard") else "own"
            else:
                group = "own_negative" if path.parent.name == LOCAL else "satellite_negative"
        else:
            group = (
                "speech_extra"
                if any(path.resolve().is_relative_to(folder) for folder in speech)
                else "background_negative"
            )
        groups.append(group)
    counts = Counter(groups)
    configured = {**project.config["training"]["weights"], "teacher_extra_positive": extra_positive_weight}
    weights = np.array([float(configured[g]) / counts[g] for g in groups], dtype=np.float64)
    positive_mass = weights[: len(sources["train_positive"])].sum()
    negative_mass = weights[len(sources["train_positive"]) :].sum()
    if positive_mass <= 0 or negative_mass <= 0:
        raise ProjectError("Teacher-Sampling benötigt positive und negative Quellgewichte")
    return weights, float(negative_mass / positive_mass), dict(counts)


def training_window(
    project: Project, path: Path, samples: np.ndarray, length: int, seed: int, split: str, truth: float
) -> np.ndarray:
    # Bei Satellitenclips liegt der auslösende Laut am Ende des Ringpuffers.
    # Zufällig davor abzuschneiden würde genau den schwierigen Fall entfernen.
    external = not path.is_relative_to(project.recordings) and not path.is_relative_to(project.path("tts"))
    if split == "train" and not truth and external and len(samples) > length:
        clip_seed = int.from_bytes(hashlib.sha256(path.read_bytes()).digest()[:4], "big") ^ seed
        start = int(np.random.default_rng(clip_seed).integers(0, len(samples) - length + 1))
        samples = samples[start : start + length]
    else:
        samples = samples[-length:]
    return np.pad(samples, (0, max(0, length - len(samples))))


@contextlib.contextmanager
def _candidate(project: Project):
    root = project.path("teacher")
    root.mkdir(parents=True, exist_ok=True)
    target = root / "candidate"
    if target.exists() or target.is_symlink():
        raise ProjectError(f"Teacher-Kandidat existiert bereits: {target}")
    with tempfile.TemporaryDirectory(dir=root, prefix=".candidate-") as work:
        directory = Path(work)
        yield directory
        # A concurrent successful run has a nonempty directory. rename cannot
        # replace that candidate, and partial runs never expose a checkpoint.
        try:
            directory.rename(target)
        except OSError as err:
            raise ProjectError(f"Teacher-Kandidat konnte nicht veröffentlicht werden: {target}") from err


def _checked_audio(path: Path, hashes: dict) -> np.ndarray:
    from .datasets import digest

    samples = audio.read(path)
    if digest(path) != hashes[str(path)] or not len(samples) or not np.isfinite(samples).all():
        raise ProjectError(f"Teacher-Quelle seit der Prüfung verändert oder ungültig: {path}")
    return samples


def _evaluate_candidate(target: Path, sources: dict, hashes: dict) -> dict:
    """Measure complete recordings only after the fixed final epoch."""
    scorer = Teacher(target, device="cpu")
    rows = []
    for role in ("eval_positive", "eval_negative"):
        for path in sources[role]:
            result = scorer(_checked_audio(path, hashes))
            peak = result.get("peak")
            if (
                isinstance(peak, bool)
                or not isinstance(peak, (float, int))
                or not np.isfinite(peak)
                or not 0 <= peak <= 1
            ):
                raise ProjectError(f"Ungültiger Teacher-Prüfwert: {path}")
            rows.append({"role": role, "sha256": hashes[str(path)], "device": path.parent.name, "peak": peak})
    positive = [row["peak"] for row in rows if row["role"] == "eval_positive"]
    negative = [row["peak"] for row in rows if row["role"] == "eval_negative"]
    check = json.loads((target.parent / "dataset-check.json").read_text(encoding="utf-8"))
    return {
        "teacher_sha256": scorer.metadata["sha256"],
        "target_phrases": scorer.metadata["target_phrases"],
        "scope": "real_eval_full_clip_peak_after_fixed_epochs",
        "provenance": check["provenance"],
        "threshold": 0.5,
        "positives": len(positive),
        "negatives": len(negative),
        "min_positive_peak": min(positive),
        "max_negative_peak": max(negative),
        "false_accepts": sum(value >= 0.5 for value in negative),
        "false_rejects": sum(value < 0.5 for value in positive),
        "clips": rows,
    }


def train(
    project: Project,
    epochs: int = 30,
    batch_size: int = 128,
    seed: int = 1337,
    device: str = "auto",
    include_corpus: bool = False,
    negative_limit: int = 6000,
    initial_model: Path | None = None,
    balanced_sources: bool = False,
    architecture: str = "legacy_v2",
    learning_rate: float = 0.001,
    extra_positive: list[Path] | None = None,
    extra_eval_positive: list[Path] | None = None,
    extra_positive_weight: float = 3.0,
    target_phrases: list[str] | None = None,
    *,
    strict_wake_word: bool = False,
    inherited_fd: int | None = None,
    downloads: Path | None = None,
) -> Path:
    if not np.isfinite(learning_rate) or not 0 < learning_rate <= 0.01:
        raise ProjectError("Teacher-Lernrate muss größer null und höchstens 0,01 sein")
    if not np.isfinite(extra_positive_weight) or extra_positive_weight <= 0:
        raise ProjectError("Zusätzlicher Teacher-Positivanteil muss positiv sein")
    if strict_wake_word:
        from .consensus import _strict_tokens

        canonical = project.config["wake_word"]
        if not _strict_tokens(canonical) or (
            target_phrases and any(_strict_tokens(phrase) != _strict_tokens(canonical) for phrase in target_phrases)
        ):
            raise ProjectError("Strenger Teacher benötigt ausschließlich die kanonische Projektphrase")
        if initial_model is not None or epochs < 1 or batch_size < 1:
            raise ProjectError("Strenger Teacher benötigt einen frischen Lauf mit positiver Epochen- und Batchgröße")
        target_phrases = [canonical]
    with _candidate(project) if strict_wake_word else contextlib.nullcontext() as candidate:
        sources = training_sources(
            project,
            include_corpus,
            negative_limit,
            extra_positive,
            extra_eval_positive,
            strict_wake_word=strict_wake_word,
            _directory=candidate,
            downloads=downloads,
        )
        for split in ("train", "eval"):
            if not sources[f"{split}_positive"] or not sources[f"{split}_negative"]:
                raise ProjectError(f"Teacher benötigt positive und negative Aufnahmen in {split}")
        lease_args = {} if inherited_fd is None else {"inherited_fd": inherited_fd}
        guard = lease("teacher-training", **lease_args) if device != "cpu" else contextlib.nullcontext()
        with guard:
            result = _train(
                project,
                epochs,
                batch_size,
                seed,
                torch_device(device),
                include_corpus,
                negative_limit,
                initial_model,
                balanced_sources,
                architecture,
                learning_rate,
                extra_positive,
                extra_eval_positive,
                extra_positive_weight,
                target_phrases,
                sources=sources,
                candidate=candidate,
                downloads=downloads,
            )
    return project.path("teacher", "candidate", "model.pt") if strict_wake_word else result


def _train(
    project: Project,
    epochs: int,
    batch_size: int,
    seed: int,
    device,
    include_corpus: bool = False,
    negative_limit: int = 6000,
    initial_model: Path | None = None,
    balanced_sources: bool = False,
    architecture: str = "legacy_v2",
    learning_rate: float = 0.001,
    extra_positive: list[Path] | None = None,
    extra_eval_positive: list[Path] | None = None,
    extra_positive_weight: float = 3.0,
    target_phrases: list[str] | None = None,
    *,
    sources: dict,
    candidate: Path | None = None,
    downloads: Path | None = None,
) -> Path:
    """Geprüfte Labels; Holdouts bleiben aus dem Optimierer. GPU ausdrücklich wählbar."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    torch.set_num_threads(_threads(4))
    torch.manual_seed(seed)
    frontend = Frontend(Parameters())
    model = network(0.25, architecture).to(device)
    print(f"Teacher-Gerät: {device}; Quellenprüfung vor Geräteinitialisierung abgeschlossen", flush=True)
    if initial_model is not None:
        checkpoint = torch.load(initial_model, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("format") != FORMAT
            or checkpoint.get("feature_space") != "logmel"
            or checkpoint.get("features") != asdict(frontend.params)
            or checkpoint.get("architecture", "legacy_v2") != architecture
        ):
            raise ProjectError("Initialer Teacher hat inkompatible Log-Mel-Parameter")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    print(f"Teacher training device: {device}", flush=True)

    directory = candidate or project.path("teacher")
    hashes = {}
    metadata = {}
    if candidate is not None:
        for line in (directory / "dataset-manifest.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            hashes[row["path"]] = row["sha256"]
        metadata["strict_wake_word"] = True
        for split in ("train", "eval"):
            paths = sources[f"{split}_positive"] + sources[f"{split}_negative"]
            metadata[f"{split}_sha256"] = sorted(hashes[str(path)] for path in paths)

    def dataset(split):
        positives = sources[f"{split}_positive"]
        negatives = sources[f"{split}_negative"]
        if not positives or not negatives:
            raise ProjectError(f"Teacher benötigt positive und negative Aufnahmen in {split}")
        # Für diese erste portable Variante: ein vollständiges Fenster pro Clip.
        # Die Bewertung prüft dagegen alle gleitenden Fenster.
        features, labels = [], []
        for truth, paths in ((1.0, positives), (0.0, negatives)):
            for index, path in enumerate(paths, 1):
                if index % 1000 == 0:
                    print(f"Teacher-Features: {split}, Klasse {int(truth)}, {index}/{len(paths)} (CPU)", flush=True)
                samples = _checked_audio(path, hashes) if candidate is not None else audio.read(path)
                samples = training_window(project, path, samples, frontend.length, seed, split, truth)
                features.append(frontend.clip(samples))
                labels.append(truth)
        return TensorDataset(
            torch.from_numpy(np.stack(features)).unsqueeze(1), torch.tensor(labels, dtype=torch.float32).reshape(-1, 1)
        ), len(negatives) / len(positives)

    training, ratio = dataset("train")
    validation = None if candidate is not None else dataset("eval")[0]
    sampler, group_counts = None, {}
    if balanced_sources:
        weights, ratio, group_counts = source_balance(
            project, sources, extra_positive, extra_positive_weight, downloads=downloads
        )
        sampler = WeightedRandomSampler(
            weights, len(training), replacement=True, generator=torch.Generator().manual_seed(seed)
        )
    source_report = {role: [str(p) for p in paths] for role, paths in sources.items()}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "training-sources.json").write_text(json.dumps(source_report, indent=2))
    print(f"Teacher-Quellen: { {role: len(paths) for role, paths in sources.items()} }", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio], device=device))
    target = directory / "model.pt"
    best, stale, history = float("inf"), 0, []
    for epoch in range(epochs):
        model.train()
        train_total = 0.0
        for features, labels in DataLoader(
            training, batch_size=batch_size, shuffle=sampler is None, sampler=sampler, pin_memory=device.type == "cuda"
        ):
            features, labels = features.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            train_loss = criterion(model(features), labels)
            if candidate is not None:
                train_total += float(train_loss.detach()) * len(labels)
            train_loss.backward()
            optimizer.step()
        model.eval()
        if validation is None:
            loss = train_total / len(training)
            if not np.isfinite(loss):
                raise ProjectError("Nicht endlicher Teacher-Trainingsverlust")
            history.append({"epoch": epoch + 1, "training_loss": loss})
            print(f"Teacher: Epoche {epoch + 1}/{epochs}, Trainingsverlust {loss:.4f}", flush=True)
            if epoch + 1 < epochs:
                continue
        else:
            total = 0.0
            with torch.inference_mode():
                for features, labels in DataLoader(validation, batch_size=batch_size, pin_memory=device.type == "cuda"):
                    features, labels = features.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                    total += float(criterion(model(features), labels)) * len(labels)
            loss = total / len(validation)
            history.append({"epoch": epoch + 1, "validation_loss": loss})
            print(f"Teacher: Epoche {epoch + 1}/{epochs}, Prüfloss {loss:.4f}", flush=True)
        if validation is None or loss < best:
            best, stale = loss, 0
            save(
                target,
                model,
                frontend.params,
                seed=seed,
                history=history,
                training_device=str(device),
                source_counts={role: len(paths) for role, paths in sources.items()},
                include_corpus=include_corpus,
                balanced_sources=balanced_sources,
                group_counts=group_counts,
                target_phrases=list(
                    dict.fromkeys(target_phrases or [project.config["wake_word"], *project.config["tts"]["phrases"]])
                ),
                learning_rate=learning_rate,
                architecture=architecture,
                negative_window_policy="owned_tail_external_random_v1",
                initial_sha256=hashlib.sha256(initial_model.read_bytes()).hexdigest() if initial_model else None,
                **metadata,
            )
        else:
            stale += 1
        if stale >= 6:
            break
    (directory / "training.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if candidate is not None:
        report = _evaluate_candidate(target, sources, hashes)
        (directory / "evaluation.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    return target
