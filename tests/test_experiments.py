"""Seed comparisons must consume the same frozen inputs without syncing or deploying."""

import hashlib
import json

import pytest

from wake_word_trainer import cli, experiments, pipeline
from wake_word_trainer.datasets import import_sources, inventory
from wake_word_trainer.evaluate import Report
from wake_word_trainer.project import Project, ProjectError

from .conftest import chirp, write_wav


@pytest.fixture
def source(tmp_path):
    p = Project.create(
        tmp_path / "source",
        "Hey Nova",
        collector={"url": "https://example.test", "token_file": "private", "excluded_sha256": ["a" * 64]},
        training={
            "trigger_mining": True,
            "engine": "optimized",
            "distillation": {"teachers": [{"model": "teacher.pt", "sha256": hashlib.sha256(b"teacher").hexdigest()}]},
        },
        deployment={"enabled": True, "reference_model": "reference.tflite", "command": ["unused"]},
        negatives={"speech_presets": ["mls_de"], "speech_folders": ["../speech"]},
    )
    p.path("teacher.pt").write_bytes(b"teacher")
    p.path("reference.tflite").write_bytes(b"reference")
    p.path("reference.json").write_text("{}")
    write_wav(p.recordings / "train/room/one.wav", chirp(seed=1))
    write_wav(tmp_path / "speech/negative.wav", chirp(seed=2))
    write_wav(tmp_path / "held/clip.wav", chirp(seed=3))
    spec = tmp_path / "spec.yaml"
    spec.write_text("sources: [{role: eval_positive, folder: held, session_id: test}]")
    import_sources(p, spec)
    return p


def report(*args, **kwargs):
    return Report("Hey Nova", "fixture", 1, "own", 1, 5, 0.1, 0.9, 1, 0)


def test_frozen_seeds_preserve_exclusions_provenance_and_models(source, tmp_path, monkeypatch):
    output = tmp_path / "runs"
    experiments.prepare(source, output, [5, 7], "current")
    assert source.config["training"]["distillation"]["teachers"][0]["model"] == "teacher.pt"
    assert source.config["deployment"]["enabled"]

    def train(project, downloads, **options):
        assert options["rounds"] == 0
        assert project.config["collector"] == {"url": "", "token_file": "", "excluded_sha256": ["a" * 64]}
        assert not project.config["deployment"]["enabled"] and not project.config["deployment"]["command"]
        assert project.config["training"]["trigger_mining"]
        assert project.resolve(project.config["deployment"]["reference_model"]) == source.path("reference.tflite")
        pin = project.config["training"]["distillation"]["teachers"][0]
        assert project.resolve(pin["model"]) == source.path("teacher.pt")
        assert [row.get("session_id") for row in inventory(project) if row["role"] == "eval_positive"] == ["test"]
        return report()

    monkeypatch.setattr(pipeline, "run", train)
    write_wav(source.recordings / "train/room/one.wav", chirp(seed=4))
    results = experiments.run(output, tmp_path / "shared")
    assert [r["seed"] for r in results] == [5, 7]


@pytest.mark.parametrize(
    "change", ["device", "audio", "config", "provenance", "reference.tflite", "reference.json", "teacher.pt", "speech"]
)
def test_changed_input_blocks_training(source, tmp_path, monkeypatch, change):
    output = tmp_path / "runs"
    (child,) = experiments.prepare(source, output, [5], "current")
    clip = child.recordings / "train/room/one.wav"
    if change == "device":
        clip.parent.rename(clip.parent.with_name("local"))
    elif change == "audio":
        write_wav(clip, chirp(seed=42))
    elif change == "config":
        child.config["collector"]["excluded_sha256"] = []
        child.path("wakeword.yaml").write_text(child.render_config())
    elif change == "provenance":
        child.path("dataset-import.jsonl").unlink()
    elif change == "speech":
        write_wav(tmp_path / "speech/negative.wav", chirp(seed=43))
    else:
        source.path(change).write_bytes(b"changed")
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: pytest.fail("changed inputs reached training"))
    with pytest.raises(ProjectError, match="verändert"):
        experiments.run(output, tmp_path / "shared")


@pytest.mark.parametrize(
    "name", ["negative_datasets/dinner_party_eval/x", "speech/mls_de/a.wav", "rirs/x", "background/x"]
)
def test_shared_inputs_are_bound_at_prepare(source, tmp_path, monkeypatch, name):
    shared = tmp_path / "shared"
    target = shared / name
    target.parent.mkdir(parents=True)
    target.write_bytes(b"first")
    output = tmp_path / "runs"
    experiments.prepare(source, output, [5], "current", downloads=shared)
    monkeypatch.setattr(pipeline, "run", report)
    (shared / "archives").mkdir()
    (shared / "archives/unrelated.zip").touch()
    assert len(experiments.run(output, shared)) == 1
    target.write_bytes(b"other")
    with pytest.raises(ProjectError, match="Downloads"):
        experiments.run(output, shared)


def test_shared_downloads_first_selected_on_run_cannot_change_mid_run(source, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    output = tmp_path / "runs"
    experiments.prepare(source, output, [5, 7], "current")
    target = shared / "negative_datasets/speech/training/features"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"before")

    def train(*args, **kwargs):
        target.write_bytes(b"after!")
        return report()

    monkeypatch.setattr(pipeline, "run", train)
    with pytest.raises(ProjectError, match="Downloads"):
        experiments.run(output, shared)
    assert not (output / "results.json").exists()
    assert json.loads((output / "plan.json").read_text())["downloads"]
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: pytest.fail("changed inputs reached training"))
    with pytest.raises(ProjectError, match="Downloads"):
        experiments.run(output, shared)


def test_cli_binds_explicit_downloads_before_first_seed(source, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    clip = shared / "speech/mls_de/clip.wav"
    write_wav(clip, chirp(seed=20))
    args = ["-p", str(source.root), "--downloads", str(shared), "experiment"]
    assert cli.main([*args, "prepare", "--seed", "5"]) == 0
    write_wav(clip, chirp(seed=21))
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: pytest.fail("changed inputs reached training"))
    assert cli.main([*args, "run"]) == 2
