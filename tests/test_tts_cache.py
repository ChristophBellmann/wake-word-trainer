"""Piper cache identity, migration and failure behavior with synthetic WAVs."""

import subprocess
from pathlib import Path

import pytest

from wake_word_trainer import audio, tts
from wake_word_trainer.project import Project, ProjectError

from .conftest import chirp, write_wav


@pytest.fixture
def project(tmp_path):
    p = Project.create(
        tmp_path / "project",
        "Hey Nova",
        tts={
            "voices": ["model.onnx"],
            "phrases": ["hey nova", "hey noova"],
            "samples": 4,
            "negative_phrases": ["hey nora"],
            "negative_samples": 1,
        },
    )
    p.path("model.onnx").write_bytes(b"voice")
    p.path("model.onnx.json").write_text("{}")
    return p


def piper(command, check):
    folder = Path(command[command.index("--output-dir") + 1])
    for i in range(int(command[command.index("--max-samples") + 1])):
        write_wav(folder / f"{i:06d}.wav", chirp(seed=sum(command[3].encode()) + i))
    return subprocess.CompletedProcess(command, 0)


def test_changed_phrases_replace_same_count_and_remove_surplus(project):
    assert tts.generate(project, runner=piper) == (4, 1)
    sample = project.path("tts/positive/00/000000.wav")
    old = sample.read_bytes()
    project.config["tts"]["phrases"].reverse()
    assert tts.generate(project, runner=piper) == (4, 1)
    assert sample.read_bytes() != old
    project.config["tts"].update(phrases=["hey nova"], samples=1, negative_phrases=[])
    assert tts.generate(project, runner=piper) == (1, 0)
    assert audio.wavs(project.path("tts")) == [sample]
    assert sample.read_bytes() == old
    project.config["tts"]["samples"] = 0
    assert tts.generate(project, runner=piper) == (0, 0)
    assert not audio.wavs(project.path("tts"))


def test_unmarked_cache_is_preserved_outside_training_and_imports_stay_active(project):
    target = project.path("tts/positive")
    legacy = target / "00/000000.wav"
    write_wav(legacy, chirp(seed=0))
    write_wav(target / "00/000001.wav", chirp(seed=1))
    write_wav(target / "99/000000.wav", chirp(seed=2))
    (target / "99/note.txt").write_text("keep")
    imported = target / "imported.wav"
    original = write_wav(imported, chirp(seed=3))
    assert tts.generate(project, runner=piper) == (4, 1)
    assert len(audio.wavs(target)) == 5
    assert not (target / "99").exists()
    (archived,) = project.root.glob(".tts-previous-*")
    assert (archived / "positive/99/note.txt").read_text() == "keep"
    assert (archived / "positive/00/000000.wav").read_bytes() != legacy.read_bytes()
    tts.generate(project, force=True, runner=piper)
    assert imported.read_bytes() == original


@pytest.mark.parametrize("change", ["voice", "config", "speed", "negative", "corrupted", "extra", "force"])
def test_cache_requires_matching_inputs_and_outputs(project, change):
    tts.generate(project, runner=piper)
    target = project.path("tts/positive/00")
    if change == "voice":
        project.path("model.onnx").write_bytes(b"other")
    elif change == "config":
        project.path("model.onnx.json").write_text('{"voice":2}')
    elif change == "speed":
        project.config["tts"]["length_scales"] = [1.25]
    elif change == "negative":
        project.config["tts"]["negative_phrases"] = ["hey nina"]
    elif change == "corrupted":
        (target / "000000.wav").write_bytes(b"bad")
    elif change == "extra":
        write_wav(target / "000003.wav", chirp())
    calls = []

    def run(command, check):
        calls.append(command[3])
        return piper(command, check)

    tts.generate(project, runner=run, force=change == "force")
    assert calls
    assert len(audio.wavs(target)) == 2
    calls.clear()
    tts.generate(project, runner=run)
    assert not calls


@pytest.mark.parametrize("failure", ["nonzero", "incomplete", "invalid"])
def test_second_class_failure_keeps_entire_previous_generation(project, failure):
    tts.generate(project, runner=piper)
    previous = {p: p.read_bytes() for p in project.path("tts").rglob("*") if p.is_file()}
    project.config["tts"]["phrases"] = ["nova"]

    def fail_negative(command, check):
        if command[3] != "hey nora":
            return piper(command, check)
        if failure == "invalid":
            folder = Path(command[command.index("--output-dir") + 1])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "000000.wav").write_bytes(b"broken")
        return subprocess.CompletedProcess(command, int(failure == "nonzero"))

    with pytest.raises(ProjectError):
        tts.generate(project, runner=fail_negative)
    assert {p: p.read_bytes() for p in project.path("tts").rglob("*") if p.is_file()} == previous
    assert not list(project.root.glob(".tts-previous-*"))


def test_symlinked_destination_is_never_replaced(project, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    project.path("tts").symlink_to(other, target_is_directory=True)
    with pytest.raises(ProjectError, match="directories"):
        tts.generate(project, runner=piper, force=True)
    assert project.path("tts").is_symlink()
    assert not list(other.iterdir())
