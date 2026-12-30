"""Canonical teacher candidates keep real holdouts out of all training decisions."""

import contextlib
import json
from pathlib import Path

import numpy as np
import pytest

from wake_word_trainer import audio, teacher, tts
from wake_word_trainer.datasets import digest
from wake_word_trainer.project import Project, ProjectError

from .conftest import chirp, write_wav
from .test_teacher_provenance import record_origin, reject_runtime
from .test_tts_cache import piper


@pytest.fixture
def real(tmp_path):
    project = Project.create(
        tmp_path / "p",
        "Hey Nova",
        tts={
            "voices": ["voice.onnx"],
            "phrases": ["hey noova", "HEY NOVA!", "hey növa"],
            "samples": 6,
            "negative_phrases": ["hey nora"],
            "negative_samples": 1,
        },
    )
    project.path("voice.onnx").write_bytes(b"voice")
    project.path("voice.onnx.json").write_text("{}")
    for seed, folder in enumerate(("train", "negative/train", "eval", "negative/eval"), 1):
        write_wav(project.recordings / folder / "room/clip.wav", chirp(seconds=1.9, seed=seed))
    return project


def strict_sources(project):
    return teacher.training_sources(project, include_corpus=True, strict_wake_word=True)


def test_strict_selects_only_the_manifest_bound_canonical_phrase(real):
    tts.generate(real, runner=piper)
    chosen = strict_sources(real)
    assert chosen["train_positive"] == [
        real.recordings / "train/room/clip.wav",
        *audio.wavs(real.path("tts/positive/01")),
    ]
    assert chosen["train_negative"] == [
        real.recordings / "negative/train/room/clip.wav",
        *audio.wavs(real.path("tts/negative/00")),
    ]
    assert chosen["eval_positive"] == [real.recordings / "eval/room/clip.wav"]
    assert chosen["eval_negative"] == [real.recordings / "negative/eval/room/clip.wav"]
    assert len(teacher.training_sources(real, include_corpus=True)["train_positive"]) == 7


@pytest.mark.parametrize("damage", ["marker", "stale", "add", "remove", "remove_all", "modify", "wrong_phrase"])
def test_strict_rejects_unverifiable_piper_sources(real, damage):
    tts.generate(real, runner=piper)
    marker = real.path("tts/.piper.json")
    if damage == "marker":
        marker.unlink()
    elif damage == "stale":
        real.config["tts"]["phrases"].reverse()
    elif damage == "add":
        write_wav(real.path("tts/positive/other.wav"), chirp(seed=44))
    elif damage == "remove":
        real.path("tts/positive/01/000001.wav").unlink()
    elif damage == "remove_all":
        for path in audio.wavs(real.path("tts")):
            path.unlink()
    elif damage == "modify":
        write_wav(real.path("tts/positive/01/000001.wav"), chirp(seed=45))
    else:
        real.config["tts"]["negative_phrases"] = ["say Hey Nova please"]
        tts.generate(real, runner=piper)
    with pytest.raises(ProjectError, match=r"Piper|piper|TTS|Aktivierungswort"):
        strict_sources(real)


@pytest.mark.parametrize("role", ["train", "eval", "negative/train", "negative/eval"])
def test_real_classes_are_required_even_with_a_corpus(real, role, monkeypatch):
    tts.generate(real, runner=piper)
    (real.recordings / role / "room/clip.wav").unlink()
    reject_runtime(monkeypatch)
    with pytest.raises(ProjectError, match="reale positive"):
        teacher.train(real, strict_wake_word=True, include_corpus=True)
    assert not real.path("teacher/candidate").exists()


@pytest.mark.parametrize("role", ["train", "eval", "negative/train", "negative/eval"])
def test_disputed_hash_never_enters_a_candidate(real, role, monkeypatch):
    real.config["collector"]["excluded_sha256"] = [digest(real.recordings / role / "room/clip.wav")]
    reject_runtime(monkeypatch)
    with pytest.raises(ProjectError, match="excluded_sha256"):
        teacher.train(real, strict_wake_word=True)


def test_synthetic_copy_cannot_pass_as_a_real_holdout(real):
    tts.generate(real, runner=piper)
    (real.recordings / "eval/room/clip.wav").write_bytes(real.path("tts/positive/00/000001.wav").read_bytes())
    with pytest.raises(ProjectError, match="reale Teacher-Aufnahme"):
        teacher.training_sources(real, strict_wake_word=True)


def test_audio_in_a_different_container_cannot_cross_the_holdout(real):
    from scipy.io import wavfile

    original = real.recordings / "train/room/clip.wav"
    held = real.recordings / "eval/room/clip.wav"
    wavfile.write(held, audio.RATE, audio.read(original))
    assert digest(held) != digest(original)
    assert np.array_equal(audio.read(original), audio.read(held))
    with pytest.raises(ProjectError, match="Training/Bewertung"):
        strict_sources(real)


def test_known_recording_groups_do_not_cross_the_split(real):
    for role in ("train", "eval"):
        record_origin(real, real.recordings / role / "room/clip.wav", f"{role}_positive", session_id="shared")
    with pytest.raises(ProjectError, match="Training/Bewertung"):
        strict_sources(real)


def test_external_student_holdout_cannot_reenter_training_through_another_folder(real):
    from wake_word_trainer.features import _holdout

    folder = real.path("speech")
    real.config["negatives"]["speech_folders"] = [str(folder)]
    for i in range(5):
        write_wav(folder / f"{i}.wav", chirp(seed=100 + i))
    _, held, _ = _holdout(audio.wavs(folder), real.config["negatives"]["eval_share"])
    chosen = strict_sources(real)
    assert not set(held).intersection(chosen["train_negative"])
    assert chosen["eval_negative"] == [real.recordings / "negative/eval/room/clip.wav"]
    (real.recordings / "negative/train/room/clip.wav").write_bytes(held[0].read_bytes())
    with pytest.raises(ProjectError, match="Training/Bewertung"):
        strict_sources(real)


def test_external_alias_cannot_hide_overlap_with_real_holdout(real):
    folder = real.path("speech")
    real.config["negatives"]["speech_folders"] = [str(folder)]
    for path in (folder / "a.wav", folder / "b.wav"):
        write_wav(path, chirp(seed=33))
    record_origin(real, folder / "b.wav", "speech", session_id="shared")
    record_origin(real, real.recordings / "eval/room/clip.wav", "eval_positive", session_id="shared")
    with pytest.raises(ProjectError, match="Training/Bewertung"):
        strict_sources(real)


def test_shared_speech_presets_follow_student_split_and_source_weights(real, tmp_path):
    shared = tmp_path / "shared"
    real.config["negatives"]["speech_presets"] = ["test"]
    for seed in range(6):
        write_wav(shared / "speech/test" / f"{seed}.wav", chirp(seed=111 + seed))
    sources = teacher.training_sources(real, include_corpus=True, strict_wake_word=True, downloads=shared)
    _, _, groups = teacher.source_balance(real, sources, downloads=shared)
    assert groups == {"speech_extra": 4, "own": 1, "satellite_negative": 1}


@pytest.mark.parametrize(
    "options",
    [
        {"initial_model": Path("existing.pt")},
        {"target_phrases": ["hey nova", "nova"]},
        {"extra_positive": [Path("extra")]},
        {"extra_eval_positive": [Path("another")]},
        {"epochs": 0},
    ],
)
def test_strict_refuses_unchecked_baselines_targets_or_sources(real, monkeypatch, options):
    reject_runtime(monkeypatch)
    with pytest.raises(ProjectError):
        teacher.train(real, strict_wake_word=True, **options)


def test_queue_lease_and_affinity_are_respected(real, monkeypatch):
    calls = []

    @contextlib.contextmanager
    def lease(label, *, inherited_fd):
        calls.append((label, inherited_fd))
        yield

    def fail(*args, **kwargs):
        assert calls == [("teacher-training", 19)]
        raise ProjectError("test interruption")

    monkeypatch.setattr(teacher, "lease", lease)
    monkeypatch.setattr(teacher, "torch_device", fail)
    monkeypatch.setattr(teacher.os, "sched_getaffinity", lambda pid: {4, 5}, raising=False)
    assert teacher._threads(4) == 2 and teacher._threads(1) == 1
    with pytest.raises(ProjectError, match="interruption"):
        teacher.train(real, strict_wake_word=True, device="gpu", inherited_fd=19)
    assert not real.path("teacher/candidate").exists()
    assert not list(real.path("teacher").glob(".candidate-*"))


def test_real_holdouts_scored_only_after_training_and_bound_to_candidate(real, monkeypatch):
    torch = pytest.importorskip("torch")
    tts.generate(real, runner=piper)
    legacy = real.path("teacher/model.pt")
    legacy.parent.mkdir(exist_ok=True)
    legacy.write_bytes(b"existing teacher")
    sources = strict_sources(real)
    original_window = teacher.training_window

    def checked_window(project, path, samples, length, seed, split, truth):
        assert split == "train"
        assert path in sources["train_positive" if truth else "train_negative"]
        return original_window(project, path, samples, length, seed, split, truth)

    monkeypatch.setattr(teacher, "training_window", checked_window)
    path = teacher.train(real, epochs=2, batch_size=2, device="cpu", include_corpus=True, strict_wake_word=True)
    assert path == real.path("teacher/candidate/model.pt")
    assert legacy.read_bytes() == b"existing teacher"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["strict_wake_word"] is True
    assert checkpoint["target_phrases"] == ["Hey Nova"]
    assert len(checkpoint["history"]) == 2
    assert all(set(row) == {"epoch", "training_loss"} for row in checkpoint["history"])
    for split in ("train", "eval"):
        paths = sources[f"{split}_positive"] + sources[f"{split}_negative"]
        assert checkpoint[f"{split}_sha256"] == sorted(map(digest, paths))
    assert not set(checkpoint["train_sha256"]).intersection(checkpoint["eval_sha256"])
    scorer = teacher.Teacher(path, device="cpu")
    assert scorer.strict_wake_word is True
    assert scorer.train_sha256 == frozenset(checkpoint["train_sha256"])
    assert scorer.eval_sha256 == frozenset(checkpoint["eval_sha256"])
    assert isinstance(scorer.train_sha256, frozenset) and isinstance(scorer.eval_sha256, frozenset)
    report = json.loads((path.parent / "evaluation.json").read_text())
    assert report["teacher_sha256"] == digest(path)
    assert report["provenance"]["status"] == "unknown"
    assert report["positives"] == report["negatives"] == 1
    # Independent sliding-window evaluation of the final state dict.
    model = teacher.network().eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    frontend = teacher.Frontend(teacher.Parameters())
    by_role = {row["role"]: row for row in report["clips"]}
    assert set(by_role) == {"eval_positive", "eval_negative"}
    for role, row in by_role.items():
        pcm = audio.read(sources[role][0])
        windows = [frontend.clip(pcm[i : i + 24000]) for i in range(0, len(pcm) - 24000 + 1, 1600)]
        with torch.inference_mode():
            peak = torch.sigmoid(model(torch.from_numpy(np.stack(windows)).unsqueeze(1))).max().item()
        assert row["peak"] == pytest.approx(peak, abs=1e-6)
        assert row["sha256"] == digest(sources[role][0])
    assert report["false_accepts"] == int(by_role["eval_negative"]["peak"] >= 0.5)
    assert report["false_rejects"] == int(by_role["eval_positive"]["peak"] < 0.5)
    with pytest.raises(ProjectError, match="existiert bereits"):
        teacher.train(real, strict_wake_word=True)
    assert digest(path) == report["teacher_sha256"]
