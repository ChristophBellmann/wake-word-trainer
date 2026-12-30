"""Distillation keeps one waveform, disjoint splits and the original hard labels."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from wake_word_trainer import audio, datasets, distillation, features, teacher, training
from wake_word_trainer.project import Project, ProjectError

from .conftest import chirp, write_wav


@pytest.fixture
def project(tmp_path):
    p = Project.create(tmp_path / "p", "Hey Nova", training={"engine": "optimized", "seed": 7, "batch_size": 16})
    for i, folder in enumerate(("train", "negative/train", "eval", "negative/eval"), 1):
        write_wav(p.recordings / folder / "room/test.wav", chirp(seconds=1.7, seed=i))
    datasets.preflight(p)
    for folder in ("own", "satellite_negative"):
        (p.features / folder).mkdir(parents=True)
    return p


def pin(project, **metadata):
    path = project.path("teacher.pt")
    path.write_bytes(b"test")
    project.config["training"]["distillation"]["teachers"] = [{"model": path.name, "sha256": datasets.digest(path)}]
    if metadata:
        pytest.importorskip("torch")
        model = teacher.network(architecture="temporal_v1")
        teacher.save(path, model, teacher.Parameters(), architecture="temporal_v1", **metadata)
        project.config["training"]["distillation"]["teachers"][0]["sha256"] = datasets.digest(path)
    return path


def test_disabled_and_invalid_profiles(project):
    assert distillation.settings(project) == {}
    assert "distillation" not in training.config(project, project.downloads)
    pin(project)
    project.validate()
    opts = project.config["training"]["distillation"]
    for key, bad in [
        ("teachers", opts["teachers"] * 2),
        ("teachers", [{"model": "path", "sha256": "bad"}]),
        ("weight", 0.5),
        ("weight", True),
        ("weight", float("nan")),
        ("batch_fraction", 0),
        ("batch_fraction", 0.01),
        ("mode", "other"),
    ]:
        old, opts[key] = opts[key], bad
        with pytest.raises(ProjectError):
            project.validate()
        opts[key] = old
    for key, bad in [("engine", "standard"), ("clip_duration_ms", 1000)]:
        old, project.config["training"][key] = project.config["training"][key], bad
        with pytest.raises(ProjectError, match="Distillation"):
            project.validate()
        project.config["training"][key] = old
    project.config["tts"]["phrases"].append("Hey Nana")
    with pytest.raises(ProjectError, match="canonical"):
        project.validate()


def test_source_checks_and_extra_speech(project):
    project.config["negatives"]["speech_presets"] = ["test"]
    folder = project.downloads / "speech/test"
    for i in range(6):
        write_wav(folder / f"{i}.wav", chirp(seed=i + 22))
    hashes, train, examples = distillation._sources(project, project.downloads)
    assert len(examples) == 2 and len(train) == 6
    assert {hashes[str(p)] for p, _ in examples} <= train
    assert all(p.is_relative_to(project.recordings) for p, _ in examples)
    assert not train.intersection(datasets.digest(p) for p in audio.wavs(project.recordings / "eval"))
    write_wav(project.recordings / "train/room/test.wav", chirp(seed=111))
    with pytest.raises(ProjectError, match="changed"):
        distillation._sources(project, project.downloads)


@pytest.mark.parametrize("defect", ["legacy", "wake_word", "overlap", "excluded"])
def test_disjoint_strict_teachers_only(project, defect):
    pin(
        project,
        strict_wake_word=defect != "legacy",
        target_phrases=["Hey Nova" if defect != "wake_word" else "Hey Nana"],
        train_sha256=["x" if defect != "excluded" else "z"],
        eval_sha256=["y" if defect != "overlap" else "x"],
    )
    with pytest.raises(ProjectError, match="Incompatible Teacher"):
        distillation._teachers(project, {"x"})


@pytest.mark.slow
def test_same_window_both_frontends_and_bound_data(project, monkeypatch):
    pytest.importorskip("microwakeword")
    from microwakeword.audio.audio_utils import generate_features_for_clip

    paths = [project.recordings / role / "room/test.wav" for role in ("train", "negative/train")]
    path = pin(
        project,
        strict_wake_word=True,
        target_phrases=["Hey Nova"],
        train_sha256=[datasets.digest(p) for p in paths],
        eval_sha256=[datasets.digest(project.recordings / "eval/room/test.wav")],
    )
    monkeypatch.setattr(features, "augmenter", lambda *_: SimpleNamespace(augment_clip=lambda x: x * 0.7))
    with pytest.raises(ProjectError, match="Missing"):
        training.config(project, project.downloads)
    assert distillation.prepare(project, project.downloads) == 2
    params = training.config(project, project.downloads)["distillation"]
    assert params == training.data_summary(project, project.downloads)["distillation"]
    assert "model" not in params
    scorer = teacher.Teacher(path, device="cpu")
    with np.load(project.features / "own" / distillation.POOL, allow_pickle=False) as pool:
        np.testing.assert_array_equal(pool["hard"], [1, 0])
        for i, source in enumerate(paths):
            wave = audio.read(source)[-24000:] * 0.7
            np.testing.assert_array_equal(pool["x"][i], generate_features_for_clip(wave, 10))
            assert pool["soft"][i] == pytest.approx(scorer(wave)["peak"], abs=1e-6)
    write_wav(project.recordings / "train/room/extra.wav", chirp(seed=1234))
    datasets.preflight(project)
    with pytest.raises(ProjectError, match="Stale"):
        training.config(project, project.downloads)
    path.write_bytes(b"changed")
    with pytest.raises(ProjectError, match="SHA-256"):
        distillation.settings(project)


@pytest.fixture
def pool(project):
    pin(project)
    path = project.features / "own" / distillation.POOL
    hard = np.array([0, 1], np.float32)
    x = np.broadcast_to(hard[:, None, None] + 1, (2, 4, 40)).copy()
    x[:, :, 1] = [1, 2, 3, 4]
    np.savez(path, x=x, hard=hard, soft=1 - hard)
    info = {**distillation._identity(project), "sha256": datasets.digest(path), "examples": 2}
    path.with_suffix(".json").write_text(json.dumps(info))
    return path


@pytest.mark.slow
@pytest.mark.parametrize("alpha", [0.0, 0.2])
@pytest.mark.parametrize("frames", [2, 7])
def test_paired_stream_keeps_batch_and_correspondence(project, pool, alpha, frames):
    pytest.importorskip("tensorflow")
    project.config["training"]["distillation"]["weight"] = alpha
    config = training.config(project, project.downloads)
    config["training_input_shape"] = [frames, 40]
    stats = {}
    ordinary = (
        np.zeros((16, frames, 40), np.float32),
        np.zeros((16, 1), np.float32),
        np.full((16, 1), 0.5, np.float32),
    )
    stream = distillation.paired_batches(iter([ordinary] * 5), config, stats)
    seen = set()
    for batch in stream:
        x, y, w = (np.asarray(item) for item in batch)
        assert x.shape == (16, frames, 40) and w.shape == y.shape == (16, 1)
        np.testing.assert_array_equal(x[:14], 0)
        np.testing.assert_array_equal(y[:14], 0)
        np.testing.assert_array_equal(w[:14], 0.5)
        np.testing.assert_array_equal(w[14:], 1)
        for i in (14, 15):
            np.testing.assert_array_equal(x[i, :, 1], [0, 0, 0, 1, 2, 3, 4][-frames:])
            truth = x[i, -1, 0] - 1
            seen.add(truth)
            assert y[i, 0] == pytest.approx(alpha if not truth else 1 - alpha)
    assert seen == {0, 1}
    assert stats == {"distillation": config["distillation"]}
    pool.write_bytes(b"changed")
    with pytest.raises(ProjectError, match="SHA-256"):
        next(distillation.paired_batches(iter([ordinary]), config, {}))


def test_training_rejects_worker_ignoring_paired_data(project, pool):
    def old_worker(*args, **kwargs):
        path = project.model_dir / training.TFLITE
        path.parent.mkdir(parents=True)
        path.write_bytes(b"unconfirmed")
        return SimpleNamespace(returncode=0)

    with pytest.raises(ProjectError, match="did not confirm"):
        training.train(project, project.downloads, runner=old_worker, resume=False)
    pool.write_bytes(b"changed")
    with pytest.raises(ProjectError, match="Stale"):
        training.train(project, project.downloads, runner=old_worker, resume=False)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.02, 1.1])
def test_reject_invalid_probabilities(bad):
    with pytest.raises(ProjectError, match="Invalid paired"):
        distillation._check(np.zeros((2, 4, 40)), np.array([1, 0]), np.array([0.6, bad]))


@pytest.mark.parametrize("bad", [0, -1, True, None, np.inf, np.nan])
def test_agreement_requires_finite_positive_class_weights(project, bad):
    settings = project.config["training"]
    settings["distillation"]["mode"] = "agreement"
    settings["negative_class_weight"] = bad
    with pytest.raises(ProjectError, match="negative_class_weight"):
        project.validate()


def test_legacy_programmatic_settings_still_apply_linear_mixing(project, pool):
    project.config["training"]["distillation"].pop("mode")
    project.validate()
    params = training.config(project, project.downloads)
    assert params["distillation"]["mode"] == "linear"
    assert "distillation_targets_sha256" not in params
    with np.load(pool, allow_pickle=False) as data:
        values = distillation.targets(data["hard"], data["soft"], params["distillation"], 1, 20)
    np.testing.assert_array_equal(values, np.array([0.2, 0.8], np.float32))


def test_agreement_respects_disagreements_ties_and_weighted_gradient():
    hard = np.array([0, 0, 0, 0, 1, 1, 1, 1], np.float32)
    soft = np.array([0.4, 0.5, 0.51, 1, 0.6, 0.5, 0.49, 0], np.float32)
    opts = {"mode": "agreement", "weight": 0.1}
    actual = distillation.targets(hard, soft, opts, 1, 20)
    np.testing.assert_allclose(actual, [0.002, 0, 0, 0, 0.96, 1, 1, 1], atol=1e-7)
    # Opposite labels with equal confidence have opposite, equally large
    # effects on weighted BCE, even with an asymmetric class penalty.
    for pos, neg in [(1, 20), (20, 1), (2, 2), (0.25, 5)]:
        target = distillation.targets(hard, soft, opts, pos, neg)
        change = np.where(hard == 1, pos, neg) * (hard - target)
        np.testing.assert_allclose(change, np.array([-0.04, 0, 0, 0, 0.04, 0, 0, 0]) * min(pos, neg), atol=1e-6)
    np.testing.assert_array_equal(distillation.targets(hard, soft, {**opts, "weight": 0}, 1, 20), hard)
    with pytest.raises(ProjectError, match="mode"):
        distillation.targets(hard, soft, {**opts, "mode": "unknown"}, 1, 20)


def test_worker_echo_of_options_is_not_proof_of_agreement(project, pool):
    project.config["training"]["distillation"].update(mode="agreement", weight=0.1)
    params = training.config(project, project.downloads)
    assert "distillation_targets_sha256" in params

    def echo(*args, **kwargs):
        path = project.model_dir / training.TFLITE
        path.parent.mkdir(parents=True)
        path.write_bytes(b"old worker")
        copied = {"input": {"distillation": params["distillation"]}}
        (project.model_dir / "performance.json").write_text(json.dumps(copied))
        return SimpleNamespace(returncode=0)

    with pytest.raises(ProjectError, match="did not confirm"):
        training.train(project, project.downloads, runner=echo, resume=False)


@pytest.mark.slow
def test_agreement_worker_uses_checked_targets(project, pool):
    import hashlib

    pytest.importorskip("tensorflow")
    project.config["training"]["distillation"].update(mode="agreement", weight=0.1)
    with np.load(pool, allow_pickle=False) as data:
        x, hard = data["x"], data["hard"]
    np.savez(pool, x=x, hard=hard, soft=np.array([0.25, 0.75], np.float32))
    meta = pool.with_suffix(".json")
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "sha256": datasets.digest(pool)}))
    config = training.config(project, project.downloads)
    expected = np.array([0.00125, 0.975], dtype="<f4")
    digest = hashlib.sha256(expected.tobytes()).hexdigest()
    assert config["distillation_targets_sha256"] == digest
    config["training_input_shape"] = [4, 40]
    original = (np.zeros((16, 4, 40), np.float32), np.zeros((16, 1), np.float32), np.ones((16, 1), np.float32))
    stats = {}
    seen = set()
    for xs, ys, _ in distillation.paired_batches(iter([original] * 5), config, stats):
        index = np.asarray(xs)[-2:, 0, 0].astype(int) - 1
        seen.update(index)
        np.testing.assert_array_equal(np.asarray(ys)[-2:, 0], expected[index])
    assert seen == {0, 1}
    assert stats["distillation_targets_sha256"] == digest
    config["negative_class_weight"] = [1.0]
    with pytest.raises(ProjectError, match="targets differ"):
        next(distillation.paired_batches(iter([original]), config, {}))
