"""Synthetic recordings and device outputs, independent of TensorFlow or the Collector."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wake_word_trainer import audio, datasets, mining
from wake_word_trainer.project import Project, ProjectError

from .conftest import chirp, write_wav


@pytest.fixture
def project(tmp_path):
    p = Project.create(
        tmp_path,
        "Hey Nova",
        training={"trigger_mining": True},
        deployment={"reference_model": "reference.tflite"},
        evaluation={"sliding_window_size": 5},
    )
    p.path("reference.tflite").write_bytes(b"synthetic model")
    return p


def add_clip(p, name, seed, folder="negative/train/desk"):
    path = p.recordings / folder / f"{name}.wav"
    write_wav(path, chirp(seconds=2, seed=seed))
    return path


def fake_device(monkeypatch, features, codes):
    seen = []
    inputs = iter(features)
    peaks = iter(codes)

    class Model:
        input_feature_slices = 3
        stride = 3
        is_quantized_model = True

        def __init__(self, path):
            self.used = False

        def predict_spectrogram(self, values):
            assert not self.used
            self.used = True
            assert values.dtype == np.int8
            result = np.zeros(len(values) // 3)
            result[:5] = 1  # Should ignore a larger peak entirely within the leading silence.
            result[68:73] = next(peaks) / 255
            return result

    def frontend(samples, step):
        assert step == 10
        assert len(samples) == 56000
        assert not samples[:16000].any() and not samples[-8000:].any()
        seen.append(samples[16000:-8000])
        return next(inputs)

    monkeypatch.setitem(sys.modules, "microwakeword.inference", SimpleNamespace(Model=Model))
    monkeypatch.setitem(
        sys.modules, "microwakeword.audio.audio_utils", SimpleNamespace(generate_features_for_clip=frontend)
    )
    return seen


def bins(seed=0):
    return np.random.default_rng(seed).integers(0, 666, (348, 40), np.uint16)


def capture_mmap(monkeypatch):
    written = {}
    monkeypatch.setattr(mining, "write_mmap", lambda target, items: written.update({target.name: list(items)}))
    return written


def test_trigger_only_from_verified_satellite_training_negatives(project, monkeypatch):
    p = project
    allowed = add_clip(p, "private_name", 0)
    add_clip(p, "copy", 0, "negative/train/other")
    add_clip(p, "local", 1, "negative/train/local")
    add_clip(p, "eval", 2, "negative/eval/desk")
    add_clip(p, "positive", 3, "train/desk")
    add_clip(p, "positive", 4, "eval/desk")
    blocked = add_clip(p, "excluded", 5)
    datasets.preflight(p)
    p.config["collector"]["excluded_sha256"] = [datasets.digest(blocked)]
    ref = p.path("reference.tflite")
    features = bins().astype(np.float32) * (10 / 256)
    seen = fake_device(monkeypatch, [features], [235])
    written = capture_mmap(monkeypatch)
    logs = []
    assert mining.mine_triggers(p, ref, 1, logs.append) == (1, 1)
    np.testing.assert_array_equal(seen[0], audio.read(allowed))
    # Output 72 consumes through frame 218 inclusive. Keep all five contributing slices.
    (actual,) = written["triggers01_mmap"]
    np.testing.assert_array_equal(actual, features[69:219])
    report = p.path("trigger-mining/round01.json")
    data = json.loads(report.read_text())
    assert data["model_sha256"] == datasets.digest(ref)
    assert data["hits"] == [{"source_sha256": datasets.digest(allowed), "peak": 235 / 255, "peak_ms": 1210}]
    assert report.stat().st_mode & 0o077 == 0
    assert "private_name" not in report.read_text() + "".join(logs)
    mining.reset(p)
    assert not report.exists()


def test_holdout_conflict_and_changed_source_fail_closed(project, monkeypatch):
    p = project
    clip = add_clip(p, "train", 0)
    datasets.preflight(p)
    write_wav(clip, chirp(seed=4))
    fake_device(monkeypatch, [], [])
    with pytest.raises(ProjectError, match="changed"):
        mining.mine_triggers(p, p.path("reference.tflite"), 1)
    write_wav(p.recordings / "negative/eval/other/holdout.wav", chirp(seed=4))
    with pytest.raises(ProjectError):
        datasets.preflight(p)
    with pytest.raises(ProjectError, match="preflight"):
        mining.mine_triggers(p, p.path("reference.tflite"), 1)


def test_selects_strongest_near_duplicate_and_caps_total(project, monkeypatch):
    p = project
    paths = [add_clip(p, str(i), i) for i in range(4)]
    hashes = sorted(map(datasets.digest, paths))
    datasets.preflight(p)
    monkeypatch.setattr(mining, "MAX_TRIGGERS", 2)
    almost_same = bins()
    almost_same[150, 5] += 12
    fake_device(monkeypatch, [bins(), almost_same, bins(1), bins(2)], [205, 250, 190, 225])
    written = capture_mmap(monkeypatch)
    assert mining.mine_triggers(p, p.path("reference.tflite"), 1) == (4, 2)
    hits = json.loads(p.path("trigger-mining/round01.json").read_text())["hits"]
    assert {hit["source_sha256"] for hit in hits} == {hashes[1], hashes[3]}
    assert len(written["triggers01_mmap"]) == 2


def test_real_mmap_scaling_and_cross_round_deduplication(project, monkeypatch):
    pytest.importorskip("mmap_ninja.ragged")
    p = project
    p.config["training"]["mining_samples"] = 1
    for i in range(3):
        add_clip(p, str(i), i)
    datasets.preflight(p)
    ref = p.path("reference.tflite")
    fake_device(monkeypatch, [bins(), bins(), bins(1)], [200, 201, 202])
    assert mining.mine_triggers(p, ref, 1) == (1, 1)
    assert mining.mine_triggers(p, ref, 2) == (1, 0)
    p.config["training"]["mining_samples"] = 2
    fake_device(monkeypatch, [bins(), bins(1)], [201, 202])
    assert mining.mine_triggers(p, ref, 3) == (2, 1)
    root = p.features / "mined"
    assert datasets.check_features([root]) == 2
    first, third = mining._sample(sorted((root / "training").glob("*_mmap")), 3)
    for actual, expected in ((first, bins()), (third, bins(1))):
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, expected[69:219] * (10 / 256))


def test_silence_prefix_and_exact_threshold_do_not_create_empty_mmap(project, monkeypatch):
    add_clip(project, "a", 0)
    datasets.preflight(project)
    fake_device(monkeypatch, [bins()], [102])
    assert mining.mine_triggers(project, project.path("reference.tflite"), 1) == (1, 0)
    assert not (project.features / "mined").exists()


@pytest.mark.parametrize("enabled", [False, True])
def test_normal_mining_preserves_peak_only_when_enabled(project, monkeypatch, enabled):
    p = project
    p.config["training"]["trigger_mining"] = enabled
    p.config["evaluation"]["device_cutoffs"] = [240]
    satellite = p.features / "satellite_negative/training/sat_mmap"
    satellite.mkdir(parents=True)
    (p.features / "own_negative/testing/eval_mmap").mkdir(parents=True)
    assert mining.sources(p, p.downloads) == ([] if enabled else [satellite])
    if not enabled:
        assert mining.mine_triggers(p, p.path("absent"), 1) == (0, 0)
    raw = bins()
    fake_device(monkeypatch, [], [235])
    monkeypatch.setattr(mining, "_sample", lambda sources, limit: iter([raw]))
    written = capture_mmap(monkeypatch)
    assert mining.mine(p, p.path("reference.tflite"), p.downloads, 2) == (1, 1)
    (actual,) = written["round02_mmap"]
    # No silence prefix on ordinary sources. The peak ends after only 15 frames.
    expected = raw[:15] * (10 / 256) if enabled else raw
    np.testing.assert_array_equal(actual, expected)


def test_reference_manifest_controls_sliding_window_and_requires_10_ms(project, monkeypatch):
    add_clip(project, "a", 0)
    datasets.preflight(project)
    ref = project.path("reference.tflite")
    manifest = ref.with_suffix(".json")
    manifest.write_text(json.dumps({"micro": {"sliding_window_size": 3, "feature_step_size": 20}}))
    fake_device(monkeypatch, [bins()], [230])
    written = capture_mmap(monkeypatch)
    with pytest.raises(ProjectError, match="manifest"):
        mining.mine_triggers(project, ref, 1)
    manifest.write_text(json.dumps({"micro": {"sliding_window_size": 3, "feature_step_size": 10}}))
    assert mining.mine_triggers(project, ref, 1) == (1, 1)
    # First three-way maximum ends after prediction 70, rather than 72.
    np.testing.assert_array_equal(written["triggers01_mmap"][0], bins()[63:213] * (10 / 256))


@pytest.mark.parametrize("resume", [False, True])
def test_pipeline_mines_reference_then_best_before_each_training(project, monkeypatch, resume):
    from wake_word_trainer import pipeline, training
    from wake_word_trainer.evaluate import Report

    p = project
    p.config["negatives"]["feature_sets"] = []
    (p.features / "own").mkdir(parents=True)
    stale = p.features / "mined/training/stale_mmap"
    stale.mkdir(parents=True)
    events = []
    reports = iter([0.9, 0.6, 0.8])

    def triggers(project, source, number, log):
        assert not stale.exists()
        events.append(("triggers", number, source.name))
        (project.features / "mined/training" / f"triggers{number:02d}_mmap").mkdir(parents=True)
        return 2, 1

    def train(project, downloads, **options):
        events.append(("train", options["resume"]))
        model = project.model_dir / training.TFLITE
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"synthetic candidate")
        return model

    monkeypatch.setattr(pipeline, "build", lambda *args: datasets.preflight(p))
    monkeypatch.setattr(mining, "mine_triggers", triggers)
    monkeypatch.setattr(mining, "mine", lambda p, path, d, n, log: events.append(("mine", n, path.name)))
    monkeypatch.setattr(pipeline, "train", train)
    monkeypatch.setattr(
        pipeline, "evaluate", lambda *args: Report("Hey Nova", "test", 10, "own", 1, 5, 0.5, 0.9, next(reports), 0.1)
    )
    result = pipeline.run(p, p.downloads, resume=resume, rounds=2)
    assert result.recall == 0.9
    assert events == [
        ("triggers", 1, "reference.tflite"),
        ("train", resume),
        ("triggers", 2, "round01.tflite"),
        ("mine", 2, "round01.tflite"),
        ("train", True),
        ("triggers", 3, "round01.tflite"),
        ("mine", 3, "round01.tflite"),
        ("train", True),
    ]
    summary = json.loads(p.path("rounds/round01.json").read_text())["training_data"]
    assert summary["sampling_shares"]["negative"] == {"mined": 1.0}
    mined = next(s for s in training.feature_sets(p, p.downloads) if not s["truth"])
    assert mined["truncation_strategy"] == "truncate_start"


def test_pipeline_preparation_does_not_mine_and_missing_reference_blocks_training(project, monkeypatch):
    from wake_word_trainer import pipeline

    project.path("reference.tflite").unlink()
    monkeypatch.setattr(pipeline, "build", lambda *args: {})
    monkeypatch.setattr(mining, "mine_triggers", lambda *args: pytest.fail("No mining expected"))
    monkeypatch.setattr(pipeline, "train", lambda *args, **kwargs: pytest.fail("No training expected"))
    assert pipeline.run(project, project.downloads, prepare_only=True) is None
    with pytest.raises(ProjectError, match="reference_model"):
        pipeline.run(project, project.downloads)


@pytest.mark.parametrize("enabled", [False, True])
def test_standalone_train_never_reuses_previous_trigger_crops(project, monkeypatch, enabled):
    from wake_word_trainer import cli, training

    project.config["training"]["trigger_mining"] = enabled
    stale = project.features / "mined/training/triggers01_mmap"
    stale.mkdir(parents=True)
    calls = []

    def mine(project, reference, n):
        assert not stale.exists()
        calls.append((reference.name, n))

    monkeypatch.setattr(cli.Project, "load", lambda path: project)
    monkeypatch.setattr(mining, "mine_triggers", mine)
    monkeypatch.setattr(training, "train", lambda p, root, resume: calls.append(("train", resume)))
    cli.cmd_train(SimpleNamespace(project=project.root, downloads=None, restart=False))
    assert not stale.exists()
    assert calls == ([("reference.tflite", 1)] if enabled else []) + [("train", True)]


def test_changed_reference_blocks_mixed_model_output(project, monkeypatch):
    add_clip(project, "a", 0)
    datasets.preflight(project)
    ref = project.path("reference.tflite")
    fake_device(monkeypatch, [bins()], [220])

    def switched_model(*args, **kwargs):
        ref.write_bytes(b"replaced")
        return np.ones(116)

    monkeypatch.setattr(mining, "stream", switched_model)
    with pytest.raises(ProjectError, match="model changed"):
        mining.mine_triggers(project, ref, 1)
    assert not (project.features / "mined").exists()
