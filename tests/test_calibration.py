"""Verify that a fresh INT8 export is tied to its actual training pool."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wake_word_trainer import calibration, training
from wake_word_trainer.project import Project, ProjectError


@pytest.fixture
def pool(tmp_path):
    stats = {"pipeline": "tfrecord", "signature": "a" * 64, "content_sha256": "b" * 64, "examples": 1024}
    (tmp_path / "performance.json").write_text(json.dumps({"input": stats}))
    return {"train_dir": str(tmp_path), "spectrogram_length": 3}


@pytest.mark.parametrize("bad", [{"signature": "../other"}, {"examples": 0}, {"pipeline": "python"}])
def test_invalid_training_pool_is_rejected(pool, tmp_path, bad):
    path = tmp_path / "performance.json"
    stats = json.loads(path.read_text())
    stats["input"].update(bad)
    path.write_text(json.dumps(stats))
    with pytest.raises(ProjectError, match="training pool"):
        calibration.Representatives(pool)


def test_training_only_and_independent_writable_arrays(pool):
    processor = calibration.Representatives(pool)
    assert processor.count == 500
    processor.samples = np.zeros((500, 3, 40), np.float32)
    processor.get_data("training", 500, 3)[0][0, 0, 1] = 26
    assert processor.get_data("training", 500, 3)[0][0, 0, 1] == 0
    for mode, count, frames in [("validation", 500, 3), ("training", 1, 3), ("training", 500, 4)]:
        with pytest.raises(ProjectError, match="request"):
            processor.get_data(mode, count, frames)


def test_adapter_restored_when_converter_skips_calibration(pool, tmp_path, monkeypatch):
    original = object()

    def convert(config, processor, source, folder, name, quantize):
        assert (processor is original) != quantize
        return "converted"

    backend = SimpleNamespace(convert_saved_model_to_tflite=convert)
    monkeypatch.setitem(sys.modules, "microwakeword", SimpleNamespace(utils=backend))
    with pytest.raises(ProjectError, match="skipped"), calibration.fixed_conversion():
        export = backend.convert_saved_model_to_tflite
        assert export(pool, original, "source", tmp_path, "float") == "converted"
        export(pool, original, "source", tmp_path, "int8", quantize=True)
    assert backend.convert_saved_model_to_tflite is convert
    assert not (tmp_path / calibration.RECEIPT).exists()


def test_model_and_pool_binding(tmp_path, pool):
    model = tmp_path / "model.tflite"
    model.write_bytes(b"model")
    receipt = {
        "policy": calibration.POLICY,
        "signature": "a" * 64,
        "examples": 500,
        "pool_sha256": "b" * 64,
        "samples_sha256": "c" * 64,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }
    path = tmp_path / calibration.RECEIPT
    path.write_text(json.dumps(receipt))
    assert calibration.verify(tmp_path, model) == receipt
    for field in receipt:
        path.write_text(json.dumps({**receipt, field: "invalid"}))
        with pytest.raises(ProjectError, match="does not match"):
            calibration.verify(tmp_path, model)
    path.write_text(json.dumps(receipt))
    model.write_bytes(b"replaced")
    with pytest.raises(ProjectError, match="does not match"):
        calibration.verify(tmp_path, model)


def test_old_executor_cannot_reuse_previous_receipt(tmp_path):
    p = Project.create(tmp_path / "p", "Hey Nova", training={"engine": "optimized", "input_pipeline": "tfrecord"})
    for folder in ("own", "own_negative"):
        (p.features / folder).mkdir(parents=True)
    p.model_dir.mkdir()
    receipt = p.model_dir / calibration.RECEIPT
    receipt.write_text("{}")

    def old_worker(command, check):
        assert not receipt.exists()
        model = p.model_dir / training.TFLITE
        model.parent.mkdir()
        model.write_bytes(b"model")
        return SimpleNamespace(returncode=0)

    with pytest.raises(ProjectError, match="did not confirm INT8"):
        training.train(p, p.downloads, runner=old_worker)
