"""Use a reproducible subset of the actual training pool for INT8 conversion."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import numpy as np

from .input_pipeline import cache_dir
from .project import ProjectError

POLICY = "training-tfrecord-first-500-v1"
RECEIPT = "calibration.json"


def enabled(config: dict) -> bool:
    return config.get("engine") == "optimized" and config.get("input_pipeline") == "tfrecord"


def _pool(root: Path) -> tuple[str, str, int]:
    path = root / "performance.json"
    stats = json.loads(path.read_text()).get("input", {}) if path.is_file() else {}
    key, count = stats.get("signature"), stats.get("examples")
    content = stats.get("content_sha256")
    if (
        stats.get("pipeline") != "tfrecord"
        or not isinstance(key, str)
        or not re.fullmatch("[a-f0-9]{64}", key)
        or not isinstance(content, str)
        or not re.fullmatch("[a-f0-9]{64}", content)
        or type(count) is not int
        or count < 1
    ):
        raise ProjectError("Missing or invalid INT8 calibration training pool")
    return key, content, min(count, 500)


class Representatives:
    def __init__(self, config: dict):
        self.key, self.content, self.count = _pool(Path(config["train_dir"]))
        self.path = cache_dir(config) / f"{self.key}.tfrecord"
        self.frames = config["spectrogram_length"]
        self.samples = None

    def get_data(self, mode, batch_size, features_length):
        if mode != "training" or batch_size != 500 or features_length != self.frames:
            raise ProjectError("Unexpected INT8 calibration request")
        if self.samples is None:
            import tensorflow as tf

            samples = np.empty((self.count, self.frames, 40), np.float32)
            rows = tf.data.TFRecordDataset(str(self.path)).take(self.count)
            for dest, row in zip(samples, rows, strict=True):
                feature = tf.train.Example.FromString(row.numpy()).features.feature["x"]
                (raw,) = feature.bytes_list.value
                dest[:] = np.frombuffer(raw, np.float32).reshape(dest.shape)
            if not np.isfinite(samples).all():
                raise ProjectError("Non-finite INT8 calibration samples")
            self.samples = samples
        # The converter overwrites two bins to guarantee the input range.
        return self.samples.copy(), None, None


@contextmanager
def fixed_conversion():
    """Adapt only the export call in the dedicated training subprocess."""
    from microwakeword import utils

    convert = utils.convert_saved_model_to_tflite

    @wraps(convert)
    def export(config, audio_processor, path_to_model, folder, fname, quantize=False):
        if not quantize:
            return convert(config, audio_processor, path_to_model, folder, fname, quantize)
        pool = Representatives(config)
        result = convert(config, pool, path_to_model, folder, fname, quantize)
        if pool.samples is None:
            raise ProjectError("Converter skipped INT8 calibration")
        receipt = {
            "policy": POLICY,
            "signature": pool.key,
            "pool_sha256": pool.content,
            "examples": pool.count,
            "samples_sha256": hashlib.sha256(pool.samples).hexdigest(),
            "model_sha256": hashlib.sha256((Path(folder) / fname).read_bytes()).hexdigest(),
        }
        (Path(config["train_dir"]) / RECEIPT).write_text(json.dumps(receipt, indent=2))
        return result

    utils.convert_saved_model_to_tflite = export
    try:
        yield
    finally:
        utils.convert_saved_model_to_tflite = convert


def verify(root: Path, model: Path) -> dict:
    path = root / RECEIPT
    if not path.is_file():
        raise ProjectError("Training worker did not confirm INT8 calibration")
    receipt = json.loads(path.read_text())
    key, content, count = _pool(root)
    if (
        receipt.get("policy") != POLICY
        or receipt.get("signature") != key
        or receipt.get("pool_sha256") != content
        or receipt.get("examples") != count
        or not re.fullmatch("[a-f0-9]{64}", str(receipt.get("samples_sha256")))
        or receipt.get("model_sha256") != hashlib.sha256(model.read_bytes()).hexdigest()
    ):
        raise ProjectError("INT8 calibration does not match the training pool or exported model")
    return receipt
