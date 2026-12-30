"""Optimized training resumes the full state selected for export."""

import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wake_word_trainer import optimized_tf
from wake_word_trainer.pipeline import snapshot_checkpoint


def config(root, patience=0):
    return {
        "train_dir": str(root),
        "learning_rates": [0.001],
        "training_steps": [4],
        "early_stopping_patience": patience,
        "eval_step_interval": 1,
        "maximization_metric": "quality",
        "minimization_metric": None,
        "target_minimization": 0.9,
        "positive_class_weight": [1.0],
        "negative_class_weight": [1.0],
    }


def validation(monkeypatch, scores):
    results = iter(scores)

    class Scores:
        cache_bytes = 0

        def __call__(self, mode):
            return {"quality": next(results), "loss": 0.0}

    monkeypatch.setattr(optimized_tf, "StreamingValidation", lambda *args: Scores())


@pytest.mark.parametrize("patience, end", [(0, 4), (1, 3)])
def test_resume_best_while_retaining_last_and_handling_interrupts(tmp_path, monkeypatch, patience, end):
    starts = []

    class Checkpoint:
        def __init__(self, model, optimizer):
            self.model, self.optimizer = model, optimizer

        def save(self, file_prefix):
            Path(file_prefix).write_text(json.dumps([self.model.value, self.optimizer.moment]))

        def restore(self, path):
            assert self.optimizer.built
            self.model.value, self.optimizer.moment = json.loads(path.read_text())
            return SimpleNamespace(assert_existing_objects_matched=lambda: None)

    def latest(folder):
        path = Path(folder) / "ckpt"
        return path if path.is_file() else None

    def make_step(model, config):
        def step():
            starts.append((model.value, model.optimizer.moment))
            model.value += 1
            model.optimizer.moment = model.optimizer.moment * 2 + model.value
            return SimpleNamespace(numpy=lambda: 0.0)

        return step

    def run(root):
        opt = SimpleNamespace(learning_rate=SimpleNamespace(assign=lambda value: None), moment=0, built=False)
        opt.build = lambda values: setattr(opt, "built", True)
        model = SimpleNamespace(optimizer=opt, trainable_variables=[], value=0, reset_metrics=lambda: None)
        model.save_weights = lambda path: Path(path).write_text(str(model.value))
        optimized_tf.train(model, config(root, patience), None, None)

    tf = SimpleNamespace(train=SimpleNamespace(Checkpoint=Checkpoint, latest_checkpoint=latest))
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    monkeypatch.setattr(optimized_tf, "compile_model", lambda model: None)
    monkeypatch.setattr(optimized_tf, "make_step", make_step)
    monkeypatch.setattr(optimized_tf, "batches", lambda *args: (itertools.repeat(()), {}))
    validation(monkeypatch, [0.2, 0.8, 0.6, 0.4])
    run(tmp_path)
    assert (tmp_path / "best_weights.weights.h5").read_text() == "2"
    assert (tmp_path / "last_weights.weights.h5").read_text() == str(end)
    assert json.loads(latest(tmp_path / "restore/last").read_text())[0] == end
    stats = json.loads((tmp_path / "performance.json").read_text())
    assert (stats["best_step"], stats["steps"]) == (2, end)

    # A copied accepted round must restart at weight 2 with matching Adam state.
    accepted = tmp_path / "accepted"
    snapshot_checkpoint(tmp_path, accepted)
    validation(monkeypatch, [0.7])
    with pytest.raises(StopIteration):
        run(accepted)
    assert starts[end] == (2, 4)
    # Interruption before the final save still leaves the latest improvement.
    validation(monkeypatch, [0.6, 0.5, 0.4, 0.3])
    run(accepted)
    assert starts[end + 2] == (3, 11)


@pytest.mark.slow
def test_tensorflow_restores_selected_weights_and_adam_slots(tmp_path, monkeypatch):
    tf = pytest.importorskip("tensorflow")

    def create_model():
        return tf.keras.Sequential(
            [tf.keras.Input((1,)), tf.keras.layers.Dense(1, activation="sigmoid", kernel_initializer="zeros")]
        )

    batch = (np.ones((2, 1), np.float32), np.zeros((2, 1), np.float32), np.ones((2, 1), np.float32))
    monkeypatch.setattr(optimized_tf, "batches", lambda *args: (itertools.repeat(batch), {}))
    validation(monkeypatch, [0.3, 0.9, 0.4, 0.2])
    original_step = optimized_tf.make_step
    states = []

    def make_step(model, settings):
        update = original_step(model, settings)

        def step(*args):
            states.append([v.numpy().copy() for v in [*model.weights, *model.optimizer.variables]])
            return update(*args)

        return step

    monkeypatch.setattr(optimized_tf, "make_step", make_step)
    optimized_tf.train(create_model(), config(tmp_path), None, None)
    accepted = tmp_path / "accepted"
    snapshot_checkpoint(tmp_path, accepted)
    validation(monkeypatch, [0.2, 0.3, 0.4, 0.5])
    optimized_tf.train(create_model(), config(accepted), None, None)
    # At the start of step 3 the model and optimizer still have step 2's values.
    assert len(states[2]) > 4
    for actual, expected in zip(states[4], states[2], strict=True):
        np.testing.assert_array_equal(actual, expected)
