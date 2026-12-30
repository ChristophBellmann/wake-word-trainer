"""Check the student update against closed-form BCE and SGD on CPU."""

import numpy as np
import pytest


@pytest.mark.slow
@pytest.mark.parametrize("alpha", [0.0, 0.2, 0.49], ids=["hard", "soft", "near_boundary"])
def test_distilled_step_matches_weighted_bce_and_sgd(alpha):
    tf = pytest.importorskip("tensorflow")
    from wake_word_trainer.optimized_tf import make_step

    # Each input selects a different kernel entry, exposing every sample's
    # contribution. The first pair deliberately contradicts the hard labels.
    truth = np.array([1.0, 0.0, 1.0, 0.0])
    probability = np.array([0.0, 1.0, 0.75, 0.25])
    targets = (1 - alpha) * truth + alpha * probability
    batch = len(targets)
    x = np.eye(batch, dtype=np.float32).reshape(batch, 2, 2)
    y = targets.astype(np.float32).reshape(batch, 1)
    sample_weights = np.array([0.5, 1.25, 2.0, 0.375])
    w = sample_weights.astype(np.float32).reshape(batch, 1)
    config = {"positive_class_weight": [1.5], "negative_class_weight": [3.25]}
    kernel = np.array([-0.75, 0.5, 1.0, -0.25])
    bias = 0.125
    rate = 0.125

    # With alpha < 0.5 the hard truth retains the majority. Use a float64
    # oracle independent of Keras, including its batch-size reduction.
    weights = sample_weights * np.array([1.5, 3.25, 1.5, 3.25])
    logits = kernel + bias
    expected_loss = weights @ (np.logaddexp(0, logits) - targets * logits) / batch
    gradient = weights * (1 / (1 + np.exp(-logits)) - targets) / batch

    with tf.device("/CPU:0"):
        for engine in ("standard", "optimized"):
            model = tf.keras.Sequential(
                [tf.keras.Input((2, 2)), tf.keras.layers.Flatten(), tf.keras.layers.Dense(1, activation="sigmoid")]
            )
            model.set_weights([kernel[:, None].astype(np.float32), np.array([bias], dtype=np.float32)])
            model.compile(
                optimizer=tf.keras.optimizers.SGD(learning_rate=rate),
                loss=tf.keras.losses.BinaryCrossentropy(),
                metrics=[tf.keras.metrics.BinaryAccuracy()],
            )
            loss = make_step(model, config, engine)(x, y, w)
            updated_kernel, updated_bias = model.get_weights()
            assert float(loss.numpy()) == pytest.approx(expected_loss, rel=1e-6)
            np.testing.assert_allclose((kernel - updated_kernel[:, 0]) / rate, gradient, atol=1e-6)
            assert (bias - updated_bias[0]) / rate == pytest.approx(gradient.sum(), abs=1e-6)
