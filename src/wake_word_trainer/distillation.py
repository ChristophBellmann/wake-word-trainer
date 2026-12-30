"""Optional paired Teacher/Student training on the very same audio windows.

Keep the log-Mel Teachers off the TensorFlow worker. The queue only needs
ordinary feature folders and a hash-bound pool of Student inputs and targets.
"""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from pathlib import Path

import numpy as np

from .datasets import digest
from .project import Project, ProjectError

MAX_PER_CLASS = 2048
POOL = "distillation.npz"


def _identity(project: Project) -> dict:
    check = json.loads(project.path("dataset-check.json").read_text())
    if check["issues"]:
        raise ProjectError("Distillation requires a successful dataset preflight")
    pins = project.config["training"]["distillation"]["teachers"]
    for pin in pins:
        if digest(project.resolve(pin["model"])) != pin["sha256"]:
            raise ProjectError("Distillation Teacher SHA-256 mismatch")
    return {
        "training_fingerprint": check["training_fingerprint"],
        "wake_word": project.config["wake_word"],
        "teachers": [pin["sha256"] for pin in pins],
    }


def _sources(project, downloads):
    from .teacher import training_sources

    # Apply the same PCM, group, exclusion and TTS checks even when the
    # Student has gained new recordings since the Teachers were trained.
    sources = training_sources(
        project, include_corpus=True, strict_wake_word=True, negative_limit=2**31, downloads=downloads
    )
    hashes = {
        row["path"]: row["sha256"]
        for row in map(json.loads, project.path("dataset-manifest.jsonl").read_text().splitlines())
    }
    checked = project.path("teacher", "strict-preflight", "dataset-manifest.jsonl")
    presets = [downloads / "speech" / name for name in project.config["negatives"]["speech_presets"]]
    for line in checked.read_text().splitlines():
        row = json.loads(line)
        # Downloaded speech presets have no entry in the recordings inventory.
        if any(Path(row["path"]).is_relative_to(root) for root in presets):
            hashes.setdefault(row["path"], row["sha256"])
        if hashes.get(row["path"]) != row["sha256"]:
            raise ProjectError("Distillation sources changed since feature preflight")
    training = set()
    examples = []
    rng = random.Random(project.config["training"]["seed"])
    for truth, role in ((1, "train_positive"), (0, "train_negative")):
        training.update(hashes[str(path)] for path in sources[role])
        # Include real microphones first, then fill remaining slots with Piper.
        paths = []
        for root in (project.recordings, project.path("tts")):
            group = [path for path in sources[role] if path.is_relative_to(root)]
            rng.shuffle(group)
            paths.extend(group)
        examples.extend((path, truth) for path in paths[:MAX_PER_CLASS])
    return hashes, training, examples


def _teachers(project, training):
    from .teacher import Parameters, Teacher

    models = []
    for pin in project.config["training"]["distillation"]["teachers"]:
        scorer = Teacher(project.resolve(pin["model"]), device="cpu")
        if (
            scorer.metadata["sha256"] != pin["sha256"]
            or not scorer.strict_wake_word
            or scorer.metadata["target_phrases"] != [project.config["wake_word"]]
            or scorer.frontend.params != Parameters()
            or not scorer.train_sha256
            or not scorer.eval_sha256
            or not scorer.train_sha256.issubset(training)
            or scorer.eval_sha256.intersection(training)
        ):
            raise ProjectError("Incompatible Teacher target, provenance or held-out split")
        models.append(scorer)
    return models


def _scores(models, waves):
    import torch

    frontend = models[0].frontend
    batch = torch.from_numpy(np.stack([frontend.clip(wave) for wave in waves])).unsqueeze(1)
    with torch.inference_mode():
        scores = torch.stack([torch.sigmoid(scorer.model(batch)) for scorer in models])
    return scores.mean(dim=0).numpy().reshape(-1)


def _check(x, hard, soft):
    if (
        x.ndim != 3
        or x.shape[-1] != 40
        or x.shape[1] < 1
        or hard.shape != soft.shape
        or hard.shape != (len(x),)
        or set(np.unique(hard)) != {0, 1}
        or not np.isfinite(x).all()
        or not np.all((0 <= soft) & (soft <= 1))
    ):
        raise ProjectError("Invalid paired Student inputs or Teacher probabilities")


def prepare(project: Project, downloads: Path) -> int:
    """Augment once, then compute both frontends on aligned 1.5 s windows."""
    from microwakeword.audio.audio_utils import generate_features_for_clip

    from .features import STEP_MS, augmenter
    from .teacher import _checked_audio, training_window

    project.validate()
    identity = _identity(project)
    if not identity["teachers"]:
        raise ProjectError("Distillation requires pinned Teachers")
    hashes, training, examples = _sources(project, downloads)
    models = _teachers(project, training)
    augment = augmenter(project, downloads)
    length = models[0].frontend.length
    xs, labels, probabilities = [], [], []
    for start in range(0, len(examples), 64):
        waves = []
        for path, truth in examples[start : start + 64]:
            samples = _checked_audio(path, hashes)
            if truth or project.config["augmentation"]["augment_negatives"]:
                samples = augment.augment_clip(samples)
            wave = training_window(project, path, samples, length, 0, "train", truth)
            if not np.isfinite(wave).all():
                raise ProjectError("Non-finite distillation audio")
            waves.append(wave)
            xs.append(generate_features_for_clip(wave, STEP_MS))
            labels.append(truth)
        probabilities.extend(_scores(models, waves))
    x, hard, soft = (np.asarray(values, np.float32) for values in (xs, labels, probabilities))
    _check(x, hard, soft)
    root = project.features / "own"
    with tempfile.TemporaryDirectory(dir=root) as work:
        path = Path(work) / POOL
        np.savez(path, x=x, hard=hard, soft=soft)
        metadata = {
            **identity,
            "sha256": digest(path),
            "examples": len(hard),
            "positives": int(hard.sum()),
            "teacher_disagreements": int(np.count_nonzero((soft >= 0.5) != hard)),
            "mean_target_difference": float(np.abs(soft - hard).mean()),
        }
        report = path.with_suffix(".json")
        report.write_text(json.dumps(metadata, indent=2))
        for item in (path, report):
            item.chmod(0o600)
            item.replace(root / item.name)
    return len(hard)


def targets(hard, soft, opts, positive, negative):
    """Keep hard labels on disagreement and bound the Teacher's weighted BCE gradient."""
    alpha = opts["weight"]
    mode = opts.get("mode", "linear")
    if not 0 <= alpha < 0.5:
        raise ProjectError("Invalid distillation weight")
    if mode == "linear":
        values = (1 - alpha) * hard + alpha * soft
    elif mode == "agreement":
        if not np.isfinite([positive, negative]).all() or min(positive, negative) <= 0:
            raise ProjectError("Invalid class weights for agreement distillation")
        # A tie is not agreement. BCE's logit gradient is w * (p - target).
        # Scale the shift so neither class gets a larger Teacher correction
        # solely because its hard-label errors carry a larger penalty.
        agrees = np.where(hard == 1, soft > 0.5, soft < 0.5)
        ratio = np.where(hard == 1, positive, negative) / min(positive, negative)
        values = hard + np.where(agrees, alpha * (soft - hard) / ratio, 0)
    else:
        raise ProjectError("Unknown distillation mode")
    result = values.astype(np.float32)
    if np.any((result >= 0.5) != hard):
        raise ProjectError("Distillation weight too close to the float32 class boundary")
    return result


def _target_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<f4").tobytes()).hexdigest()


def settings(project: Project) -> dict:
    opts = project.config["training"]["distillation"]
    if not opts["teachers"]:
        return {}
    path = project.features / "own" / POOL
    meta = path.with_suffix(".json")
    if not meta.is_file() or not path.is_file():
        raise ProjectError("Missing paired data, rebuild features for distillation")
    info = json.loads(meta.read_text())
    if any(info.get(k) != v for k, v in _identity(project).items()) or digest(path) != info["sha256"]:
        raise ProjectError("Stale distillation features, rebuild before training")
    training = project.config["training"]
    size = int(training["batch_size"])
    info.update(
        mode=opts.get("mode", "linear"), weight=opts["weight"], paired_per_batch=int(size * opts["batch_fraction"])
    )
    result = {"distillation": info}
    if info["mode"] == "agreement":
        # Older workers copy the options into their report even if they only
        # implement linear mixing. Require a digest of the actual targets too.
        with np.load(path, allow_pickle=False) as pool:
            expected = targets(
                pool["hard"], pool["soft"], opts, training["positive_class_weight"], training["negative_class_weight"]
            )
        result["distillation_targets_sha256"] = _target_digest(expected)
    return result


def paired_batches(iterator, config, stats):
    """Mix BCE targets at T=1. Weight < 1/2 preserves the hard class for class weighting."""
    import tensorflow as tf

    opts = config["distillation"]
    path = Path(config["train_dir"]).parent / "features" / "own" / POOL
    if digest(path) != opts["sha256"]:
        raise ProjectError("Distillation pool SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as pool:
        x, hard, soft = pool["x"], pool["hard"], pool["soft"]
    _check(x, hard, soft)
    count = opts["paired_per_batch"]
    frames, bins = config["training_input_shape"]
    if not 1 <= count < config["batch_size"] or bins != x.shape[2] or frames < 1 or len(x) != opts["examples"]:
        raise ProjectError("Incompatible paired Student batch")
    labels_paired = targets(hard, soft, opts, config["positive_class_weight"][0], config["negative_class_weight"][0])
    if opts.get("mode") == "agreement":
        actual = _target_digest(labels_paired)
        if actual != config.get("distillation_targets_sha256"):
            raise ProjectError("Distillation targets differ from the requested class weighting")
        stats["distillation_targets_sha256"] = actual
    rng = np.random.default_rng(config.get("seed"))
    stats["distillation"] = opts
    weights = np.ones((count, 1), np.float32)
    # Match the backend's truncate_start for compact MixedNet profiles.
    # Keep the end of the Teacher's window aligned for every architecture.
    x = x[:, -frames:]
    for inputs, labels, penalties in iterator:
        index = rng.integers(len(x), size=count)
        paired = np.pad(x[index], ((0, 0), (frames - x.shape[1], 0), (0, 0)))
        yield (
            tf.concat((inputs[:-count], paired), axis=0),
            tf.concat((labels[:-count], labels_paired[index, None]), axis=0),
            tf.concat((penalties[:-count], weights), axis=0),
        )
