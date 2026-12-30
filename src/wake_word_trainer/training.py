"""Training with microWakeWord (MixedNet, streaming, int8 quantized)."""

from __future__ import annotations

import json
import logging
import re
import shutil
import signal
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import yaml

from . import distillation
from .downloads import LEGACY_BACKGROUND_SETS
from .features import STEP_MS
from .gpu import environment
from .project import Project, ProjectError

# MixedNet as used for the official ESPHome models.
MODEL_ARGS = [
    "mixednet",
    "--pointwise_filters",
    "64,64,64,64",
    "--repeat_in_block",
    "1,1,1,1",
    "--mixconv_kernel_sizes",
    "[5],[7,11],[9,15],[23]",
    "--residual_connection",
    "0,0,0,0",
    "--first_conv_filters",
    "32",
    "--first_conv_kernel_size",
    "5",
    "--stride",
    "3",
]
TFLITE = Path("tflite_stream_state_internal_quant") / "stream_state_internal_quant.tflite"


def model_args(profile: str) -> list[str]:
    args = list(MODEL_ARGS)
    if profile in {"current", "current_wider"}:
        values = {
            "--pointwise_filters": "40,40,40,40" if profile == "current_wider" else "32,32,32,32",
            "--first_conv_filters": "20" if profile == "current_wider" else "16",
            "--mixconv_kernel_sizes": "[5],[7],[9],[13]",
        }
        for key, value in values.items():
            args[args.index(key) + 1] = value
    return args


def _feature_set(path: Path, weight: float, truth: bool, strategy: str) -> dict:
    return {
        "features_dir": str(path),
        "sampling_weight": float(weight),
        "penalty_weight": 1.0,
        "truth": truth,
        "truncation_strategy": strategy,
        "type": "mmap",
    }


def feature_sets(project: Project, downloads: Path) -> list[dict]:
    weights = project.config["training"]["weights"]
    sets = []
    for name, truth, strategy in (
        ("own", True, "truncate_start"),
        ("own_hard", True, "truncate_start"),
        ("tts", True, "truncate_start"),
        ("own_negative", False, "random"),
        (
            "satellite_negative",
            False,
            "truncate_start" if project.config["training"]["satellite_negative_tail"] else "random",
        ),
        ("speech_extra", False, "random"),
        ("background_negative", False, "random"),
        ("mined", False, "truncate_start" if project.config["training"].get("trigger_mining") else "random"),
        ("tts_negative", False, "random"),
    ):
        if (project.features / name).is_dir():
            weight = weights.get(name, weights["own_negative"])
            sets.append(_feature_set(project.features / name, weight, truth, strategy))
    negatives = downloads / "negative_datasets"
    missing = []
    for name in project.config["negatives"]["feature_sets"]:
        if name == "dinner_party_eval":
            continue
        if (negatives / name).is_dir():
            if name in LEGACY_BACKGROUND_SETS:
                raise ProjectError(
                    f"{name}: legacy HF features use 20 ms, this trainer uses {STEP_MS} ms. "
                    "Do not mix feature cadences; regenerate from source WAVs via negatives folders."
                )
            sets.append(
                _feature_set(
                    negatives / name,
                    weights.get(name, weights.get(name.removesuffix("_background"), 5.0)),
                    False,
                    "random",
                )
            )
        else:
            missing.append(name)
    if missing:
        logging.getLogger(__name__).warning(
            "Configured negative feature sets unavailable and omitted: %s (downloads: %s)",
            ", ".join(missing),
            negatives,
        )
    if (negatives / "dinner_party_eval").is_dir():
        # Long background recordings: only for false activations per hour in validation and test.
        sets.append(_feature_set(negatives / "dinner_party_eval", 0.0, False, "split"))
    if not any(item["truth"] for item in sets):
        raise ProjectError("No positive features: run features first")
    if not any(not item["truth"] and item["sampling_weight"] > 0 for item in sets):
        raise ProjectError("No negative features: run download (or generate negative phrases) first")
    return sets


RECORDING_ROLES = ("train_positive", "eval_positive", "hard_positive", "train_negative", "eval_negative")


def data_summary(project: Project, downloads: Path) -> dict:
    """What a model learned from: data fingerprint, own recordings per role and device, sampling shares.

    Written next to every round so each model stays traceable to its data, in
    particular how much weight real satellite recordings had against public
    corpora and synthetic speech.
    """
    check = json.loads(project.path("dataset-check.json").read_text(encoding="utf-8"))
    recordings: Counter = Counter()
    for line in project.path("dataset-manifest.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["role"] in RECORDING_ROLES:
            recordings[f"{item['role']}/{Path(item['path']).parent.name}"] += 1
    shares = {}
    for truth, side in ((True, "positive"), (False, "negative")):
        sets = [s for s in feature_sets(project, downloads) if s["truth"] is truth and s["sampling_weight"] > 0]
        total = sum(s["sampling_weight"] for s in sets)
        shares[side] = {Path(s["features_dir"]).name: round(s["sampling_weight"] / total, 4) for s in sets}
    return {
        "training_fingerprint": check["training_fingerprint"],
        "roles": check["roles"],
        "recordings": dict(sorted(recordings.items())),
        "sampling_shares": shares,
        **distillation.settings(project),
        **_mining_summary(project),
    }


def _mining_summary(project: Project) -> dict:
    if not project.config["training"]["trigger_mining"]:
        return {}
    reports = []
    for path in sorted(project.path("trigger-mining").glob("round*.json")):
        report = json.loads(path.read_text())
        reports.append({key: value for key, value in report.items() if key != "hits"})
    return {"trigger_mining": reports}


def config(project: Project, downloads: Path) -> dict:
    settings = project.config["training"]
    return {
        **distillation.settings(project),
        **{
            key: settings[key]
            for key in (
                "device",
                "engine",
                "input_pipeline",
                "tfrecord_examples",
                "input_threads",
                "compute_threads",
                "prefetch_batches",
                "validation_cache_mb",
                "validation_batch_size",
                "progress_interval",
                "seed",
            )
        },
        "window_step_ms": 10,
        "train_dir": str(project.model_dir),
        "features": feature_sets(project, downloads),
        "training_steps": [int(settings["steps"])],
        "positive_class_weight": [float(settings["positive_class_weight"])],
        "negative_class_weight": [float(settings["negative_class_weight"])],
        "learning_rates": [float(settings["learning_rate"])],
        "early_stopping_patience": int(settings["early_stopping_patience"]),
        "early_stopping_min_delta": float(settings["early_stopping_min_delta"]),
        "lr_patience": int(settings["lr_patience"]),
        "lr_factor": float(settings["lr_factor"]),
        "lr_max_reductions": int(settings["lr_max_reductions"]),
        "min_learning_rate": float(settings["min_learning_rate"]),
        "batch_size": int(settings["batch_size"]),
        "time_mask_max_size": [int(settings["time_mask_max_size"])],
        "time_mask_count": [int(settings["time_mask_count"])],
        "freq_mask_max_size": [int(settings["freq_mask_max_size"])],
        "freq_mask_count": [int(settings["freq_mask_count"])],
        "eval_step_interval": int(settings["eval_step_interval"]),
        "clip_duration_ms": int(settings["clip_duration_ms"]),
        "target_minimization": 0.9,
        "minimization_metric": None,
        "maximization_metric": "average_viable_recall",
    }


STEP_LINE = re.compile(r"Step #(\d+)")


def _stream(command: list[str], log_path: Path, on_step: Callable[[int], None] | None, gpu_handle=None) -> int:
    """Run microWakeWord, echo and log its output, report training steps as they pass."""
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            env=environment(),
            pass_fds=(gpu_handle.fileno(),) if gpu_handle is not None else (),
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
            match = STEP_LINE.search(line)
            if match and on_step:
                on_step(int(match.group(1)))
        return process.wait()


def train(
    project: Project,
    downloads: Path,
    resume: bool = True,
    runner=None,
    on_step: Callable[[int], None] | None = None,
    gpu_handle=None,
) -> Path:
    if runner is None:
        from .datasets import check_features

        roots = [
            project.features / name
            for name in (
                "own",
                "own_hard",
                "tts",
                "own_negative",
                "satellite_negative",
                "speech_extra",
                "background_negative",
                "mined",
                "tts_negative",
            )
        ]
        roots += [downloads / "negative_datasets" / name for name in project.config["negatives"]["feature_sets"]]
        check_features(roots)
    from . import calibration

    parameters = config(project, downloads)
    if not resume:
        # microWakeWord creates the folder itself and refuses an existing one unless it resumes.
        shutil.rmtree(project.model_dir, ignore_errors=True)
    config_path = project.path("training_parameters.yaml")
    config_path.write_text(yaml.safe_dump(parameters, sort_keys=False), encoding="utf-8")
    command = [
        sys.executable,
        "-X",
        "faulthandler",
        "-m",
        "wake_word_trainer.training_worker",
        "--runtime",
        str(config_path),
        f"--training_config={config_path}",
        "--train",
        "1",
        "--restore_checkpoint",
        "1" if resume else "0",
        "--test_tf_nonstreaming",
        "0",
        "--test_tflite_nonstreaming",
        "0",
        "--test_tflite_nonstreaming_quantized",
        "0",
        "--test_tflite_streaming",
        "0",
        "--test_tflite_streaming_quantized",
        "1",
        "--use_weights",
        "best_weights",
        *model_args(project.config["training"]["model_profile"]),
    ]
    seed = project.config["training"].get("seed")
    executor = project.config["training"]["executor"]
    # An executor gets the local lease as an inherited descriptor, too: a worker it
    # runs on this host shares the pipeline's lease instead of locking it a second time.
    # On another host the executor drops the option; the lease only guards this host.
    if gpu_handle is not None:
        command[5:5] = ["--gpu-lock-fd", str(gpu_handle.fileno())]
    if project.config["training"]["early_stopping_patience"] or project.config["training"]["lr_patience"]:
        if project.config["training"]["engine"] == "standard":
            command[5:5] = ["--control"]
    if seed is not None:
        command[5:5] = ["--seed", str(seed)]
    command = [*executor, *command]
    model = project.model_dir / TFLITE
    performance = project.model_dir / "performance.json"
    (project.model_dir / calibration.RECEIPT).unlink(missing_ok=True)
    if "distillation" in parameters or calibration.enabled(parameters):
        performance.unlink(missing_ok=True)
    model.unlink(missing_ok=True)  # never mistake the previous round's model for this one
    if runner is not None:
        returncode = runner(command, check=False).returncode
    else:
        returncode = _stream(command, project.path("training.log"), on_step, gpu_handle)
    if returncode != 0 or not model.is_file():
        if returncode < 0:
            raise ProjectError(f"Training crashed ({signal.Signals(-returncode).name}); see training.log")
        raise ProjectError(f"Training failed (exit {returncode}); see training.log")
    if "distillation" in parameters:
        stats = json.loads(performance.read_text()) if performance.is_file() else {}
        actual = stats.get("input", {})
        if actual.get("distillation") != parameters["distillation"] or (
            "distillation_targets_sha256" in parameters
            and actual.get("distillation_targets_sha256") != parameters["distillation_targets_sha256"]
        ):
            raise ProjectError("Training worker did not confirm the requested distillation inputs")
    if calibration.enabled(parameters):
        calibration.verify(project.model_dir, model)
    return model
