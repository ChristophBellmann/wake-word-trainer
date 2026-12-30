"""The project folder: one wake word, its settings (wakeword.yaml) and all data.

Layout (everything below the project folder, nothing elsewhere):

    wakeword.yaml
    recordings/train/<device>/*.wav    your own voice, used for training
    recordings/eval/<device>/*.wav     your own voice, held out for evaluation
    tts/positive/*.wav                 synthetic wake word
    tts/negative/*.wav                 synthetic phrases that sound similar
    downloads/                         room impulse responses, background audio, negative features
    features/                          spectrograms for training
    model/                             microWakeWord training output
    export/<slug>.tflite, <slug>.json  the model for ESPHome
    report.json                        evaluation of the last training
"""

from __future__ import annotations

import copy
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_NAME = "wakeword.yaml"

DEFAULTS: dict[str, Any] = {
    "wake_word": "",
    "slug": "",
    "language": "en",
    # Own recordings: the Wake Word Collector export and/or local folders of 16 kHz WAVs.
    "collector": {"url": "", "token_file": "", "excluded_sha256": []},
    "recordings": {
        "folders": [],
        # Difficult but correct examples (far away, fast, unusual): trained with extra weight.
        "hard_folders": [],
        # Your own recordings WITHOUT the wake word, ideally real false activations.
        "negative_folders": [],
        "eval_share": 0.2,
    },
    # More speech the model must ignore, e.g. in your language (16 kHz WAV folders or
    # downloaded presets, see `download --speech`).
    "negatives": {
        "speech_folders": [],
        "background_folders": [],
        "speech_presets": [],
        "speech_clips": 6000,
        "eval_share": 0.05,
        "feature_sets": ["speech", "dinner_party", "no_speech", "dinner_party_eval"],
    },
    "tts": {
        # Piper voices (.onnx with .onnx.json beside it), relative to the project or absolute.
        "voices": [],
        # What the voices say. Phonetic spellings often sound better than the real one.
        "phrases": [],
        "samples": 2000,
        # Similar sounding phrases the model must ignore.
        "negative_phrases": [],
        "negative_samples": 1000,
        "length_scales": [0.8, 0.9, 1.0, 1.1, 1.2],
        "min_positive_duration_seconds": 0.0,
    },
    "augmentation": {
        "background_probability": 0.25,
        "background_min_snr_db": 6,
        "background_max_snr_db": 22,
        "augment_negatives": True,
        "rir_probability": 0.3,
        # Your own background recordings or impulse responses, in addition to the downloads.
        "background_folders": [],
        "rir_folders": [],
    },
    "training": {
        "device": "auto",
        "engine": "standard",
        "input_pipeline": "prefetch",
        "tfrecord_examples": 65536,
        "input_threads": 4,
        "feature_workers": 1,
        "compute_threads": 4,
        "prefetch_batches": 2,
        "validation_cache_mb": 512,
        "validation_batch_size": 1024,
        "progress_interval": 25,
        "seed": None,  # optional reproducible augmentation, sampling and model initialization
        # Optional program that runs the GPU training step elsewhere, e.g. through a
        # shared compute queue: called as executor + the worker command line.
        "executor": [],
        "model_profile": "esphome_v2_like",
        "time_mask_max_size": 0,
        "time_mask_count": 0,
        "freq_mask_max_size": 0,
        "freq_mask_count": 0,
        "steps": 20000,
        "batch_size": 128,
        "learning_rate": 0.001,
        "early_stopping_patience": 0,
        "early_stopping_min_delta": 0.0,
        "lr_patience": 0,
        "lr_factor": 0.5,
        "lr_max_reductions": 3,
        "min_learning_rate": 0.00001,
        "positive_class_weight": 1.0,
        "negative_class_weight": 20.0,
        # How often each own training recording is augmented differently.
        "own_repeat": 8,
        # Trigger recordings end shortly after the activation on some satellites.
        "satellite_negative_tail": False,
        # Additional training examples from confirmed satellite false activations.
        "trigger_mining": False,
        # Pinned strict Teacher checkpoints. Empty disables the paired training stream.
        "distillation": {"teachers": [], "weight": 0.2, "batch_fraction": 0.125, "mode": "linear"},
        # Sampling weights in the training batches.
        "weights": {
            "own": 3.0,
            "own_hard": 1.5,
            "own_negative": 4.0,
            # Recordings without the wake word from the Collector (satellite false
            # activations): own share, so a large local negative folder cannot dilute them.
            "satellite_negative": 4.0,
            "speech_extra": 5.0,
            "background_negative": 5.0,
            "mined": 4.0,
            "tts": 2.0,
            "tts_negative": 3.0,
            "speech": 10.0,
            "dinner_party": 10.0,
            "no_speech": 5.0,
        },
        "clip_duration_ms": 1500,
        # Rounds of: train, find false activations in the background audio, train again with them.
        "mining_rounds": 0,
        "mining_samples": 20000,  # negative spectrograms checked per round
        "mining_threshold": 0.4,  # averaged score above which a negative counts as found
        "eval_step_interval": 500,
    },
    "evaluation": {
        # The cutoff is the lowest one with at most this many false activations per hour.
        "max_false_accepts_per_hour": 0.5,
        # Never more sensitive than this: the background set is only a sample of real life.
        "min_probability_cutoff": 0.5,
        # Share of your own held-out non-wake-word recordings that may still trigger.
        "max_own_negative_share": 0.05,
        "sliding_window_size": 5,
        # Optional ESPHome overrides, active sensitivity first (uint8 codes).
        "device_cutoffs": [],
    },
    "deployment": {"enabled": False, "reference_model": "", "command": [], "compare_only": False},
    "export": {
        "author": "",
        "website": "",
        "tensor_arena_size": 30000,
        "minimum_esphome_version": "2024.7.0",
    },
}


class ProjectError(Exception):
    """A problem with the project folder or wakeword.yaml, with a readable message."""


def slugify(text: str) -> str:
    """'Hey Jarvis!' -> 'hey_jarvis'."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return "_".join(re.findall(r"[a-z0-9]+", text))


def _merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


@dataclass
class Project:
    root: Path
    config: dict[str, Any]

    # -- Loading --------------------------------------------------------------

    @classmethod
    def load(cls, root: str | Path) -> Project:
        root = Path(root).expanduser().resolve()
        path = root / CONFIG_NAME
        if not path.is_file():
            raise ProjectError(f"No {CONFIG_NAME} in {root}. Create one with: wake-word-trainer init")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as err:
            raise ProjectError(f"{path}: {err}") from err
        if not isinstance(data, dict):
            raise ProjectError(f"{path} must be a mapping")
        project = cls(root, _merge(DEFAULTS, data))
        project.validate()
        return project

    @classmethod
    def create(cls, root: str | Path, wake_word: str, language: str = "en", **settings: Any) -> Project:
        root = Path(root).expanduser().resolve()
        if (root / CONFIG_NAME).exists():
            raise ProjectError(f"{root / CONFIG_NAME} exists already")
        config = _merge(DEFAULTS, settings)
        config["wake_word"] = wake_word
        config["slug"] = slugify(wake_word)
        config["language"] = language
        if not config["tts"]["phrases"]:
            config["tts"]["phrases"] = [wake_word.lower()]
        project = cls(root, config)
        project.validate()
        root.mkdir(parents=True, exist_ok=True)
        (root / CONFIG_NAME).write_text(project.render_config(), encoding="utf-8")
        return project

    def render_config(self) -> str:
        """The settings that differ from the defaults, plus the essentials."""
        essentials = {key: self.config[key] for key in ("wake_word", "slug", "language")}
        changed = _diff(self.config, DEFAULTS)
        changed.update(essentials)
        ordered = {key: changed[key] for key in [*essentials, *[k for k in changed if k not in essentials]]}
        return (
            "# wake-word-trainer project; all settings and their defaults:\n"
            "# https://github.com/ChristophBellmann/wake-word-trainer#settings\n"
            + yaml.safe_dump(ordered, sort_keys=False, allow_unicode=True)
        )

    def validate(self) -> None:
        config = self.config
        if not str(config["wake_word"]).strip():
            raise ProjectError("wake_word is empty")
        if not config["slug"]:
            config["slug"] = slugify(config["wake_word"])
        if not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,63}", config["slug"]):
            raise ProjectError("slug: lower case letters, digits and _ only")
        share = config["recordings"]["eval_share"]
        if not 0 < share < 1:
            raise ProjectError("recordings.eval_share must be between 0 and 1")
        if config["evaluation"]["max_false_accepts_per_hour"] <= 0:
            raise ProjectError("evaluation.max_false_accepts_per_hour must be positive")
        if not 0 <= float(config["evaluation"]["min_probability_cutoff"]) < 1:
            raise ProjectError("evaluation.min_probability_cutoff must be 0..1")
        if not 1 <= int(config["evaluation"]["sliding_window_size"]) <= 20:
            raise ProjectError("evaluation.sliding_window_size must be 1..20")
        codes = config["evaluation"]["device_cutoffs"]
        if (
            not isinstance(codes, list)
            or any(type(code) is not int or not 1 <= code <= 254 for code in codes)
            or len(codes) != len(set(codes))
        ):
            raise ProjectError("evaluation.device_cutoffs must be distinct integer codes in 1..254")
        excluded = config["collector"].get("excluded_sha256", [])
        if not isinstance(excluded, list) or any(
            not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value) for value in excluded
        ):
            raise ProjectError("collector.excluded_sha256 must be a list of lowercase SHA-256 digests")
        if int(config["training"]["steps"]) < 1:
            raise ProjectError("training.steps must be positive")
        if type(config["training"]["satellite_negative_tail"]) is not bool:
            raise ProjectError("training.satellite_negative_tail must be a boolean")
        mining = config["training"]["trigger_mining"]
        if type(mining) is not bool or (mining and not config["deployment"]["reference_model"]):
            raise ProjectError("training.trigger_mining must be boolean and requires deployment.reference_model")
        if mining and (
            not 0 < float(config["training"]["mining_threshold"]) < 1 or int(config["training"]["mining_samples"]) < 1
        ):
            raise ProjectError("trigger_mining requires a cutoff in (0,1) and a positive sample limit")
        distillation = config["training"]["distillation"]
        if not isinstance(distillation, dict) or set(distillation) - {"mode"} != {
            "teachers",
            "weight",
            "batch_fraction",
        }:
            raise ProjectError("Invalid training.distillation configuration")
        mode = distillation.get("mode", "linear")
        if mode not in ("linear", "agreement"):
            raise ProjectError("training.distillation.mode must be linear or agreement")
        if mode == "agreement":
            for key in ("positive_class_weight", "negative_class_weight"):
                value = config["training"][key]
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ProjectError(f"Agreement distillation requires a finite, positive training.{key}")
        teachers = distillation["teachers"]
        if (
            not isinstance(teachers, list)
            or any(
                not isinstance(item, dict)
                or set(item) != {"model", "sha256"}
                or not isinstance(item["model"], str)
                or not item["model"].strip()
                or not isinstance(item["sha256"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"])
                for item in teachers
            )
            or len({item["sha256"] for item in teachers}) != len(teachers)
        ):
            raise ProjectError("training.distillation.teachers requires unique pinned Teacher checkpoints")
        for key in ("weight", "batch_fraction"):
            value = distillation[key]
            if type(value) not in (int, float) or not 0 <= value < 0.5 or (key == "batch_fraction" and not value):
                raise ProjectError(f"Invalid training.distillation.{key}")
        if teachers and (
            config["training"]["engine"] != "optimized"
            or config["training"]["clip_duration_ms"] != 1500
            or not 1 <= int(config["training"]["batch_size"]) * distillation["batch_fraction"]
        ):
            raise ProjectError("Distillation requires optimized training, 1500 ms and at least one paired example")
        if teachers:
            from .consensus import _strict_tokens

            target = _strict_tokens(config["wake_word"])
            if not target or any(_strict_tokens(phrase) != target for phrase in config["tts"]["phrases"]):
                raise ProjectError("Distillation requires only the canonical wake word as a positive TTS phrase")
        seed = config["training"].get("seed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ProjectError("training.seed must be null or an integer in 0..4294967295")
        executor = config["training"]["executor"]
        if (
            not isinstance(executor, list)
            or any(not isinstance(a, str) or not a for a in executor)
            or (executor and not Path(executor[0]).is_absolute())
        ):
            raise ProjectError("training.executor muss leer sein oder mit einem absoluten Programmpfad beginnen")
        if config["training"]["model_profile"] not in {"esphome_v2_like", "current", "current_wider"}:
            raise ProjectError("training.model_profile: esphome_v2_like, current oder current_wider erforderlich")
        if config["training"]["device"] not in {"auto", "gpu", "cpu"}:
            raise ProjectError("training.device muss auto, gpu oder cpu sein")
        if config["training"]["engine"] not in {"standard", "optimized"}:
            raise ProjectError("training.engine muss standard oder optimized sein")
        if config["training"]["input_pipeline"] not in {"python", "prefetch", "tfrecord"}:
            raise ProjectError("training.input_pipeline muss python, prefetch oder tfrecord sein")
        for key in (
            "tfrecord_examples",
            "input_threads",
            "compute_threads",
            "prefetch_batches",
            "progress_interval",
            "validation_batch_size",
            "feature_workers",
        ):
            if type(config["training"][key]) is not int or config["training"][key] < 1:
                raise ProjectError(f"training.{key} muss eine positive ganze Zahl sein")
        if (
            not all(
                1 <= config["training"][key] <= 32 for key in ("input_threads", "compute_threads", "feature_workers")
            )
            or int(config["training"]["validation_cache_mb"]) < 0
        ):
            raise ProjectError("Threads müssen 1 bis 32 und der Validierungs-Cache mindestens null sein")
        for key in ("time_mask_max_size", "time_mask_count", "freq_mask_max_size", "freq_mask_count"):
            if not 0 <= int(config["training"][key]) <= 100:
                raise ProjectError(f"training.{key} muss zwischen 0 und 100 liegen")
        if float(config["tts"]["min_positive_duration_seconds"]) < 0:
            raise ProjectError("tts.min_positive_duration_seconds muss mindestens null sein")
        if not 0 <= float(config["negatives"]["eval_share"]) < 0.5:
            raise ProjectError("negatives.eval_share muss zwischen 0 und 0,5 liegen")
        from .downloads import ALL_NEGATIVE_SETS

        if not set(config["negatives"]["feature_sets"]).issubset(ALL_NEGATIVE_SETS):
            raise ProjectError("negatives.feature_sets enthält eine unbekannte MMAP-Quelle")
        if any(int(config["training"][key]) < 0 for key in ("early_stopping_patience", "lr_patience")):
            raise ProjectError("Trainings-Patience muss mindestens null sein")
        if not 0 < float(config["training"]["lr_factor"]) < 1:
            raise ProjectError("training.lr_factor muss zwischen null und eins liegen")
        if float(config["training"]["early_stopping_min_delta"]) < 0:
            raise ProjectError("training.early_stopping_min_delta muss mindestens null sein")
        if int(config["training"]["lr_max_reductions"]) < 0 or float(config["training"]["min_learning_rate"]) < 0:
            raise ProjectError("LR-Absenkungsgrenze und minimale Lernrate müssen mindestens null sein")

        deployment = config["deployment"]
        if type(deployment.get("compare_only", False)) is not bool:
            raise ProjectError("deployment.compare_only must be a boolean")
        if deployment["enabled"]:
            if not deployment["reference_model"]:
                raise ProjectError("deployment.reference_model is required")
            command = deployment["command"]
            if not deployment.get("compare_only") and (
                not isinstance(command, list) or not command or not all(isinstance(p, str) for p in command)
            ):
                raise ProjectError("deployment.command must be a nonempty list of command arguments")

    # -- Paths ----------------------------------------------------------------

    @property
    def slug(self) -> str:
        return self.config["slug"]

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def resolve(self, value: str) -> Path:
        """A path from wakeword.yaml: ~ expanded, relative to the project folder."""
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.root / path

    @property
    def recordings(self) -> Path:
        return self.path("recordings")

    @property
    def downloads(self) -> Path:
        return self.path("downloads")

    @property
    def features(self) -> Path:
        return self.path("features")

    @property
    def model_dir(self) -> Path:
        return self.path("model")

    @property
    def export_dir(self) -> Path:
        return self.path("export")


def _diff(config: dict, defaults: dict) -> dict:
    result = {}
    for key, value in config.items():
        default = defaults.get(key)
        if isinstance(value, dict) and isinstance(default, dict):
            nested = _diff(value, default)
            if nested:
                result[key] = nested
        elif value != default:
            result[key] = value
    return result
