"""Hard negative mining: what the trained model wrongly reacts to becomes training data.

The streaming model scores negative *training* sets only. Optional trigger
mining starts with the deployed reference before round one and stores bounded,
deduplicated satellite peaks alongside ordinary mined negatives.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio
from .datasets import digest
from .evaluate import moving_average, stream
from .features import STEP_MS, write_mmap
from .project import Project, ProjectError
from .recordings import LOCAL

Log = Callable[[str], None]
NEGATIVE_SETS = ("speech", "dinner_party", "no_speech")
OWN_NEGATIVE_SETS = ("own_negative", "satellite_negative", "speech_extra", "tts_negative")
MAX_TRIGGERS = 256  # across all rounds
FRONTEND_WINDOW_MS = 30
NEAR_DUPLICATE_COSINE = 0.995


def reference_model(project: Project) -> Path:
    reference = project.resolve(project.config["deployment"]["reference_model"])
    if not reference.is_file():
        raise ProjectError("Trigger mining needs an existing deployment.reference_model")
    return reference


def needs_reset(project: Project) -> bool:
    """Never carry trigger crops across runs, even after disabling the option."""
    return project.config["training"].get("trigger_mining", False) or any(
        (project.features / "mined/training").glob("triggers*_mmap")
    )


def sources(project: Project, downloads: Path) -> list[Path]:
    roots = [downloads / "negative_datasets" / name / "training" for name in NEGATIVE_SETS]
    # In trigger mode we mine these from the original full recordings below,
    # never from their randomly cropped or augmented training copies.
    roots += [
        project.features / name / "training"
        for name in OWN_NEGATIVE_SETS
        if name != "satellite_negative" or not project.config["training"].get("trigger_mining")
    ]
    return [mmap for root in roots if root.is_dir() for mmap in sorted(root.glob("*_mmap"))]


def _sample(mmaps: list[Path], limit: int) -> Iterator[np.ndarray]:
    """Up to `limit` spectrograms, evenly spread over all sources."""
    from mmap_ninja.ragged import RaggedMmap

    opened = [RaggedMmap(str(path)) for path in mmaps]
    total = sum(len(item) for item in opened)
    if total == 0 or limit <= 0:
        return
    step = max(1.0, total / limit)
    for item in opened:
        share = max(1, round(len(item) / step))
        for index in np.linspace(0, len(item) - 1, share).astype(int):
            yield np.asarray(item[int(index)])


def _peak_end(model, index: int, window: int) -> int:
    """Exclusive feature end of the last prediction in a valid moving average."""
    return int(model.input_feature_slices) + (index + window - 1) * int(model.stride)


def _crop(features: np.ndarray, end: int, duration_ms: int) -> np.ndarray:
    """Keep causal context through the peak. The trainer left-pads short windows."""
    if not 0 < end <= len(features) or duration_ms < STEP_MS:
        raise ProjectError("Streaming output does not match the model's feature stride")
    cropped = features[max(0, end - duration_ms // STEP_MS) : end]
    # A single RaggedMmap requires one dtype. Never persist device int8 inputs.
    if cropped.dtype == np.uint16:
        return cropped.astype(np.float32) * 0.0390625
    return cropped.astype(np.float32)


def _signature(features: np.ndarray) -> np.ndarray:
    """Coarse time/frequency energy pattern of the last second, insensitive to gain."""
    tail = np.zeros((100, 40), np.float32)
    tail[-min(len(features), 100) :] = features[-100:]
    bins = tail.reshape(10, 10, 10, 4).mean(axis=(1, 3)).ravel()
    bins -= bins.mean()
    norm = np.linalg.norm(bins)
    return bins / norm if norm else np.full_like(bins, 0.1)


def _satellites(project: Project) -> dict[str, Path]:
    """Only Collector training negatives from the successful feature preflight."""
    check = project.path("dataset-check.json")
    if not check.is_file() or json.loads(check.read_text())["issues"]:
        raise ProjectError("Trigger mining requires a successful dataset preflight")
    train = project.recordings / "negative" / "train"
    excluded = set(project.config["collector"].get("excluded_sha256", []))
    clips = {}
    with project.path("dataset-manifest.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            row = json.loads(line)
            if row["role"] != "train_negative" or row["sha256"] in excluded:
                continue
            path = Path(row["path"])
            if path.parent.parent != train or path.parent.name == LOCAL:
                continue
            if path.resolve() != path:
                raise ProjectError("Unexpected link in satellite training recordings")
            clips.setdefault(row["sha256"], path)
    return clips


@dataclass
class _Hit:
    sha: str
    peak: float
    end: int
    crop: np.ndarray
    pattern: np.ndarray


def _previous_hits(root: Path, reports: Path, round_number: int) -> tuple[set[str], list[np.ndarray]]:
    seen = set()
    patterns = []
    for previous in range(1, round_number):
        report = reports / f"round{previous:02d}.json"
        if not report.is_file():
            continue
        hits = json.loads(report.read_text())["hits"]
        if hits:
            from mmap_ninja.ragged import RaggedMmap

            seen.update(hit["source_sha256"] for hit in hits)
            data = RaggedMmap(root / f"triggers{previous:02d}_mmap", mode="r")
            patterns.extend(_signature(item) for item in data)
    return seen, patterns


def mine_triggers(project: Project, model_path: Path, round_number: int, log: Log = print) -> tuple[int, int]:
    """Locate hard negatives on unmodified satellite audio with a fresh device stream per clip."""
    settings = project.config["training"]
    if not settings.get("trigger_mining"):
        return 0, 0

    from microwakeword.audio.audio_utils import generate_features_for_clip
    from microwakeword.inference import Model

    clips = _satellites(project)
    limit = int(settings["mining_samples"])
    manifest = model_path.with_suffix(".json")
    micro = json.loads(manifest.read_text()).get("micro", {}) if manifest.is_file() else {}
    window = int(micro.get("sliding_window_size", project.config["evaluation"]["sliding_window_size"]))
    if not 1 <= window <= 20 or micro.get("feature_step_size", STEP_MS) != STEP_MS:
        raise ProjectError("Incompatible device manifest for trigger mining")
    threshold = float(settings["mining_threshold"])
    model_sha = digest(model_path)
    model = Model(str(model_path))
    root = project.features / "mined" / "training"
    reports = project.path("trigger-mining")
    reports.mkdir(mode=0o700, exist_ok=True)
    seen, patterns = _previous_hits(root, reports, round_number)
    if not seen.issubset(clips):
        raise ProjectError("Satellite training set changed between mining rounds")
    available = MAX_TRIGGERS - len(patterns)
    checked = 0
    selected: list[_Hit] = []
    # Hash order gives a reproducible sample across devices and recording times.
    for sha in sorted(clips.keys() - seen):
        if checked >= limit or available <= 0:
            break
        path = clips[sha]
        if digest(path) != sha:
            raise ProjectError("Satellite training clip changed after preflight")
        # Match evaluate.measure's leading/trailing silence, including delayed peaks.
        padded = np.concatenate(
            [np.zeros(audio.RATE, np.float32), audio.read(path), np.zeros(audio.RATE // 2, np.float32)]
        )
        features = generate_features_for_clip(padded, STEP_MS)
        scores = moving_average(stream(model_path, features, device=True), window, quantized=True)
        checked += 1
        # Ignore scores produced entirely by the one-second silence prefix.
        prefix = 1 + (1000 - FRONTEND_WINDOW_MS) // STEP_MS
        first = max(0, 1 + (prefix - _peak_end(model, 0, window)) // int(model.stride))
        if first >= len(scores):
            continue
        index = first + int(np.argmax(scores[first:]))
        peak = float(scores[index])
        if peak <= threshold:
            continue
        end = _peak_end(model, index, window)
        crop = _crop(features, end, int(settings["clip_duration_ms"]))
        pattern = _signature(crop)
        if any(np.dot(pattern, previous) >= NEAR_DUPLICATE_COSINE for previous in patterns):
            continue
        # Keep the strongest instance of a near repetition. Never retain all
        # triggering spectrograms in memory, even on a large TV corpus.
        replace = next(
            (i for i, hit in enumerate(selected) if np.dot(pattern, hit.pattern) >= NEAR_DUPLICATE_COSINE), None
        )
        if replace is None and len(selected) == available:
            replace = min(range(available), key=lambda i: selected[i].peak)
        candidate = _Hit(sha, peak, end, crop, pattern)
        if replace is None:
            selected.append(candidate)
        elif peak > selected[replace].peak:
            selected[replace] = candidate

    # stream() opens a fresh interpreter per clip. Do not mix model revisions.
    if digest(model_path) != model_sha:
        raise ProjectError("Reference model changed during trigger mining")
    target = root / f"triggers{round_number:02d}_mmap"
    if selected:
        write_mmap(target, (hit.crop for hit in selected))
    elif target.exists():
        raise ProjectError("Stale satellite mining output, reset mining before training again")
    report = {
        "round": round_number,
        "model_sha256": model_sha,
        "checked": checked,
        "stored": len(selected),
        "threshold": threshold,
        "window": window,
        "hits": [
            {
                "source_sha256": hit.sha,
                "peak": hit.peak,
                "peak_ms": FRONTEND_WINDOW_MS + (hit.end - 1) * STEP_MS - 1000,
            }
            for hit in selected
        ],
    }
    output = reports / f"round{round_number:02d}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    output.chmod(0o600)
    log(f"Trigger mining round {round_number}: stored {len(selected)} of {checked} satellite negatives")
    return checked, len(selected)


def mine(project: Project, model_path: Path, downloads: Path, round_number: int, log: Log = print) -> tuple[int, int]:
    """Returns (spectrograms checked, false activations stored)."""
    from microwakeword.inference import Model

    settings = project.config["training"]
    threshold = float(settings["mining_threshold"])
    window = int(project.config["evaluation"]["sliding_window_size"])
    model = Model(str(model_path))
    trigger = settings.get("trigger_mining", False)
    device = trigger or bool(project.config["evaluation"].get("device_cutoffs"))
    checked = 0
    found: list[np.ndarray] = []
    for spectrogram in _sample(sources(project, downloads), int(settings["mining_samples"])):
        checked += 1
        averaged = moving_average(
            stream(model_path, spectrogram, device=device),
            window,
            quantized=getattr(model, "is_quantized_model", False),
        )
        if len(averaged) and averaged.max() > threshold:
            if trigger:
                end = _peak_end(model, int(np.argmax(averaged)), window)
                spectrogram = _crop(spectrogram, end, int(settings["clip_duration_ms"]))
            found.append(spectrogram)
    log(f"Mining round {round_number}: {len(found)} of {checked} negative spectrograms activate the model")
    if found:
        write_mmap(project.features / "mined" / "training" / f"round{round_number:02d}_mmap", iter(found))
    return checked, len(found)


def reset(project: Project) -> None:
    mined = project.features / "mined"
    if mined.exists():
        shutil.rmtree(mined)
    for report in project.path("trigger-mining").glob("round[0-9][0-9]*.json"):
        if report.stem.removeprefix("round").isdigit():
            report.unlink()
