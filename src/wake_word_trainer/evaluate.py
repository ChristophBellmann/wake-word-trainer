"""Streaming model evaluation with an explicit continuous-listening event policy.

* Recall on your own held-out recordings (recordings/eval), each preceded by
  a second of silence and followed by half a second (a clip diagnostic).
* False activations per hour on long background recordings (dinner party
  noise, the microWakeWord evaluation set).

The device compares the mean of the last `sliding_window_size` probabilities
with `probability_cutoff`, both as 8-bit values; the cutoffs tried here are
exactly those 256 steps. The chosen cutoff is the lowest one that stays
within the false activation budget (the most sensitive allowed setting), but
not below evaluation.min_probability_cutoff.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import audio
from .features import STEP_MS
from .project import Project, ProjectError
from .recordings import LOCAL

# ESPHome 2026.9.1, micro_wake_word/streaming_model.h. These are FEATURE
# steps below the cutoff, not inference steps or a fixed elapsed cooldown.
MIN_FEATURE_STEPS_BEFORE_DETECTION = 100
AMBIENT_EVENT_POLICY = "esphome-2026.9.1-continuous-v1"
CUTOFFS = np.arange(256) / 255.0


@dataclass
class Report:
    wake_word: str
    model: str
    positives: int
    positive_source: str
    ambient_hours: float
    sliding_window_size: int
    max_false_accepts_per_hour: float
    probability_cutoff: float | None
    recall: float | None
    false_accepts_per_hour: float | None
    missed: list[str] = field(default_factory=list)
    curve: list[dict] = field(default_factory=list)
    # Own recordings without the wake word (held out): how many would wake the satellite.
    own_negatives: int = 0
    own_negatives_triggered: int | None = None
    triggered_by: list[str] = field(default_factory=list)
    # The part of them recorded by the satellites (Collector), i.e. real false activations at home.
    satellite_negatives: int = 0
    satellite_negatives_triggered: int | None = None
    # None on old reports: never retroactively claim the new event semantics.
    ambient_event_counting: dict | None = None
    device_points: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        if self.probability_cutoff is None:
            return (
                f"No cutoff meets {self.max_false_accepts_per_hour} false activations per hour "
                "(and the limit for own non-wake-word recordings); train longer or with more negative data."
            )
        text = (
            f"cutoff {self.probability_cutoff:.3f}: recognizes {self.recall:.1%} of {self.positives} "
            f"{self.positive_source} recordings, {self.false_accepts_per_hour:.2f} false activations per hour "
            f"({self.ambient_hours:.1f} h background)"
        )
        if self.own_negatives:
            text += f"; {self.own_negatives_triggered} of {self.own_negatives} own non-wake-word recordings trigger"
        if self.satellite_negatives:
            text += f" ({self.satellite_negatives_triggered} of {self.satellite_negatives} from the satellites)"
        return text


def moving_average(probabilities: np.ndarray, window: int, *, quantized: bool = False) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if len(probabilities) < window:
        return np.zeros(0)
    if quantized:
        # microWakeWord returns uint8 output codes divided by 255. Recover
        # them before summing, as ESPHome does, without cumulative float drift.
        codes = np.rint(probabilities * 255).astype(np.int64)
        cumulative = np.concatenate([[0], np.cumsum(codes)])
        return (cumulative[window:] - cumulative[:-window]) / (255 * window)
    cumulative = np.concatenate([[0.0], np.cumsum(probabilities)])
    return (cumulative[window:] - cumulative[:-window]) / window


def count_activations(
    probabilities: np.ndarray,
    cutoffs: np.ndarray = CUTOFFS,
    *,
    window: int,
    stride: int,
    quantized: bool = True,
    feature_count: int | None = None,
) -> np.ndarray:
    """Count events from RAW inference outputs, resetting the window after each.

    Matches ESPHome 2026.9.1's enabled WakeWordModel and process_probabilities_
    with VAD always open and stop_after_detection=false. Start with a zero
    window and 100 below-cutoff feature steps outstanding. Each output arrives
    on the last feature of its stride; intervening features use the last value.
    An ignored pending output can become eligible BETWEEN model invocations.

    Quantized probabilities/cutoffs are mapped to uint8 codes before comparing
    integer sums. Float inputs retain their precision as a diagnostic analogue,
    not a claim that ESPHome runs float models. Each call is a new track.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    cutoffs = np.asarray(cutoffs, dtype=np.float64)
    for values in (probabilities, cutoffs):
        if values.ndim != 1 or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
            raise ValueError("Probabilities and cutoffs must be finite one-dimensional values in [0, 1]")
    if window < 1 or stride < 1 or int(window) != window or int(stride) != stride:
        raise ValueError("Window and stride must be positive integers")
    window, stride = int(window), int(stride)
    consumed = len(probabilities) * stride
    feature_count = consumed if feature_count is None else feature_count
    if int(feature_count) != feature_count or not consumed <= feature_count < consumed + stride:
        raise ValueError("Feature count must match the raw inference output count and stride")
    if quantized:
        probabilities = np.rint(probabilities * 255).astype(np.int64)
        cutoffs = np.rint(cutoffs * 255).astype(np.int64)

    recent = np.zeros((len(cutoffs), window), dtype=probabilities.dtype)
    remaining = np.full(len(cutoffs), MIN_FEATURE_STEPS_BEFORE_DETECTION)
    pending = np.zeros(len(cutoffs), dtype=bool)
    counts = np.zeros(len(cutoffs), dtype=np.int64)
    position = 0

    def advance(steps: int) -> None:
        if not steps:
            return
        # No new output during these steps. Batch them without losing the
        # exact rearm point: any remaining steps after a detection see zeros.
        before = remaining.copy()
        remaining[:] = np.maximum(0, remaining - steps * (recent[:, position] < cutoffs))
        ready = pending & (remaining == 0)
        detected = ready & (recent.sum(axis=1) > cutoffs * window)
        pending[ready] = False  # determine_detected leaves ignored outputs pending
        counts[detected] += 1
        recent[detected] = 0
        remaining[detected] = np.maximum(
            0, MIN_FEATURE_STEPS_BEFORE_DETECTION - (steps - np.maximum(1, before[detected]))
        )

    for probability in probabilities:
        advance(stride - 1)
        position = (position + 1) % window
        recent[:, position] = probability
        pending[:] = True
        advance(1)
    advance(int(feature_count) - consumed)
    return counts


def false_accepts_per_hour(
    tracks: Iterable[np.ndarray],
    cutoffs: np.ndarray = CUTOFFS,
    *,
    window: int,
    stride: int,
    quantized: bool = True,
    feature_counts: Iterable[int] | None = None,
) -> tuple[np.ndarray, float]:
    """Continuous-listening events / feature hours, including startup/rearm time.

    Tracks contain raw inference outputs, not moving averages. Explicit feature
    counts include trailing features without a new output. This denominator is
    frontend exposure, not wall-clock uptime or VAD/assistant-adjusted uptime.
    """
    counts = np.zeros(len(cutoffs), dtype=np.int64)
    total_features = 0
    lengths = iter(feature_counts) if feature_counts is not None else None
    for track in tracks:
        frames = len(track) * stride if lengths is None else next(lengths, None)
        if frames is None:
            raise ValueError("Missing feature count for a track")
        counts += count_activations(
            track, cutoffs, window=window, stride=stride, quantized=quantized, feature_count=frames
        )
        total_features += frames
    if lengths is not None and next(lengths, None) is not None:
        raise ValueError("More feature counts than tracks")
    hours = total_features * STEP_MS / 1000 / 3600
    if hours == 0:
        raise ProjectError("No background audio to measure false activations")
    return counts / hours, hours


def choose(
    faph: np.ndarray,
    budget: float,
    minimum: float = 0.0,
    negative_share: np.ndarray | None = None,
    max_negative_share: float = 1.0,
) -> int | None:
    """Index of the lowest (most sensitive) cutoff within the budget, not below minimum,
    and with at most max_negative_share of the own negative recordings triggering."""
    ok = (faph <= budget) & (CUTOFFS[: len(faph)] >= minimum - 1e-9)
    if negative_share is not None:
        ok &= negative_share <= max_negative_share + 1e-9
    allowed = np.flatnonzero(ok)
    return int(allowed[0]) if len(allowed) else None


def _positives(project: Project) -> tuple[list[Path], str]:
    own = audio.wavs(project.recordings / "eval")
    if own:
        return own, "own"
    from .features import _holdout

    _, _, test = _holdout(audio.wavs(project.path("tts", "positive")))
    if not test:
        raise ProjectError("No recordings to evaluate on: run fetch (or generate) first")
    return test, "synthetic"


def _ambient_tracks(downloads: Path, extra: Iterable[Path] = ()) -> list[np.ndarray]:
    from mmap_ninja.ragged import RaggedMmap

    roots = [downloads / "negative_datasets" / "dinner_party_eval" / "testing_ambient", *extra]
    tracks = []
    for root in roots:
        for mmap in sorted(Path(root).glob("**/*_mmap")):
            tracks.extend(np.asarray(item) for item in RaggedMmap(str(mmap)))
    if not tracks:
        raise ProjectError("Background set missing: run download first")
    return tracks


@dataclass
class Measurement:
    """Raw scores of one model on the evaluation data, before choosing a cutoff."""

    model: Path
    window: int
    positives: list[Path]
    positive_source: str
    positive_peaks: np.ndarray
    negatives: list[Path]
    negative_peaks: np.ndarray
    faph: np.ndarray
    hours: float
    ambient_event_counting: dict | None = None
    satellite_peaks: dict[Path, np.ndarray] = field(default_factory=dict)

    def recall(self, index: int) -> float:
        return float((self.positive_peaks > CUTOFFS[index]).mean()) if len(self.positive_peaks) else 0.0

    def triggered(self, index: int) -> int:
        return int((self.negative_peaks > CUTOFFS[index]).sum())

    def negative_share(self) -> np.ndarray | None:
        if not len(self.negative_peaks):
            return None
        return np.array([(self.negative_peaks > cutoff).mean() for cutoff in CUTOFFS])

    def choose(self, settings: dict) -> int | None:
        minimum = float(settings["min_probability_cutoff"])
        if self.ambient_event_counting is not None:
            # At zero no feature can be strictly below the cutoff. Its zero
            # event rate is a permanently disarmed detector, not a usable
            # setting, even when the separate clip-peak recall is positive.
            minimum = max(minimum, float(CUTOFFS[1]))
        return choose(
            self.faph,
            float(settings["max_false_accepts_per_hour"]),
            minimum,
            self.negative_share(),
            float(settings["max_own_negative_share"]),
        )


def device_features(features: np.ndarray) -> np.ndarray:
    """Reproduce ESPHome micro_wake_word's integer microfrontend conversion."""
    if features.ndim != 2 or features.shape[1] != 40:
        raise ProjectError("Expected 40 microfrontend bins")
    if features.dtype == np.uint16:
        raw = features.astype(np.int32)
    elif np.issubdtype(features.dtype, np.floating):
        # generate_features_for_clip returns raw * 10 / 256, unlike the raw ambient sets.
        values = features * 25.6
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 65535)):
            raise ProjectError("Invalid scaled microfrontend features")
        raw = np.rint(values).astype(np.int32)
        if not np.allclose(features, raw * 0.0390625, rtol=0, atol=1e-5):
            raise ProjectError("Unknown microfrontend scaling")
    else:
        raise ProjectError("Expected raw uint16 or scaled microfrontend features")
    return np.clip((raw * 256 + 333) // 666 - 128, -128, 127).astype(np.int8)


def stream(model_path: Path, features: np.ndarray, *, device: bool) -> np.ndarray:
    """Start independent recordings with empty streaming state, never reset within a track."""
    from microwakeword.inference import Model

    model = Model(str(model_path))
    if device:
        if not getattr(model, "is_quantized_model", False):
            raise ProjectError("Device cutoffs require a quantized ESPHome model")
        features = device_features(features)
    predictions = np.asarray(model.predict_spectrogram(features))
    if not np.isfinite(predictions).all():
        raise ProjectError("Invalid model predictions")
    return predictions


def measure(project: Project, model_path: Path, downloads: Path, window: int, ambient_extra: Iterable[Path] = ()):
    from microwakeword.audio.audio_utils import generate_features_for_clip
    from microwakeword.inference import Model

    # A streaming model takes `stride` feature frames per inference: that is its input length.
    model = Model(str(model_path))
    quantized = getattr(model, "is_quantized_model", False)
    device = bool(project.config["evaluation"].get("device_cutoffs"))

    def scores(spectrogram: np.ndarray) -> np.ndarray:
        return moving_average(
            stream(model_path, spectrogram, device=device),
            window,
            quantized=quantized,
        )

    satellite_peaks = {}

    def peak(path: Path, satellite: bool) -> float:
        samples = audio.read(path)
        # A trigger can depend on where speech starts relative to the frontend
        # and the inference stride. Sweep one period at 1 ms resolution.
        period = int(model.stride) * STEP_MS if device and satellite else 1
        peaks = np.empty(period)
        for offset in range(period):
            padded = np.pad(samples, (audio.RATE + offset * audio.RATE // 1000, audio.RATE // 2))
            averaged = scores(generate_features_for_clip(padded, STEP_MS))
            peaks[offset] = averaged.max() if len(averaged) else 0.0
        if device and satellite:
            satellite_peaks[path] = peaks
        return float(peaks[0])

    positives, source = _positives(project)
    negatives = audio.wavs(project.recordings / "negative" / "eval")
    # Preserve the input dtype until the raw/scaled microfrontend conversion.
    ambient = _ambient_tracks(downloads, ambient_extra)
    faph, hours = false_accepts_per_hour(
        (stream(model_path, track, device=device) for track in ambient),
        window=window,
        stride=model.stride,
        quantized=quantized,
        feature_counts=(len(track) for track in ambient),
    )
    return Measurement(
        model=model_path,
        window=window,
        positives=positives,
        positive_source=source,
        positive_peaks=np.array([peak(path, source == "own" and path.parent.name != LOCAL) for path in positives]),
        negatives=negatives,
        negative_peaks=np.array([peak(path, path.parent.name != LOCAL) for path in negatives]),
        satellite_peaks=satellite_peaks,
        faph=faph,
        hours=hours,
        ambient_event_counting={
            "policy": AMBIENT_EVENT_POLICY,
            "quantized": quantized,
            "stride": int(model.stride),
            "feature_step_ms": STEP_MS,
            "rearm_below_cutoff_feature_steps": MIN_FEATURE_STEPS_BEFORE_DETECTION,
            "vad_gate": "always_open",
            "stop_after_detection": False,
            "reset_per_track": True,
            "input_conversion": "esphome_int8" if device else "model",
            "duration_basis": "feature_frames",
        },
    )


def device_point(m: Measurement, code: int) -> dict:
    """Exact counts at an override used on the device, independent of manifest tuning."""

    def counts(paths, peaks):
        groups = {}
        for path, peak in zip(paths, peaks, strict=True):
            group = groups.setdefault(path.parent.name, {"clips": 0, "triggered": 0})
            group["clips"] += 1
            group["triggered"] += int(peak > CUTOFFS[code])
        return groups

    point = {
        "code": code,
        "window": m.window,
        "positives": counts(m.positives, m.positive_peaks),
        "negatives": counts(m.negatives, m.negative_peaks),
        "ambient_events": round(float(m.faph[code]) * m.hours),
        "ambient_hours": m.hours,
    }
    if m.satellite_peaks:
        # Count each recording once. A positive must pass every offset, a
        # negative fails if any offset triggers. Keep normal peaks separate.
        positive = [p for p in m.positives if p in m.satellite_peaks]
        negative = [p for p in m.negatives if p in m.satellite_peaks]
        (period,) = {len(row) for row in m.satellite_peaks.values()}
        point["phase_test"] = {
            "period_ms": period,
            "positives": counts(positive, (m.satellite_peaks[p].min() for p in positive)),
            "negatives": counts(negative, (m.satellite_peaks[p].max() for p in negative)),
        }
    return point


def report(project: Project, m: Measurement, index: int | None, budget: float) -> Report:
    def rel(path: Path) -> str:
        return str(path.relative_to(project.root))

    result = Report(
        wake_word=project.config["wake_word"],
        model=str(m.model),
        positives=len(m.positives),
        positive_source=m.positive_source,
        ambient_hours=round(m.hours, 3),
        sliding_window_size=m.window,
        max_false_accepts_per_hour=budget,
        probability_cutoff=None if index is None else round(float(CUTOFFS[index]), 4),
        recall=None if index is None else round(m.recall(index), 4),
        false_accepts_per_hour=None if index is None else round(float(m.faph[index]), 3),
        curve=[
            {"cutoff": round(float(CUTOFFS[i]), 4), "recall": round(m.recall(i), 4), "faph": round(float(m.faph[i]), 3)}
            for i in range(0, 256, 5)
        ],
        own_negatives=len(m.negatives),
        satellite_negatives=sum(path.parent.name != LOCAL for path in m.negatives),
        ambient_event_counting=m.ambient_event_counting,
        device_points=[
            device_point(m, code) for code in project.config.get("evaluation", {}).get("device_cutoffs", [])
        ],
    )
    if index is not None:
        cutoff = CUTOFFS[index]
        result.missed = [rel(p) for p, s in zip(m.positives, m.positive_peaks, strict=True) if s <= cutoff]
        if m.negatives:
            result.own_negatives_triggered = m.triggered(index)
            result.triggered_by = [rel(p) for p, s in zip(m.negatives, m.negative_peaks, strict=True) if s > cutoff]
            result.satellite_negatives_triggered = int(
                sum(
                    path.parent.name != LOCAL and score > cutoff
                    for path, score in zip(m.negatives, m.negative_peaks, strict=True)
                )
            )
    return result


def evaluate(project: Project, model_path: Path, downloads: Path, ambient_extra: Iterable[Path] = ()) -> Report:
    """Evaluate the trained model and choose its cutoff; writes report.json."""
    settings = project.config["evaluation"]
    budget = float(settings["max_false_accepts_per_hour"])
    m = measure(project, model_path, downloads, int(settings["sliding_window_size"]), ambient_extra)
    result = report(project, m, m.choose(settings), budget)
    project.path("report.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result


def compare(project: Project, models: list[Path], downloads: Path) -> list[dict]:
    """Several models (e.g. the one in use and a new one) on exactly the same data.

    Each model is measured with its own manifest (<model>.json beside the
    .tflite, if present): its sliding window, and at its own cutoff as well as
    at the cutoff the budget allows. Writes compare.json."""
    settings = project.config["evaluation"]
    budget = float(settings["max_false_accepts_per_hour"])
    rows = []
    for model_path in models:
        manifest_path = model_path.with_suffix(".json")
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        micro = manifest.get("micro", {})
        window = int(micro.get("sliding_window_size", settings["sliding_window_size"]))
        m = measure(project, model_path, downloads, window)
        row = {"model": str(model_path), "budget": asdict(report(project, m, m.choose(settings), budget))}
        if "probability_cutoff" in micro and (not settings.get("device_cutoffs") or "sliding_window_size" in micro):
            index = round(float(micro["probability_cutoff"]) * 255)
            row["own_cutoff"] = asdict(report(project, m, index, budget))
        rows.append(row)
    project.path("compare.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
