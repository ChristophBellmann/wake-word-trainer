"""Synthetic ESPHome inputs and paired measurements. No firmware, audio or GPU required."""

import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from wake_word_trainer import audit, deployment, evaluate, pipeline
from wake_word_trainer.project import Project, ProjectError


@pytest.mark.parametrize("codes", [250, [0], [255], [True], [250.0], ["250"], [250, 240, 250]])
def test_invalid_device_codes(tmp_path, codes):
    with pytest.raises(ProjectError, match="device_cutoffs"):
        Project.create(tmp_path, "Hey Nova", evaluation={"device_cutoffs": codes})


def test_compare_only_must_be_explicit_boolean(tmp_path):
    with pytest.raises(ProjectError, match="compare_only"):
        Project.create(tmp_path, "Hey Nova", deployment={"compare_only": "false"})


def test_frontend_integer_rounding_saturation_and_scaled_clip_equivalence():
    raw = np.array([0, 1, 2, 331, 332, 333, 334, 335, 650, 653, 662, 663, 666, 65535], dtype=np.uint16)
    expected = [-128, -128, -127, -1, 0, 0, 0, 1, 122, 123, 126, 127, 127, 127]
    bins = np.repeat(raw[:, None], 40, axis=1)
    for features in (bins, bins.astype(np.float32) * (10 / 256)):
        result = evaluate.device_features(features)
        assert result.dtype == np.int8
        np.testing.assert_array_equal(result, np.repeat(np.array(expected)[:, None], 40, axis=1))


@pytest.mark.parametrize("features", [np.zeros((2, 39)), np.ones((2, 40), np.int8), np.full((2, 40), 0.1)])
def test_unknown_feature_contract_is_rejected(features):
    with pytest.raises(ProjectError):
        evaluate.device_features(features)


def test_evaluation_and_audit_each_use_fresh_int8_streams(tmp_path, monkeypatch):
    p = Project.create(tmp_path, "Hey Nova", evaluation={"device_cutoffs": [250, 240], "sliding_window_size": 2})
    model = p.path("model.tflite")
    model.write_bytes(b"fixture")
    model.with_suffix(".json").write_text('{"micro": {"probability_cutoff": 0.8, "sliding_window_size": 2}}')
    clips = [p.recordings / part / "room" / name for part, name in (("eval", "yes.wav"), ("negative/eval", "no.wav"))]
    for clip in clips:
        clip.parent.mkdir(parents=True)
        clip.touch()
    seen = []

    class Model:
        stride = 1
        is_quantized_model = True

        def __init__(self, path):
            self.used = False

        def predict_spectrogram(self, features):
            assert not self.used, "Streaming state leaked across independent inputs"
            self.used = True
            assert features.dtype == np.int8
            seen.append(len(features))
            return (features[:, 0].astype(float) + 128) / 255

    def frontend(samples, step):
        # Flip both decisions at exactly 7 ms offset.
        shifted = len(samples) == 24001 + 7 * 16
        trigger = bool(samples.max()) != shifted
        return np.full((3, 40), (653 if trigger else 650) * 10 / 256, np.float32)

    monkeypatch.setitem(sys.modules, "microwakeword.inference", SimpleNamespace(Model=Model))
    monkeypatch.setitem(
        sys.modules, "microwakeword.audio.audio_utils", SimpleNamespace(generate_features_for_clip=frontend)
    )
    track = np.zeros((102, 40), np.uint16)
    track[-2:] = 653
    monkeypatch.setattr(evaluate, "_ambient_tracks", lambda *_: [track, track.copy()])
    monkeypatch.setattr(evaluate.audio, "read", lambda path: np.array([float(str(path) == str(clips[0]))]))
    result = evaluate.measure(p, model, tmp_path, 2)
    primary, lower = evaluate.report(p, result, 204, 0.5).device_points
    assert sorted(seen) == [3] * 20 + [102, 102]
    assert primary["ambient_events"] == 2
    assert primary["positives"] == {"room": {"clips": 1, "triggered": 1}}
    assert primary["negatives"] == {"room": {"clips": 1, "triggered": 0}}  # equality with code 250
    assert lower["negatives"]["room"]["triggered"] == 1
    assert primary["phase_test"] == {
        "period_ms": 10,
        "positives": {"room": {"clips": 1, "triggered": 0}},
        "negatives": {"room": {"clips": 1, "triggered": 1}},
    }
    assert lower["phase_test"]["positives"]["room"]["triggered"] == 1

    items = [
        {"sha256": key * 64, "sources": [{"label": "unlabelled", "path": str(path)}]}
        for key, path in zip("ab", clips, strict=True)
    ]
    monkeypatch.setattr(audit, "inventory", lambda *_: items)
    monkeypatch.setattr(audit, "Recognizer", lambda *_: lambda samples: ("", []))
    audit.run(p, [], p.path("audit"), models=[model])
    rows = [json.loads(line) for line in p.path("audit", "clips.jsonl").read_text().splitlines()]
    assert len(seen) == 24 and all("error" not in row for row in rows)
    assert [row["scores"][0]["peak"] for row in rows] == [251 / 255, 250 / 255]
    for row in rows:
        assert row["scores"][0]["cutoff"] == 250 / 255
        assert row["scores"][0]["input_conversion"] == "esphome_int8"

    Model.is_quantized_model = False
    with pytest.raises(ProjectError, match="quantized"):
        evaluate.stream(model, track, device=True)


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    p = Project.create(
        tmp_path,
        "Hey Nova",
        evaluation={"device_cutoffs": [250, 240, 230]},
        deployment={"enabled": True, "reference_model": "reference.tflite", "compare_only": True},
    )
    p.export_dir.mkdir()
    candidate, reference = p.export_dir / "hey_nova.tflite", p.path("reference.tflite")
    for path, code in ((candidate, 253), (reference, 252)):
        path.write_bytes(path.name.encode())
        path.with_suffix(".json").write_text(
            json.dumps({"micro": {"probability_cutoff": code / 255, "sliding_window_size": 5}})
        )
    p.path("report.json").write_text("{}")

    def measure(project, path, downloads, window):
        # At both manifests no false activations. Only the deployed model
        # triggers on the first negative at the real primary setting.
        paths = [p.recordings / room / f"{n}.wav" for room in ("east", "west") for n in range(2)]
        m = evaluate.Measurement(
            model=path,
            window=window,
            positives=paths,
            positive_source="own",
            positive_peaks=np.array([255, 235, 255, 248]) / 255,
            negatives=[f.with_name("negative_" + f.name) for f in paths],
            negative_peaks=np.array([248 if path == candidate else 251, 240, 240, 244]) / 255,
            faph=np.zeros(256),
            hours=20.0,
        )
        for clips, peaks in ((m.positives, m.positive_peaks), (m.negatives, m.negative_peaks)):
            m.satellite_peaks.update({f: np.repeat(value, 30) for f, value in zip(clips, peaks, strict=True)})
        return m

    monkeypatch.setattr(evaluate, "measure", measure)
    monkeypatch.setattr(deployment.subprocess, "run", lambda *a, **k: pytest.fail("unexpected deployment"))
    return p, candidate, reference


def test_manifest_and_device_results_are_both_required(comparison):
    p, _, _ = comparison
    result = deployment.assess(p, p.root)
    assert result["passed"] and result["compare_only"]
    new, old = result["candidate"], result["reference"]
    assert new["probability_cutoff"] == round(253 / 255, 4)
    assert old["probability_cutoff"] == round(252 / 255, 4)
    assert [point["code"] for point in new["device_points"]] == [250, 240, 230]
    assert deployment.device_decision(new, old, p.config["evaluation"])[0]
    assert not deployment.decision(dict(new, recall=0.25), old, p.config["evaluation"])[0]
    assert not deployment.decision(dict(new, false_accepts_per_hour=0.05), old, p.config["evaluation"])[0]


@pytest.mark.parametrize("case", ["missing", "both_missing", "period", "clips", "negative", "positive", "override"])
def test_phase_regressions_and_incomplete_sweeps_block_release(comparison, case):
    p, _, _ = comparison
    result = deployment.assess(p, p.root)
    new, old = result["candidate"], result["reference"]
    primary, lower, _ = new["device_points"]
    phase = primary["phase_test"]
    if case == "missing":
        del phase["negatives"]["east"]
    elif case == "both_missing":
        del primary["phase_test"], old["device_points"][0]["phase_test"]
    elif case == "period":
        phase["period_ms"] = 20
    elif case == "clips":
        phase["positives"]["west"]["clips"] += 1
    elif case == "negative":
        phase["negatives"]["east"]["triggered"] = 1
    elif case == "positive":
        phase["positives"]["west"]["triggered"] = 0
    else:
        lower["phase_test"]["negatives"]["east"]["triggered"] += 1
    assert not deployment.decision(new, old, p.config["evaluation"])[0]


def test_select_round_at_device_cutoffs_before_using_tuned_recall(comparison):
    p, _, _ = comparison
    settings = p.config["evaluation"]
    result = deployment.assess(p, p.root)
    old = evaluate.Report(**result["reference"])
    new = evaluate.Report(**result["candidate"])
    new.recall, old.recall = 0.6, 0.8
    assert pipeline.better(new, old, settings)
    assert not pipeline.better(old, new, settings)
    silent = deepcopy(new)
    silent.recall = 0.0
    assert not pipeline.better(silent, old, settings)
    assert pipeline.better(old, new)
    assert not pipeline.better(new, old, {})
    tied = deepcopy(new)
    tied.recall = 0.9
    assert pipeline.better(tied, new, settings)
    tied.device_points[2]["phase_test"]["positives"]["west"]["triggered"] -= 1
    assert not pipeline.better(tied, new, settings)
    tied.device_points.clear()
    assert not pipeline.better(tied, new, settings)


def test_incremental_round_progress_never_relaxes_release(comparison):
    p, _, _ = comparison
    settings = p.config["evaluation"]
    result = deployment.assess(p, p.root)
    old = evaluate.Report(**result["reference"])
    new = evaluate.Report(**result["candidate"])
    for row in (old, new):
        row.device_points[0]["phase_test"]["negatives"]["west"]["triggered"] += 1
    assert pipeline.better(new, old, settings)
    assert not deployment.decision(result["candidate"], result["reference"], settings)[0]


def test_phase_improvement_alone_cannot_bypass_existing_release_gate(comparison):
    p, _, _ = comparison
    result = deployment.assess(p, p.root)
    new = result["candidate"]
    old = deepcopy(new)
    old["device_points"][0]["phase_test"]["negatives"]["east"]["triggered"] = 1
    assert not deployment.decision(new, old, p.config["evaluation"])[0]


@pytest.mark.parametrize("which", ["candidate", "reference"])
@pytest.mark.parametrize("missing", ["sliding_window_size", "probability_cutoff"])
def test_missing_manifest_cutoff_cannot_be_replaced_by_budget(comparison, which, missing):
    p, candidate, reference = comparison
    path = candidate if which == "candidate" else reference
    manifest = json.loads(path.with_suffix(".json").read_text())
    del manifest["micro"][missing]
    path.with_suffix(".json").write_text(json.dumps(manifest))
    assert not deployment.assess(p, p.root)["passed"]


@pytest.mark.parametrize(
    "case", ["positive", "negative", "ambient", "own", "same", "samples", "window", "missing", "exposure", "budget"]
)
def test_device_regressions_and_incomplete_measurements_block_rollout(comparison, case):
    p, _, _ = comparison
    result = deployment.assess(p, p.root)
    new, old = result["candidate"], result["reference"]
    primary, neighbor, _ = new["device_points"]
    if case in {"positive", "negative"}:
        # An improvement in one room must not hide a regression in the other.
        groups = neighbor[case + "s"]
        groups["east"]["triggered"] += 1
        groups["west"]["triggered"] -= 1
    elif case == "ambient":
        primary["ambient_events"] = old["device_points"][0]["ambient_events"] = 1
    elif case == "own":
        primary["negatives"]["east"]["triggered"] = 1
        primary["positives"]["east"]["triggered"] += 1
    elif case == "same":
        old["device_points"][0] = primary
        new["recall"] = 1.0  # improvement only at the manifest
    elif case == "samples":
        neighbor["negatives"]["west"]["clips"] += 1
    elif case == "window":
        neighbor["window"] += 1
    elif case == "exposure":
        neighbor["ambient_hours"] -= 1
    elif case == "budget":
        neighbor["ambient_events"] = old["device_points"][1]["ambient_events"] = 11
    else:
        new["device_points"].pop()
    assert not deployment.device_decision(new, old, p.config["evaluation"])[0]
    assert not deployment.decision(new, old, p.config["evaluation"])[0]


def test_compare_only_is_binding_even_after_switching_modes(comparison):
    p, _, reference = comparison
    assert deployment.assess(p, p.root)["passed"]
    assert not deployment.deploy(p)
    assert json.loads(p.path("deployment.json").read_text())["state"] == "blocked"
    p.config["deployment"].update(compare_only=False, command=["unused"])
    assert not deployment.deploy(p)
    assert json.loads(p.path("deployment.json").read_text())["state"] == "blocked"
    assert reference.read_bytes() == b"reference.tflite"


@pytest.mark.parametrize("codes", [[], [250, 239, 230], [240, 250, 230]])
def test_deploy_rechecks_device_settings(comparison, codes):
    p, _, _ = comparison
    p.config["deployment"].update(compare_only=False, command=["unused"])
    assert deployment.assess(p, p.root)["passed"]
    p.config["evaluation"]["device_cutoffs"] = codes
    assert not deployment.deploy(p)
    assert json.loads(p.path("deployment.json").read_text())["state"] == "blocked"
