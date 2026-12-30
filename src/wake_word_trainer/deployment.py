"""Compare with the deployed model and run a locally configured firmware rollout.

The HTTP caller cannot choose paths or commands. Training completion and
firmware deployment have separate states, so a failed OTA never erases a
successful training. Runtime state and reference models stay in the project.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .project import Project, ProjectError
from .state import now


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _device_groups(point: dict, own: bool) -> dict | None:
    """Check that the phase sweep covers exactly the satellite recordings."""
    from .features import STEP_MS
    from .recordings import LOCAL

    groups = {label: point.get(label, {}) for label in ("positives", "negatives")}
    phase = point.get("phase_test", {})
    for label in ("positives", "negatives"):
        normal = groups[label]
        expected = {key for key in normal if key != LOCAL and (own or label == "negatives")}
        robust = phase.get(label, {})
        if expected != robust.keys():
            return None
        if expected:
            period = phase.get("period_ms")
            if type(period) is not int or period <= 0 or period % STEP_MS:
                return None
            for device, row in robust.items():
                base = normal[device]
                if row["clips"] != base["clips"]:
                    return None
                if label == "positives" and row["triggered"] > base["triggered"]:
                    return None
                if label == "negatives" and row["triggered"] < base["triggered"]:
                    return None
            groups["phase_" + label] = robust
    return groups


def compare_devices(
    candidate: list[dict], reference: list[dict], settings: dict, *, selection: bool = False, own: bool = True
) -> tuple[bool | None, str]:
    """True for progress, None for a tie, False for a regression or incomplete data.

    Mining rounds may make incremental progress towards zero false alarms.
    Release always requires a clean primary setting and a primary improvement.
    """
    codes = settings.get("device_cutoffs", [])
    for points in (candidate, reference):
        if not codes or [p.get("code") for p in points] != codes:
            return False, "Missing or stale device measurements"
    improved = False
    for new, old in zip(candidate, reference, strict=True):
        primary = new["code"] == codes[0]
        if new["window"] != old["window"] or new["window"] != settings["sliding_window_size"]:
            return False, "Different device windows"
        hours = new["ambient_hours"]
        if not hours > 0 or hours != old["ambient_hours"]:
            return False, "Different ambient exposure"
        if not selection and primary and new["ambient_events"]:
            return False, "Ambient false activation at primary device cutoff"
        if new["ambient_events"] > old["ambient_events"] or (
            not selection and new["ambient_events"] > hours * float(settings["max_false_accepts_per_hour"])
        ):
            return False, "More ambient false activations or over budget at device cutoff"
        if (primary or selection) and new["ambient_events"] < old["ambient_events"]:
            improved = True
        current, previous = _device_groups(new, own), _device_groups(old, own)
        if (
            current is None
            or previous is None
            or current.keys() != previous.keys()
            or (new.get("phase_test", {}).get("period_ms") != old.get("phase_test", {}).get("period_ms"))
        ):
            return False, "Missing or inconsistent device phase measurements"
        for label, groups in current.items():
            if groups.keys() != previous[label].keys() or (not groups and (not selection or label == "positives")):
                return False, "Missing device recordings"
            for device, group in groups.items():
                before = previous[label][device]
                if group["clips"] != before["clips"] or not all(
                    0 <= row["triggered"] <= row["clips"] for row in (group, before)
                ):
                    return False, "Different or invalid device recordings"
                change = group["triggered"] - before["triggered"]
                if label.endswith("negatives"):
                    if not selection and primary and group["triggered"]:
                        return False, f"False activation on {device} ({label}) at primary device cutoff"
                    change = -change
                if change < 0:
                    return False, f"Regression on {device} ({label}) at device cutoff {new['code']}"
                # The sweep adds a veto. Release still requires improvement
                # at the original primary operating point.
                if (selection or (primary and not label.startswith("phase_"))) and change > 0:
                    improved = True
        if not selection and primary and not sum(group["triggered"] for group in new["positives"].values()):
            return False, "No detections at primary device cutoff"
    if not improved:
        return None, "No measured improvement at primary device cutoff"
    return True, "Improved at primary device cutoff without device regressions"


def device_decision(candidate: dict, reference: dict, settings: dict) -> tuple[bool, str]:
    passed, reason = compare_devices(candidate.get("device_points", []), reference.get("device_points", []), settings)
    return passed is True, reason


def decision(candidate: dict, reference: dict, settings: dict) -> tuple[bool, str]:
    """Require improvement at the actual deployed cutoff within the local budget."""
    if not candidate.get("positives") or candidate.get("positive_source") != "own":
        return False, "No held-out own recordings"
    if candidate.get("positives") != reference.get("positives"):
        return False, "Different evaluation sets"
    recall, old_recall = candidate.get("recall"), reference.get("recall")
    faph = candidate.get("false_accepts_per_hour")
    old_faph = reference.get("false_accepts_per_hour")
    if (
        not all(
            type(value) in (float, int) and math.isfinite(value) and value >= 0
            for value in (recall, old_recall, faph, old_faph)
        )
        or not 0 < recall <= 1
        or old_recall > 1
    ):
        return False, "Incomplete evaluation"
    if faph > float(settings["max_false_accepts_per_hour"]):
        return False, "False activation budget exceeded"
    if faph > old_faph:
        return False, "More ambient false activations than the deployed model"
    negatives = candidate.get("own_negatives", 0)
    triggered = candidate.get("own_negatives_triggered", 0)
    old_triggered = reference.get("own_negatives_triggered", 0)
    if negatives != reference.get("own_negatives", 0):
        return False, "Different own negative evaluation sets"
    if negatives and triggered / negatives > float(settings["max_own_negative_share"]):
        return False, "Own negative budget exceeded"
    if recall < old_recall or triggered > old_triggered:
        return False, "Regression against the deployed model"
    satellite = candidate.get("satellite_negatives_triggered")
    old_satellite = reference.get("satellite_negatives_triggered")
    if satellite is not None and old_satellite is not None and satellite > old_satellite:
        return False, "More satellite false activations than the deployed model"
    if settings.get("device_cutoffs"):
        return device_decision(candidate, reference, settings)
    if recall <= old_recall and triggered >= old_triggered:
        return False, "No measured improvement"
    return True, "Improved against the deployed model within the false activation budget"


def assess(project: Project, downloads: Path) -> dict:
    from .evaluate import compare

    config = project.config["deployment"]
    candidate = project.export_dir / f"{project.slug}.tflite"
    reference = project.resolve(config["reference_model"])
    if not reference.is_file() or not reference.with_suffix(".json").is_file():
        raise ProjectError("deployment.reference_model needs the deployed model and its manifest")
    candidate_hash, reference_hash = digest(candidate), digest(reference)
    if candidate_hash == reference_hash:
        result = {"passed": False, "reason": "This model is already deployed"}
    else:
        rows = compare(project, [candidate, reference], downloads)
        new = rows[0].get("own_cutoff", rows[0]["budget"])
        old = rows[1].get("own_cutoff", rows[1]["budget"])
        if project.config["evaluation"].get("device_cutoffs") and any("own_cutoff" not in row for row in rows):
            passed, reason = False, "Missing manifest cutoff or window"
        else:
            passed, reason = decision(new, old, project.config["evaluation"])
        result = {"passed": passed, "reason": reason, "candidate": new, "reference": old}
    result.update(
        compare_only=config.get("compare_only", False),
        candidate_sha256=candidate_hash,
        reference_sha256=reference_hash,
        candidate_manifest_sha256=digest(candidate.with_suffix(".json")),
        reference_manifest_sha256=digest(reference.with_suffix(".json")),
        checked_at=now(),
    )
    report_path = project.path("report.json")
    report = json.loads(report_path.read_text())
    report["parity"] = result
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    project.path("parity.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def record(project: Project, state: str, **values) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=project.root, delete=False, encoding="utf-8") as stream:
        stream.write(json.dumps({"state": state, "updated_at": now(), **values}, indent=2) + "\n")
        temporary = stream.name
    os.replace(temporary, project.path("deployment.json"))


def deploy(project: Project) -> bool:
    try:
        return _deploy(project)
    except Exception as err:
        record(project, "failed", reason=f"Deployment failed ({type(err).__name__}); see deployment.log")
        return False


def _deploy(project: Project) -> bool:
    config = project.config["deployment"]
    if config.get("compare_only"):
        record(project, "blocked", reason="Comparison only, rollout disabled")
        return False
    parity = json.loads(project.path("parity.json").read_text())
    candidate = project.export_dir / f"{project.slug}.tflite"
    reference = project.resolve(config["reference_model"])
    if (
        not parity.get("passed")
        or parity.get("compare_only")
        or parity.get("candidate_sha256") != digest(candidate)
        or parity.get("candidate_manifest_sha256") != digest(candidate.with_suffix(".json"))
    ):
        record(project, "blocked", reason="No passed comparison for the exported model")
        return False
    settings = project.config["evaluation"]
    if settings.get("device_cutoffs") or parity.get("candidate", {}).get("device_points"):
        if not decision(parity.get("candidate", {}), parity.get("reference", {}), settings)[0] or not settings.get(
            "device_cutoffs"
        ):
            record(project, "blocked", reason="Device comparison missing, failed or settings changed")
            return False
    if parity.get("reference_sha256") != digest(reference) or parity.get("reference_manifest_sha256") != digest(
        reference.with_suffix(".json")
    ):
        record(project, "blocked", reason="The deployed reference has changed; compare again")
        return False
    command = [
        part.replace("{sha256}", digest(candidate))
        .replace("{export}", str(project.export_dir))
        .replace("{parity}", str(project.path("parity.json")))
        for part in config["command"]
    ]
    record(project, "running", model_sha256=digest(candidate), started_at=now(), pid=os.getpid())
    # Do not capture commands or credentials in HTTP output. Detailed output is local only.
    with project.path("deployment.log").open("a") as log:
        result = subprocess.run(command, cwd=project.root, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        record(
            project,
            "failed",
            model_sha256=digest(candidate),
            exit_code=result.returncode,
            reason="Firmware rollout failed; see deployment.log and retry deployment",
        )
        return False
    reference.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(candidate, reference)
    shutil.copyfile(candidate.with_suffix(".json"), reference.with_suffix(".json"))
    record(project, "completed", model_sha256=digest(candidate), ended_at=now())
    return True


def main() -> int:
    project = Project.load(sys.argv[1])
    try:
        return 0 if deploy(project) else 1
    except Exception as err:
        record(project, "failed", reason=f"Deployment failed ({type(err).__name__}); see deployment.log")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
