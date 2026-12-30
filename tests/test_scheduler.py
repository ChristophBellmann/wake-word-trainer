"""Night training respects user activity, changed data and cooldowns."""

import json
import signal
import sys
from datetime import datetime, time, timedelta, timezone
from types import SimpleNamespace

import pytest

from wake_word_trainer.project import Project, ProjectError
from wake_word_trainer.scheduler import IdleProbeError, Scheduler, in_window
from wake_word_trainer.state import State


@pytest.mark.parametrize("clock,expected", [("00:30", False), ("01:00", True), ("05:59", True), ("06:00", False)])
def test_window(clock, expected):
    assert in_window(time.fromisoformat(clock), "01:00", "06:00") is expected
    assert in_window(time.fromisoformat("00:30"), "23:00", "05:00")
    assert not in_window(time.fromisoformat("12:00"), "23:00", "05:00")


def setup_scheduler(tmp_path, monkeypatch, **config):
    p = Project.create(tmp_path, "Hey Nova")
    calls = []
    service = SimpleNamespace(project=p, profiles={"recommended": {}}, process=None, running=lambda: False)

    def start(profile):
        calls.append(("start", profile))
        service.process = SimpleNamespace(poll=lambda: None, returncode=None)
        return 202, {}

    service.start = start
    service.stop = lambda: calls.append(("stop", None))
    scheduler = Scheduler(service, {"enabled": True, "idle_command": ["idle"], "min_new_samples": 2, **config})
    scheduler.saved["baseline"] = ["old"]
    monkeypatch.setattr(scheduler, "idle", lambda: 1800)
    monkeypatch.setattr(scheduler, "samples", lambda: {"old", "new1", "new2"})
    monkeypatch.setattr("wake_word_trainer.service.gpu", lambda: {"use_percent": 0})
    monkeypatch.setattr("wake_word_trainer.scheduler.os.getloadavg", lambda: (0, 0, 0))
    return scheduler, service, calls


def test_auto_training_and_user_return(tmp_path, monkeypatch):
    s, _service, calls = setup_scheduler(tmp_path, monkeypatch)
    at = datetime(2026, 10, 6, 2, tzinfo=timezone.utc)
    s.tick(at)
    assert calls == [("start", "recommended")]
    assert s.status["state"] == "training"
    monkeypatch.setattr(s, "idle", lambda: 3)
    s.tick(at)
    assert calls[-1] == ("stop", None)
    assert s.status["state"] == "interrupted_for_activity"
    monkeypatch.setattr(s, "idle", lambda: 1800)
    s.tick(at)
    assert s.status["state"] == "cooldown"
    assert len(calls) == 2


def test_success_consumes_only_start_snapshot(tmp_path, monkeypatch):
    s, service, _calls = setup_scheduler(tmp_path, monkeypatch)
    at = datetime(2026, 10, 6, 2, tzinfo=timezone.utc)
    s.tick(at)
    State(service.project).update(state="completed")
    service.process.poll = lambda: 0
    service.process.returncode = 0
    monkeypatch.setattr(s, "samples", lambda: {"old", "new1", "new2", "arrived_during_training"})
    s.tick(at)
    assert set(s.saved["baseline"]) == {"old", "new1", "new2"}
    assert "last_completed_at" in json.loads(s.path.read_text())


@pytest.mark.parametrize("delay", [-1, True, 0.5, "one"])
def test_invalid_failure_retry_delay(tmp_path, monkeypatch, delay):
    with pytest.raises(ProjectError, match="failure_retry_seconds"):
        setup_scheduler(tmp_path, monkeypatch, failure_retry_seconds=delay)


def exit_worker(service, code, state):
    service.process.poll = lambda: code
    service.process.returncode = code
    State(service.project).update(state=state)


@pytest.mark.parametrize("code,state", [(-signal.SIGSEGV, "running"), (1, "failed")])
def test_failure_retries_once_after_delay_then_observes_cooldown(tmp_path, monkeypatch, code, state):
    s, service, calls = setup_scheduler(tmp_path, monkeypatch, failure_retry_seconds=120)
    at = datetime(2026, 10, 6, 2, tzinfo=timezone.utc)
    s.tick(at)
    exit_worker(service, code, state)
    detected = at + timedelta(minutes=5)
    s.tick(detected)
    s.tick(detected + timedelta(seconds=119))
    assert s.status["state"] == "retry_wait" and len(calls) == 1
    assert s.saved["baseline"] == ["old"]
    retry = detected + timedelta(seconds=120)
    s.tick(retry)
    assert calls == [("start", "recommended")] * 2
    assert json.loads(s.path.read_text())["last_attempt_at"] == retry.isoformat()
    exit_worker(service, code, state)
    s.tick(retry + timedelta(seconds=30))
    s.tick(retry + timedelta(minutes=10))
    assert s.status["state"] == "cooldown" and len(calls) == 2
    assert s.saved["baseline"] == ["old"]


@pytest.mark.parametrize(
    "config,code,state",
    [
        ({}, -signal.SIGSEGV, "running"),
        ({"failure_retry_seconds": 30}, 1, "stopped"),
        ({"failure_retry_seconds": 30}, -signal.SIGINT, "running"),
        ({"failure_retry_seconds": 30}, 130, "failed"),
        ({"failure_retry_seconds": 30}, -signal.SIGTERM, "starting"),
    ],
)
def test_no_early_retry_by_default_or_after_stop(tmp_path, monkeypatch, config, code, state):
    s, service, calls = setup_scheduler(tmp_path, monkeypatch, **config)
    at = datetime(2026, 10, 6, 2, tzinfo=timezone.utc)
    s.tick(at)
    exit_worker(service, code, state)
    s.tick(at)
    s.tick(at + timedelta(minutes=5))
    assert s.status["state"] == "cooldown" and len(calls) == 1


def test_retry_checks_idle_gpu_and_latest_samples_even_across_midnight(tmp_path, monkeypatch):
    s, service, calls = setup_scheduler(tmp_path, monkeypatch, start="23:00", failure_retry_seconds=60)
    at = datetime(2026, 10, 6, 23, 59, tzinfo=timezone.utc)
    s.tick(at)
    exit_worker(service, -signal.SIGSEGV, "running")
    s.tick(at)
    monkeypatch.setattr(s, "idle", lambda: 5)
    s.tick(at + timedelta(minutes=2))
    assert s.status["state"] == "user_active"
    monkeypatch.setattr(s, "idle", lambda: 1800)
    monkeypatch.setattr("wake_word_trainer.service.gpu", lambda: {"use_percent": 75})
    s.tick(at + timedelta(minutes=30))
    assert s.status["state"] == "gpu_busy_or_unknown"
    monkeypatch.setattr("wake_word_trainer.service.gpu", lambda: {"use_percent": 0})
    monkeypatch.setattr(s, "samples", lambda: {"old"})
    s.tick(at + timedelta(minutes=31))
    assert s.status["state"] == "waiting_for_samples" and len(calls) == 1
    monkeypatch.setattr(s, "samples", lambda: {"old", "new2", "new3"})
    s.tick(at + timedelta(minutes=32))
    assert len(calls) == 2
    exit_worker(service, 0, "completed")
    s.tick(at + timedelta(minutes=35))
    assert set(s.saved["baseline"]) == {"old", "new2", "new3"}


@pytest.mark.parametrize("reason", ["manual", "window", "restart"])
def test_pending_retry_cannot_override_cooldown_after_interruption(tmp_path, monkeypatch, reason):
    s, service, calls = setup_scheduler(tmp_path, monkeypatch, failure_retry_seconds=120, min_interval_hours=30)
    at = datetime(2026, 10, 6, 2, tzinfo=timezone.utc)
    s.tick(at)
    exit_worker(service, -signal.SIGSEGV, "running")
    s.tick(at)
    if reason == "window":
        s.tick(at.replace(hour=6))
        assert s.status["state"] == "outside_window"
        at += timedelta(days=1)
    else:
        at += timedelta(minutes=3)
        if reason == "manual":
            service.process = SimpleNamespace(poll=lambda: 0, returncode=0)
        else:
            s = Scheduler(service, s.config)
            monkeypatch.setattr(s, "idle", lambda: 1800)
    s.tick(at)
    assert s.status["state"] == "cooldown" and len(calls) == 1


@pytest.mark.parametrize("reason", ["day", "active", "gpu", "unknown_gpu", "rollout", "few_samples", "manual"])
def test_conditions_block_training(tmp_path, monkeypatch, reason):
    s, service, calls = setup_scheduler(tmp_path, monkeypatch)
    at = datetime(2026, 10, 6, 2, tzinfo=timezone.utc)
    if reason == "day":
        at = at.replace(hour=12)
    if reason == "active":
        monkeypatch.setattr(s, "idle", lambda: 1)
    if reason == "gpu":
        monkeypatch.setattr("wake_word_trainer.service.gpu", lambda: {"use_percent": 30})
    if reason == "unknown_gpu":
        monkeypatch.setattr("wake_word_trainer.service.gpu", lambda: {})
    if reason == "rollout":
        service.project.path("deployment.json").write_text('{"state":"running"}')
    if reason == "few_samples":
        monkeypatch.setattr(s, "samples", lambda: {"old", "one"})
    if reason == "manual":
        service.running = lambda: True
    s.tick(at)
    assert not calls


def test_failed_idle_probe_reports_its_reason_only(tmp_path):
    p = Project.create(tmp_path, "Hey Nova")
    service = SimpleNamespace(project=p, profiles={"recommended": {}})
    script = (
        "import sys; print('secret', file=sys.stderr); "
        "print('idle probe: no desktop display found', file=sys.stderr); sys.exit(1)"
    )
    s = Scheduler(service, {"enabled": True, "idle_command": [sys.executable, "-c", script]})
    with pytest.raises(IdleProbeError, match=r"^idle probe: no desktop display found$"):
        s.idle()
    s.config["idle_command"] = [sys.executable, "-c", "import sys; print('secret', file=sys.stderr); sys.exit(3)"]
    with pytest.raises(IdleProbeError, match="exited with 3"):
        s.idle()


def test_idle_probe_prefers_gnome_and_finds_session_bus(monkeypatch):
    from wake_word_trainer import idle

    monkeypatch.setattr(idle, "manager_environment", lambda: {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1/bus"})
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    monkeypatch.setattr(idle.shutil, "which", lambda name: "/usr/bin/gdbus" if name == "gdbus" else None)
    seen = {}

    def run(command, env):
        seen["command"], seen["bus"] = command, env["DBUS_SESSION_BUS_ADDRESS"]
        return "(uint64 1234567,)\n"

    monkeypatch.setattr(idle, "_run", run)
    assert idle.seconds() == 1234.567
    assert seen["bus"] == "unix:path=/run/user/1/bus" and "org.gnome.Mutter.IdleMonitor.GetIdletime" in seen["command"]
    assert idle.mutter({"DBUS_SESSION_BUS_ADDRESS": "x"}) == 1234.567


def test_idle_probe_never_uses_xwayland(monkeypatch, capsys):
    from wake_word_trainer import idle

    monkeypatch.setattr(idle, "environment", lambda: {"XDG_SESSION_TYPE": "wayland", "DISPLAY": ":0"})
    monkeypatch.setattr(idle, "mutter", lambda env: None)
    assert idle.main() == 1
    assert capsys.readouterr().err.startswith("idle probe: Wayland session")


def test_error_clears_after_a_good_check(tmp_path, monkeypatch):
    s, _service, _calls = setup_scheduler(tmp_path, monkeypatch)
    s.status["error"] = "idle probe: old"
    checks = iter([False, True])
    monkeypatch.setattr(s.stop_event, "wait", lambda _seconds: next(checks))
    monkeypatch.setattr(s, "tick", lambda: None)
    s._loop()
    assert "error" not in s.status


def test_collector_manifest_hashes_drive_new_sample_detection(tmp_path, server):
    import json

    digest1, digest2 = "a" * 64, "b" * 64
    mock = server(
        {
            "/api/wake_word_collector/export/hey_nova": json.dumps(
                {"candidates": [{"sha256": digest1}, {"sha256": digest1}]}
            ).encode(),
            "/api/wake_word_collector/export/hey_nova/negatives": json.dumps(
                {"negatives": [{"sha256": digest2}]}
            ).encode(),
        }
    )
    p = Project.create(tmp_path, "Hey Nova", collector={"url": mock.url, "token_file": "token"})
    p.path("token").write_text("test-token")
    s = Scheduler(SimpleNamespace(project=p), {})
    assert s.samples() == {f"candidates:{digest1}", f"negatives:{digest2}"}
