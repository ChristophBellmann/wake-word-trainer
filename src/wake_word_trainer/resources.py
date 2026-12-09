"""Temporarily pause configured systemd user services to free training VRAM."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .project import ProjectError


class Resources:
    def __init__(self, project: Path, units: list[str]):
        if not isinstance(units, list) or any(
            not isinstance(unit, str) or not re.fullmatch(r"[\w.@:-]+\.service", unit) for unit in units
        ):
            raise ProjectError("pause_services must be a list of systemd user .service names")
        self.units = list(dict.fromkeys(units))
        self.path = project / "paused_services.json"
        self.paused = json.loads(self.path.read_text()) if self.path.exists() else []

    def _save(self) -> None:
        part = self.path.with_suffix(".tmp")
        part.write_text(json.dumps(self.paused))
        part.replace(self.path)

    def acquire(self) -> None:
        try:
            for unit in self.units:
                status = subprocess.run(
                    ["systemctl", "--user", "is-active", unit], capture_output=True, text=True, timeout=10
                )
                if status.stdout.strip() not in {"active", "inactive", "failed"}:
                    raise ProjectError(f"Cannot inspect training resource service: {unit}")
                if status.stdout.strip() != "active":
                    continue
                # Save before stopping, so a service restart can recover interrupted runs.
                self.paused.append(unit)
                self._save()
                subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=30, check=True)
        except Exception:
            self.release()
            raise

    def release(self) -> None:
        # Another process (a local executor) may have paused services meanwhile.
        if self.path.exists():
            self.paused = list(dict.fromkeys([*self.paused, *json.loads(self.path.read_text())]))
        for unit in reversed(self.paused.copy()):
            subprocess.run(["systemctl", "--user", "start", unit], capture_output=True, timeout=60, check=True)
            self.paused.remove(unit)
            self._save()
        self.path.unlink(missing_ok=True)


# With training.executor the service does not pause anything up front: only a run
# that really trains on this host needs the GPU free. The service hands the pause
# settings to the run in this variable; a local executor calls `pause` before and
# `resume` after the training step. The service restores anything left at the end.
PAUSE_ENV = "WAKE_WORD_TRAINER_PAUSE"


def main(argv: list[str] | None = None) -> int:
    from .system_check import SystemCheck

    action = (argv if argv is not None else sys.argv[1:])[:1]
    if action not in (["pause"], ["resume"]):
        print("usage: python -m wake_word_trainer.resources pause|resume", file=sys.stderr)
        return 2
    settings = json.loads(os.environ.get(PAUSE_ENV) or "null")
    if not isinstance(settings, dict):
        return 0  # nothing configured to pause
    resources = Resources(Path(settings["project"]), settings["units"])
    if action == ["resume"]:
        resources.release()
        return 0
    resources.acquire()
    problems = SystemCheck(settings.get("resource_check")).after_pause()
    if problems:
        resources.release()
        print("Not enough free VRAM after pausing services: " + "; ".join(problems), file=sys.stderr)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
