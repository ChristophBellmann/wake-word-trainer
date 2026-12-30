"""HTTP service on the training computer, for Home Assistant (Wake Word Collector).

    GET  /health                        no token
    GET  /v1/status                     progress, best result, GPU, profiles
    POST /v1/start   {"profile": id}    start a run with a profile
    POST /v1/stop                       stop the run (keeps finished rounds)
    GET  /v1/report                     evaluation of the exported model
    GET  /v1/model/<slug>.json|.tflite  the exported model for ESPHome
    POST /v1/speaker_test {"route": r}  play one held-out recording through a
                                        loudspeaker, to test a satellite live

Every /v1 request needs `Authorization: Bearer <token>`. Network callers can
only choose among configured profiles and routes: no commands, paths or
settings reach the service.

Configuration (YAML):

    project: ~/wakeword/hey_jarvis          # project folder with wakeword.yaml
    downloads: ~/wakeword/downloads         # optional, shared downloads
    token_file: ~/.config/wake-word-trainer/service.token
    bind: 0.0.0.0
    port: 10701
    profiles:                               # optional; these are the defaults
      quick: {label: Quick, rounds: 0, steps: 10000}
      recommended: {label: Recommended, rounds: 2}
      thorough: {label: Thorough, rounds: 4, steps: 40000}
      validate: {label: Check data only, prepare_only: true}
    speaker_test:                           # optional
      routes:
        speakers: [paplay, "{file}"]
        usb: [aplay, -D, "plughw:2,0", "{file}"]
    resource_check:                         # optional, see system_check.py
      min_available_memory_gb: 6
      min_free_vram_gb: 8
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from . import audio
from .extraction import MAX_BYTES, Extractor
from .project import Project
from .resources import Resources
from .state import State, now, read
from .system_check import SystemCheck

DEFAULT_PROFILES = {
    "quick": {"label": "Quick", "rounds": 0, "steps": 10000},
    "recommended": {"label": "Recommended", "rounds": 2},
    "thorough": {"label": "Thorough", "rounds": 4, "steps": 40000},
    "validate": {"label": "Check data only", "prepare_only": True},
    "review": {"label": "Fehldetektionen prüfen", "kind": "review", "days": 7, "stt_model": "medium"},
}
MODEL_FILE = re.compile(r"^[a-z0-9_]{1,64}\.(json|tflite)$")


def _source_manifest(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }


# Runs under -I -S: bind source before site hooks, trainer or frameworks load.
# The loader compiles verified bytes, never an old timestamp-valid .pyc file.
_WORKER_BOOTSTRAP = r"""
import faulthandler
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import runpy
import sys

# Isolated Python ignores PYTHONFAULTHANDLER. Preserve the active Python
# stack in the private worker log on native failures during preparation.
faulthandler.enable()

def fail():
    raise SystemExit("Worker source binding missing or changed")

try:
    root = Path(sys.argv[1])
    expected = json.loads(sys.argv[2])
    if not root.is_absolute() or root.resolve() != root:
        fail()
    actual = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }
    if not expected or actual != expected or "__init__.py" not in expected or "__main__.py" not in expected:
        fail()
except (IndexError, OSError, ValueError, TypeError):
    fail()

class BoundSource(importlib.abc.SourceLoader):
    def __init__(self, path):
        self.path = path

    def get_filename(self, fullname):
        return str(self.path)

    def get_data(self, path):
        return Path(path).read_bytes()

    def get_code(self, fullname):
        data = self.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected.get(self.path.relative_to(root).as_posix()):
            fail()
        return compile(data, str(self.path), "exec", dont_inherit=True)

class BoundPackage(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        parts = fullname.split(".")
        if parts[0] != "wake_word_trainer":
            return None
        relative = Path(*parts[1:]) if len(parts) > 1 else Path()
        package = root / relative / "__init__.py"
        source = package if package.is_file() else root / relative.with_suffix(".py")
        if source.relative_to(root).as_posix() not in expected:
            fail()
        return importlib.util.spec_from_file_location(
            fullname, source, loader=BoundSource(source),
            submodule_search_locations=[str(source.parent)] if source == package else None,
        )

if any(name == "wake_word_trainer" or name.startswith("wake_word_trainer.") for name in sys.modules):
    fail()
finder = BoundPackage()
sys.meta_path.insert(0, finder)
import site
site.main()  # Keep this interpreter's dependencies/venv; ignore PYTHON* and user site (-I).
sys.meta_path.remove(finder)
sys.meta_path.insert(0, finder)
for name, module in tuple(sys.modules.items()):
    if name == "wake_word_trainer" or name.startswith("wake_word_trainer."):
        if not isinstance(getattr(module, "__loader__", None), BoundSource):
            fail()
sys.argv = ["wake_word_trainer", *sys.argv[3:]]
runpy.run_module("wake_word_trainer", run_name="__main__", alter_sys=True)
"""


def _worker_command(python: Path, source: Path, manifest: dict[str, str]) -> list[str]:
    return [str(python), "-I", "-S", "-B", "-u", "-c", _WORKER_BOOTSTRAP, str(source), json.dumps(manifest)]


class Service:
    def __init__(self, config: dict[str, Any]):
        self.worker_source = Path(__file__).resolve().parent
        self.worker_manifest = _source_manifest(self.worker_source)
        self.project = Project.load(config["project"])
        self.downloads = Path(config["downloads"]).expanduser() if config.get("downloads") else None
        token_file = Path(config["token_file"]).expanduser()
        self.token = token_file.read_text(encoding="utf-8").strip()
        if len(self.token) < 16:
            raise SystemExit(f"Token in {token_file} is too short (at least 16 characters)")
        self.profiles: dict[str, dict] = config.get("profiles") or DEFAULT_PROFILES
        self.routes: dict[str, list[str]] = (config.get("speaker_test") or {}).get("routes") or {}
        self.process: subprocess.Popen | None = None
        self.deployment_process: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.speaker_lock = threading.Lock()
        self.extraction_config = config.get("extraction") or {}
        self.extractor = Extractor(self.extraction_config, self.project.config["language"])
        self.extraction_lock = threading.Lock()
        self.resources = Resources(self.project.root, config.get("pause_services") or [])
        self.resources.release()
        self.system = SystemCheck(config.get("resource_check"))
        self.resource_check = config.get("resource_check")
        self.resource_warning = ""
        self.watcher: threading.Thread | None = None
        deployment_path = self.project.path("deployment.json")
        if deployment_path.is_file():
            deployment = json.loads(deployment_path.read_text())
            pid = deployment.get("pid")
            if deployment.get("state") == "running" and type(pid) is int:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    from .deployment import record

                    record(self.project, "failed", reason="Interrupted rollout; retry deployment")
        state = read(self.project)
        if state.get("state") in ("running", "starting"):
            State(self.project).update(state="failed", ended_at=now(), last_error="Interrupted: the service restarted")

        from .scheduler import Scheduler

        self.automatic = Scheduler(self, config.get("automatic_training") or {})

    # -- Runs -------------------------------------------------------------------

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, profile_id: str) -> tuple[int, dict]:
        profile = self.profiles.get(profile_id)
        if profile is None:
            return 400, {"error": "unknown profile", "profiles": sorted(self.profiles)}
        with self.lock:
            deployment_path = self.project.path("deployment.json")
            deploying = deployment_path.is_file() and json.loads(deployment_path.read_text()).get("state") == "running"
            if (
                deploying
                or self.running()
                or (self.deployment_process is not None and self.deployment_process.poll() is None)
            ):
                return 409, {"error": "a run or firmware rollout is active"}
            self.project = Project.load(self.project.root)
            from .gpu import busy, environment

            reviewing = profile.get("kind") == "review"
            cpu_review = reviewing and profile.get("stt_device", "cpu") == "cpu"
            # With an executor the GPU step may run on another host: pause local GPU
            # services only when the run is granted this host (resources.PAUSE_ENV).
            elsewhere = (
                not reviewing
                and profile.get("kind") != "benchmark"
                and not profile.get("prepare_only")
                and bool(self.project.config["training"]["executor"])
            )
            if reviewing and not cpu_review and profile.get("stt_backend") != "torch_whisper":
                return 400, {"error": "GPU-Prüfung benötigt torch_whisper"}
            if not cpu_review and not profile.get("prepare_only") and busy():
                return 409, {"error": "GPU wird bereits von einem Trainer-, Teacher- oder Benchmark-Lauf belegt"}
            benchmarking = profile.get("kind") == "benchmark"
            python = (
                Path(profile.get("worker_python", sys.executable)).expanduser() if reviewing else Path(sys.executable)
            )
            if not python.is_absolute() or not python.is_file():
                return 400, {"error": "Konfigurierter Workerinterpreter muss eine vorhandene absolute Datei sein"}
            if reviewing and profile.get("skip_student") and profile.get("models"):
                return 400, {"error": "skip_student und models sind nicht gemeinsam erlaubt"}
            try:
                source_matches = _source_manifest(self.worker_source) == self.worker_manifest
            except OSError:
                source_matches = False
            if not source_matches:
                return 503, {"error": "Trainerquelle seit Controllerstart geändert; Controller neu starten"}
            command = _worker_command(python, self.worker_source, self.worker_manifest)
            command += ["-p", str(self.project.root)]
            if self.downloads:
                command += ["--downloads", str(self.downloads)]
            if reviewing:
                from datetime import datetime, timedelta, timezone

                days = int(profile.get("days", 7))
                if not 1 <= days <= 365:
                    return 400, {"error": "review days must be between 1 and 365"}
                command += [
                    "review",
                    "--profile",
                    profile_id,
                    "--since",
                    (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(),
                    "--stt-model",
                    str(profile.get("stt_model", "medium")),
                    "--limit",
                    str(int(profile.get("limit", 500))),
                    "--threads",
                    str(int(profile.get("threads", 4))),
                ]
                for key, flag in [
                    ("stt_backend", "--stt-backend"),
                    ("stt_device", "--stt-device"),
                    ("stt_language", "--stt-language"),
                    ("stt_cache", "--stt-cache"),
                    ("verification_model", "--verification-model"),
                    ("negative_policy", "--negative-policy"),
                ]:
                    if profile.get(key):
                        command += [flag, str(profile[key])]
                if profile.get("skip_student"):
                    command += ["--skip-student"]
                if profile.get("device"):
                    command += ["--device", str(profile["device"])]
                for value in profile.get("teachers", []):
                    command += ["--teacher", str(value)]
                for value in profile.get("models", []):
                    command += ["--model", str(value)]
            elif benchmarking:
                folder = f"benchmarks/run_{int(time.time())}"
                command += ["benchmark", "--output", folder, "--device", "gpu"]
                for key, flag in [("steps", "--steps"), ("warmup", "--warmup"), ("repeats", "--repeats")]:
                    if key in profile:
                        command += [flag, str(int(profile[key]))]
                for key, flag in [
                    ("batch_sizes", "--batch-size"),
                    ("engines", "--engine"),
                    ("pipelines", "--pipeline"),
                ]:
                    for value in profile.get(key, []):
                        command += [flag, str(value)]
            else:
                command += ["run", "--profile", profile_id]
                if profile.get("prepare_only"):
                    command.append("--prepare-only")
                if "rounds" in profile:
                    command += ["--rounds", str(int(profile["rounds"]))]
                if "steps" in profile:
                    command += ["--steps", str(int(profile["steps"]))]
            problems = self.system.before_start()
            if problems:
                # Nothing started: the last run's state stays as it was.
                return 503, self._not_enough(problems, record=False)
            State(self.project).update(
                state="starting",
                profile=profile_id,
                started_at=now(),
                message="",
                **({"best_model_available": False} if reviewing else {}),
            )
            log = self.project.path("service.log").open("a", encoding="utf-8")
            try:
                self.resources.release()
                if not cpu_review and not elsewhere:
                    self.resources.acquire()
                problems = [] if cpu_review or elsewhere else self.system.after_pause()
                if problems:
                    self.resources.release()
                    return 503, self._not_enough(problems)
                worker_environment = environment()
                if reviewing and profile.get("isolated_runtime"):
                    worker_environment = os.environ.copy()
                    for key in (
                        "ROCM_PATH",
                        "HIP_PATH",
                        "HSA_PATH",
                        "HIP_CLANG_PATH",
                        "LD_LIBRARY_PATH",
                        "LD_PRELOAD",
                        "HSA_OVERRIDE_GFX_VERSION",
                        "WAKE_WORD_TRAINER_RUNTIME_READY",
                    ):
                        worker_environment.pop(key, None)
                if cpu_review:
                    worker_environment.update(
                        CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1"
                    )
                if elsewhere:
                    from .resources import PAUSE_ENV

                    worker_environment[PAUSE_ENV] = json.dumps(
                        {
                            "project": str(self.project.root),
                            "units": self.resources.units,
                            "resource_check": self.resource_check,
                        }
                    )
                # Never inherit Python loader controls, including PYTHONHOME.
                # GPU loader handling above remains governed by isolated_runtime.
                worker_environment = {
                    key: value for key, value in worker_environment.items() if not key.startswith("PYTHON")
                }
                self.process = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    cwd=self.project.root,
                    env=worker_environment,
                )
            except Exception as err:
                self.resources.release()
                State(self.project).update(state="failed", ended_at=now(), last_error=str(err))
                return 503, {"error": "could not prepare training resources"}
            finally:
                log.close()
            self.resource_warning = ""
            self.watcher = threading.Thread(
                target=self._finished, args=(self.process, not benchmarking and not reviewing), daemon=True
            )
            self.watcher.start()
            threading.Thread(target=self._watch_resources, args=(self.process,), daemon=True).start()
        return 202, {"started": profile_id}

    def _not_enough(self, problems: list[str], record: bool = True) -> dict:
        if record:
            message = "Not enough free system resources: " + "; ".join(problems)
            State(self.project).update(state="failed", ended_at=now(), last_error=message)
        return {"error": "not enough free system resources: " + "; ".join(problems), "problems": problems}

    def _watch_resources(self, process: subprocess.Popen, interval: float = 30) -> None:
        """A run that has to swap barely moves: say so in the status instead of looking stuck."""
        while process.poll() is None:
            problems = self.system.while_running()
            warning = "; ".join(problems)
            if warning and warning != self.resource_warning:
                with self.project.path("service.log").open("a", encoding="utf-8") as log:
                    log.write(f"Resource warning: {warning}\n")
            self.resource_warning = warning
            try:
                process.wait(timeout=interval)
            except subprocess.TimeoutExpired:
                pass

    def _finished(self, process: subprocess.Popen, allow_deployment: bool = True) -> None:
        process.wait()
        with self.lock:
            if self.process is not process:
                return
            if process.returncode and read(self.project).get("state") in {"starting", "running"}:
                code = process.returncode
                reason = signal.strsignal(-code) if -code in signal.valid_signals() else f"exit {code}"
                State(self.project).update(
                    state="failed",
                    ended_at=now(),
                    exit_code=code,
                    best_model_available=False,
                    last_error=f"Worker ended unexpectedly ({reason}). See service.log",
                )
            try:
                self.resources.release()
            except Exception as err:
                State(self.project).update(state="failed", ended_at=now(), last_error=f"Resource restore failed: {err}")
                return

            # Restore GPU services before compiling firmware. Reserve the rollout under
            # the same lock as start(), then wait without holding up HTTP requests.
            deployment = self.project.path("deployment.json")
            ready = deployment.is_file() and json.loads(deployment.read_text()).get("state") == "ready"
            trained = read(self.project).get("best_model_available")
            if (
                allow_deployment
                and process.returncode == 0
                and trained
                and ready
                and self.project.config["deployment"]["enabled"]
                and not self.project.config["deployment"].get("compare_only")
            ):
                with self.project.path("deployment.log").open("a") as log:
                    self.deployment_process = subprocess.Popen(
                        [sys.executable, "-m", "wake_word_trainer.deployment", str(self.project.root)],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
        if self.deployment_process is not None:
            self.deployment_process.wait()

    def stop(self) -> tuple[int, dict]:
        with self.lock:
            if not self.running():
                self.resources.release()
                return 200, {"stopped": False}
            assert self.process is not None
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=10)
            self.resources.release()
            # Publish the intentional stop before the completion watcher can
            # interpret the interrupted startup as an unexpected worker exit.
            state = read(self.project)
            if state.get("state") in ("running", "starting"):
                State(self.project).update(state="stopped", ended_at=now(), message="Stopped")
        return 200, {"stopped": True}

    def status(self) -> dict:
        state = read(self.project)
        if state.get("state") in ("running", "starting") and not self.running():
            state["state"] = "failed"
            state["last_error"] = state.get("last_error") or "The run ended unexpectedly; see service.log"
        deployment_path = self.project.path("deployment.json")
        if deployment_path.is_file():
            state["deployment"] = json.loads(deployment_path.read_text())
        state.update(
            automatic_training=dict(self.automatic.status),
            workstation_online=True,
            wake_word=self.project.config["wake_word"],
            slug=self.project.slug,
            gpu=gpu(),
            resources={**self.system.snapshot(), "warning": self.resource_warning if self.running() else ""},
            profiles={key: value.get("label", key) for key, value in self.profiles.items()},
            review_profiles=[key for key, value in self.profiles.items() if value.get("kind") == "review"],
            speaker_routes=sorted(self.routes),
            extraction={
                "enabled": bool(self.extraction_config.get("enabled", False)),
                "available": importlib.util.find_spec("faster_whisper") is not None,
            },
        )
        runtime = self.project.path("training_runtime.json")
        if runtime.is_file():
            state["training_runtime"] = json.loads(runtime.read_text())
        benchmark = self.project.path("benchmark.json")
        if benchmark.is_file():
            state["benchmark"] = json.loads(benchmark.read_text())
        review = self.project.path("review.json")
        if review.is_file():
            data = json.loads(review.read_text())
            state["review"] = {
                key: data.get(key) for key in ("unique_clips", "findings", "labels_changed", "truncated", "created_at")
            }
        return state

    # -- Speaker test -------------------------------------------------------------

    def speaker_test(self, route: str) -> tuple[int, dict]:
        command = self.routes.get(route)
        if command is None:
            return 400, {"error": "unknown route", "routes": sorted(self.routes)}
        clips = audio.wavs(self.project.recordings / "eval") or audio.wavs(self.project.recordings / "train")
        if not clips:
            return 404, {"error": "no recordings; run fetch first"}
        clip = random.choice(clips)
        if not self.speaker_lock.acquire(blocking=False):
            return 409, {"error": "already playing"}
        try:
            result = subprocess.run(
                [part.replace("{file}", str(clip)) for part in command], capture_output=True, timeout=30, check=False
            )
        finally:
            self.speaker_lock.release()
        if result.returncode != 0:
            return 500, {"error": "playback failed", "detail": result.stderr.decode(errors="replace")[-300:]}
        return 200, {"route": route, "clip": str(clip.relative_to(self.project.root))}

    def extract(self, body: bytes, phrases: list[str]) -> tuple[int, dict]:
        if not self.extraction_config.get("enabled", False):
            return 503, {"error": "extraction disabled; enable extraction in service.yaml"}
        if (
            not isinstance(phrases, list)
            or not 1 <= len(phrases) <= 32
            or any(not isinstance(p, str) or not 1 <= len(p) <= 120 for p in phrases)
        ):
            return 400, {"error": "invalid phrases"}
        if not self.extraction_lock.acquire(blocking=False):
            return 409, {"error": "extraction busy; retry later"}
        try:
            return 200, self.extractor.extract(body, phrases)
        except ValueError:
            return 400, {"error": "invalid mono PCM16 WAV (0.5-120 seconds, 16/48 kHz)"}
        except ImportError:
            return 503, {"error": "install wake-word-trainer[segment]"}
        except Exception:
            return 503, {"error": "local speech recognition failed; check extraction model configuration"}
        finally:
            self.extraction_lock.release()

    # -- Files ----------------------------------------------------------------------

    def model_file(self, name: str) -> Path | None:
        if not MODEL_FILE.match(name) or not name.startswith(self.project.slug + "."):
            return None
        path = self.project.export_dir / name
        return path if path.is_file() else None


def gpu() -> dict:
    """GPU load, best effort: AMD (rocm-smi) or NVIDIA (nvidia-smi)."""
    from .gpu import snapshot

    measured = snapshot()
    if measured:
        return measured
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        try:
            use, used, total = (float(value) for value in result.stdout.splitlines()[0].split(","))
            return {"use_percent": use, "memory_percent": round(100 * used / total, 1)}
        except (ValueError, IndexError, ZeroDivisionError):
            return {}
    if shutil.which("rocm-smi"):
        result = subprocess.run(
            ["rocm-smi", "--showuse", "--showmemuse", "--json"], capture_output=True, text=True, timeout=5, check=False
        )
        try:
            card = next(iter(json.loads(result.stdout).values()))
            use = float(str(card.get("GPU use (%)", 0)).strip("%"))
            memory = float(str(card.get("GPU Memory Allocated (VRAM%)", card.get("GPU memory use (%)", 0))).strip("%"))
            return {"use_percent": use, "memory_percent": memory}
        except (ValueError, StopIteration, AttributeError, json.JSONDecodeError):
            return {}
    return {}


def handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        server_version = "wake-word-trainer"

        def log_message(self, *args):
            pass

        def _send(self, status: int, payload: Any, content_type: str = "application/json") -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            header = self.headers.get("Authorization", "")
            given = header[7:] if header.startswith("Bearer ") else header
            return hmac.compare_digest(given.encode(), service.token.encode())

        def _body(self) -> dict:
            length = min(int(self.headers.get("Content-Length") or 0), 4096)
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return {}
            return data if isinstance(data, dict) else {}

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/health":
                return self._send(200, {"ok": True})
            if not self._authorized():
                return self._send(401, {"error": "unauthorized"})
            if path == "/v1/status":
                return self._send(200, service.status())
            if path == "/v1/report":
                report = service.project.path("report.json")
                return self._send(200, report.read_bytes()) if report.is_file() else self._send(404, {})
            if path == "/v1/review":
                report = service.project.path("review.json")
                return self._send(200, report.read_bytes()) if report.is_file() else self._send(404, {})
            if path.startswith("/v1/model/"):
                model = service.model_file(path.rsplit("/", 1)[-1])
                if model is None:
                    return self._send(404, {"error": "no exported model"})
                kind = "application/json" if model.suffix == ".json" else "application/octet-stream"
                return self._send(200, model.read_bytes(), kind)
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorized():
                return self._send(401, {"error": "unauthorized"})
            if self.path == "/v1/extract":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.headers.get("X-Wakeword-Phrases", "[]")
                    if len(raw) > 4096 or not 44 <= length <= MAX_BYTES:
                        return self._send(413, {"error": "invalid request size"})
                    phrases = json.loads(raw)
                    self.connection.settimeout(30)
                    audio_body = self.rfile.read(length)
                    if len(audio_body) != length:
                        return self._send(400, {"error": "incomplete WAV"})
                except (ValueError, TimeoutError):
                    return self._send(400, {"error": "invalid extraction request"})
                return self._send(*service.extract(audio_body, phrases))
            body = self._body()
            if self.path == "/v1/start":
                return self._send(*service.start(str(body.get("profile", "recommended"))))
            if self.path == "/v1/stop":
                return self._send(*service.stop())
            if self.path == "/v1/speaker_test":
                return self._send(*service.speaker_test(str(body.get("route", ""))))
            return self._send(404, {"error": "not found"})

    return Handler


def make_server(config: dict[str, Any]) -> tuple[ThreadingHTTPServer, Service]:
    service = Service(config)
    server = ThreadingHTTPServer((config.get("bind", "0.0.0.0"), int(config.get("port", 10701))), handler(service))
    return server, service


def serve(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    server, service = make_server(config)
    service.automatic.start()

    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    print(f"Serving on {server.server_address[0]}:{server.server_address[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.automatic.close()
        service.stop()
        server.server_close()
