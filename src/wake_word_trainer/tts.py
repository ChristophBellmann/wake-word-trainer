"""Synthetic speech with Piper ONNX voices (package piper-tts).

Synthetic samples add many voices and speaking speeds that your own
recordings cannot cover. They are only used for training, never for the
evaluation: a model that is good on synthetic speech is not necessarily good
on yours.
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

from . import audio
from .datasets import digest, validate_wav
from .project import Project, ProjectError


def voices(project: Project) -> list[Path]:
    paths = [project.resolve(voice) for voice in project.config["tts"]["voices"]]
    if not paths:
        raise ProjectError(
            "tts.voices is empty: add Piper voices, e.g. wake-word-trainer download --voice en_US-lessac-medium"
        )
    for path in paths:
        if not path.is_file():
            raise ProjectError(f"Voice missing: {path}")
        if path.suffix != ".onnx":
            raise ProjectError(f"tts.voices requires Piper .onnx files: {path}")
        if not Path(f"{path}.json").is_file():
            raise ProjectError(f"Voice config missing: {path}.json")
    return paths


def _per_phrase(total: int, phrases: list[str]) -> list[int]:
    base, extra = divmod(total, len(phrases))
    return [base + (1 if index < extra else 0) for index in range(len(phrases))]


def _publish(staged: Path, target: Path) -> None:
    """Keep the previous tree outside the training inputs, including untracked files."""
    if not target.exists():
        staged.rename(target)
        return
    # Linux RENAME_EXCHANGE switches both classes together, without a gap for readers.
    exchange = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if exchange is None:
        raise ProjectError("Atomic Piper cache replacement requires renameat2")
    at_fdcwd, rename_exchange = -100, 2
    if exchange(at_fdcwd, os.fsencode(staged), at_fdcwd, os.fsencode(target), rename_exchange):
        raise ProjectError(f"Cannot atomically exchange the Piper cache at {target}: {os.strerror(ctypes.get_errno())}")


def _manifest(root: Path, inputs: dict, folders: Iterable[Path]) -> bytes:
    files = {str(wav.relative_to(root)): digest(wav) for wav in audio.wavs(*folders)}
    return json.dumps({"inputs": inputs, "files": files}, sort_keys=True).encode()


def _synthesize(folders: dict[Path, tuple[str, int]], model_args: list[str], scales: list[str], runner) -> None:
    for folder, (phrase, count) in folders.items():
        command = [
            sys.executable,
            "-m",
            "wake_word_trainer.piper_generate",
            phrase,
            *model_args,
            "--max-samples",
            str(count),
            "--output-dir",
            str(folder),
        ]
        if scales:
            command += ["--length-scales", *scales]
        result = runner(command, check=False)
        if result.returncode != 0:
            raise ProjectError(f"Piper failed for {phrase!r} (exit {result.returncode}); is the tts extra installed?")
        clips = audio.wavs(folder)
        if len(clips) != count:
            raise ProjectError(f"Piper produced {len(clips)} of {count} expected WAVs in {folder}")
        for clip in clips:
            validate_wav(clip)


def _generate(project: Project, root: Path, sets: dict[str, tuple[list[str], int]], runner, force: bool) -> None:
    # Piper owns the numbered phrase directories. Dataset imports are stored
    # directly alongside them and must survive even a forced regeneration.
    plan = {
        Path(role) / f"{index:02d}": (phrase, count)
        for role, (phrases, total) in sets.items()
        if phrases and total > 0
        for index, (phrase, count) in enumerate(zip(phrases, _per_phrase(total, phrases), strict=True))
        if count
    }
    models = voices(project) if plan else []
    scales = [str(scale) for scale in project.config["tts"]["length_scales"]]
    inputs = {
        "version": 1,
        "sets": sets,
        "scales": scales,
        "models": [(str(path), digest(path), digest(Path(f"{path}.json"))) for path in models],
    }
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / f".{root.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        targets = {root / role for role in sets}
        if any(path.is_symlink() or (path.exists() and not path.is_dir()) for path in (root, *targets)):
            raise ProjectError("Piper cache must use regular directories")
        existing = {p for target in targets for p in target.glob("*") if p.name.isdecimal() and p.is_dir()}
        marker = root / ".piper.json"
        if marker.is_symlink() or any(path.is_symlink() for path in existing):
            raise ProjectError("Refusing to replace a symlinked Piper cache")
        if not force and marker.is_file() and existing == {root / path for path in plan}:
            if marker.read_bytes() == _manifest(root, inputs, existing):
                return

        staged = Path(tempfile.mkdtemp(prefix=f".{root.name}-previous-", dir=root.parent))
        try:
            if root.exists():
                skip = existing | {marker}
                shutil.copytree(
                    root,
                    staged,
                    dirs_exist_ok=True,
                    symlinks=True,
                    copy_function=os.link,
                    ignore=lambda parent, names: [n for n in names if Path(parent) / n in skip],
                )
            folders = {staged / path: entry for path, entry in plan.items()}
            args = [arg for path in models for arg in ("--model", str(path))]
            _synthesize(folders, args, scales, runner)
            (staged / marker.name).write_bytes(_manifest(staged, inputs, folders))
        except BaseException:
            shutil.rmtree(staged)
            raise
        # A successful exchange puts the previous (possibly untracked) files
        # at staged. Never run the staging cleanup after that point.
        _publish(staged, root)


def generate_set(
    project: Project, phrases: list[str], total: int, target: Path, runner=subprocess.run, force: bool = False
) -> int:
    """Refresh a single synthetic set and return the number of generated WAVs."""
    _generate(project, target, {".": (phrases, total)}, runner, force)
    return max(0, total) if phrases else 0


def generate(project: Project, force: bool = False, runner=subprocess.run) -> tuple[int, int]:
    settings = project.config["tts"]
    sets = {
        "positive": (list(settings["phrases"]), int(settings["samples"])),
        "negative": (list(settings["negative_phrases"]), int(settings["negative_samples"])),
    }
    _generate(project, project.path("tts"), sets, runner, force)
    positive, negative = (max(0, count) if phrases else 0 for phrases, count in sets.values())
    return positive, negative
