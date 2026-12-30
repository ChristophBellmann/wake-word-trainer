from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest

from wake_word_trainer import audio, datasets, features
from wake_word_trainer.features import parallel_spectrograms, spectrograms
from wake_word_trainer.gpu import busy, lease
from wake_word_trainer.project import Project


def test_native_worker_crash_replays_every_pending_clip_in_order(tmp_path, monkeypatch):
    from concurrent.futures.process import BrokenProcessPool

    submitted, generations = [], []

    class Pool:
        def __init__(self, **kwargs):
            generations.append(self)
            self.generation = len(generations)

        def submit(self, function, job):
            submitted.append((self.generation, job))
            future = Future()
            if self.generation == 1:
                future.set_exception(BrokenProcessPool("simulierter nativer Absturz"))
            else:
                future.set_result([np.array([[int(Path(job[0]).stem)]])])
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(features, "ProcessPoolExecutor", Pool)
    project = Project.create(tmp_path / "project", "Test")
    project.config["training"]["feature_workers"] = 2
    clips = [tmp_path / f"{i}.wav" for i in range(8)]
    for i, path in enumerate(clips):
        audio.write(path, np.full(100, i / 10, np.float32))
    result = list(parallel_spectrograms(project, tmp_path, clips, 1, 1, None))
    assert [int(x[0, 0]) for x in result] == list(range(8))
    assert len(generations) == 2
    retried = [job for generation, job in submitted if generation == 2]
    assert [job[0] for job in retried] == [str(path) for path in clips]
    assert [job for generation, job in submitted if generation == 1] == retried[:4]


@pytest.fixture
def worker_seeds(monkeypatch):
    class Pool:
        def __init__(self, **kwargs):
            pass

        def submit(self, function, job):
            future = Future()
            future.set_result([np.array(job[2], dtype=np.uint32)])
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(features, "ProcessPoolExecutor", Pool)

    def collect(project, clips, hashes=None):
        jobs = parallel_spectrograms(project, project.downloads, clips, 3, 1, False, hashes=hashes)
        return np.array(list(jobs)).reshape(3, len(clips))

    return collect


def test_worker_seeds_follow_content_across_copies_reordering_and_repeats(tmp_path, worker_seeds):
    first = Project.create(tmp_path / "run", "Test", training={"seed": 42, "feature_workers": 2})
    second = Project.create(tmp_path / "another/run", "Test", training={"seed": 42, "feature_workers": 3})
    clips = [first.recordings / f"train/{i}/sample.wav" for i in range(2)]
    copies = [second.recordings / "train/renamed.wav", tmp_path / "external.wav"]
    for i, (path, copy) in enumerate(zip(clips, copies, strict=True)):
        audio.write(path, np.random.default_rng(i).uniform(-0.2, 0.2, 512))
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(path.read_bytes())

    expected = worker_seeds(first, clips)
    assert len(np.unique(expected)) == 6
    np.testing.assert_array_equal(worker_seeds(second, copies[::-1]), expected[:, ::-1])
    second.config["training"]["seed"] = 43
    assert np.all(worker_seeds(second, copies) != expected)
    copies[0].write_bytes(clips[1].read_bytes())
    second.config["training"]["seed"] = 42
    np.testing.assert_array_equal(worker_seeds(second, copies)[:, 0], expected[:, 1])


def test_workers_reuse_preflight_and_holdout_hashes_and_hash_other_clips_once(tmp_path, worker_seeds, monkeypatch):
    project = Project.create(tmp_path / "run", "Test", training={"feature_workers": 2})
    clips = [project.root / f"{i}.wav" for i in range(3)]
    for i, path in enumerate(clips):
        audio.write(path, np.full(100, i / 10, np.float32))
    expected = worker_seeds(project, clips)
    digest = datasets.digest
    hashes = {str(clips[0]): digest(clips[0])}
    calls = []

    def counted(path):
        calls.append(path)
        return digest(path)

    monkeypatch.setattr(datasets, "digest", counted)
    features._holdout(clips[:2], hashes=hashes)
    np.testing.assert_array_equal(worker_seeds(project, clips, hashes), expected)
    assert calls == clips[1:]
    calls.clear()
    np.testing.assert_array_equal(worker_seeds(project, clips), expected)
    assert calls == clips


def test_speech_limit_uses_configured_folder_order(tmp_path):
    project = Project.create(tmp_path / "p", "Test", negatives={"speech_folders": ["z", "a"], "speech_clips": 1})
    for folder in ("z", "a"):
        path = project.path(folder, "speech.wav")
        path.parent.mkdir()
        path.touch()
    assert features.speech_clips(project, project.downloads) == [project.path("z", "speech.wav")]


@pytest.mark.slow
def test_fresh_workers_augment_identical_content_like_warm_workers(tmp_path):
    pytest.importorskip("microwakeword")
    project = Project.create(tmp_path / "p", "Test", training={"feature_workers": 2, "seed": 2301})
    values = np.random.default_rng(42).normal(0, 0.03, 24000).astype(np.float32)
    copies = [tmp_path / f"copy-{i}.wav" for i in range(6)]
    for path in copies:
        audio.write(path, values)
    rows = list(parallel_spectrograms(project, tmp_path, copies, 2, 1, False))
    assert len(rows) == 12
    for i, row in enumerate(rows):
        np.testing.assert_array_equal(row, rows[6 if i >= 6 else 0])
    assert not np.array_equal(rows[0], rows[6])


@pytest.mark.slow
def test_spawned_feature_workers_preserve_all_frames_and_order(tmp_path):
    project = Project.create(tmp_path / "project", "Test")
    project.config["training"]["feature_workers"] = 2
    clips = []
    for index in range(3):
        path = tmp_path / f"{index}.wav"
        audio.write(path, np.random.default_rng(index).normal(0, 0.03, 24000).astype(np.float32))
        clips.append(path)
    expected = list(spectrograms(clips, None, 2, 3))
    actual = list(parallel_spectrograms(project, tmp_path, clips, 2, 3, None))
    assert len(actual) == len(expected) == 18
    for first, second in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(first, second)


def test_child_uses_parent_lease_without_releasing_it(tmp_path):
    path = tmp_path / "gpu.lock"
    code = (
        "from pathlib import Path; from wake_word_trainer.gpu import lease; "
        "import sys; "
        "guard=lease('child',Path(sys.argv[1]),int(sys.argv[2])); "
        "guard.__enter__(); guard.__exit__(None,None,None)"
    )
    with lease("parent", path) as handle:
        subprocess.run(
            [sys.executable, "-c", code, str(path), str(handle.fileno())],
            pass_fds=(handle.fileno(),),
            env=dict(os.environ),
            check=True,
        )
        assert busy(path)
    assert not busy(path)


@pytest.mark.slow
def test_partial_mmap_is_rejected_until_rebuild_finishes(tmp_path):
    from wake_word_trainer.datasets import check_features
    from wake_word_trainer.features import write_mmap
    from wake_word_trainer.project import ProjectError

    target = tmp_path / "features" / "own_mmap"

    def interrupted():
        for _ in range(201):
            yield np.ones((5, 40), np.float32)
        raise RuntimeError("unterbrochener Worker")

    with pytest.raises(RuntimeError, match="unterbrochener Worker"):
        write_mmap(target, interrupted())
    with pytest.raises(ProjectError, match="Unvollständiger Feature-Bau"):
        check_features([target.parent])
    write_mmap(target, (np.ones((5, 40), np.float32) for _ in range(201)))
    assert check_features([target.parent]) == 1
