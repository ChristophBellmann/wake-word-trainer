"""Content exclusions hold for the scheduler, synchronization and dataset checks."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from wake_word_trainer import audio, recordings
from wake_word_trainer.datasets import preflight
from wake_word_trainer.project import Project, ProjectError
from wake_word_trainer.scheduler import Scheduler

from .conftest import chirp, write_wav

EXPORT = "/api/wake_word_collector/export/hey_nova"


@pytest.mark.parametrize("invalid", ["a" * 64, ["A" * 64], ["0" * 63], [None]])
def test_invalid_exclusion_configuration_fails_before_download(tmp_path, invalid):
    with pytest.raises(ProjectError, match=r"collector\.excluded_sha256"):
        Project.create(tmp_path, "Hey Nova", collector={"excluded_sha256": invalid})


def clip(name, data):
    return {
        "device": "room",
        "filename": name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "audio_url": f"{EXPORT}/room/{name}",
    }


def test_exclusion_skips_both_downloads_removes_old_mirror_and_ignores_new_samples(tmp_path, server):
    keep = write_wav(tmp_path / "keep.wav", chirp(seed=1))
    omit = write_wav(tmp_path / "omit.wav", chirp(seed=2))
    good, blocked = clip("keep.wav", keep), clip("omit.wav", omit)
    fake = server(
        {
            EXPORT: json.dumps({"candidates": [good, blocked]}).encode(),
            EXPORT + "/negatives": json.dumps({"negatives": [clip("other.wav", omit)]}).encode(),
            good["audio_url"]: keep,
        }
    )
    project = Project.create(
        tmp_path / "project",
        "Hey Nova",
        collector={"url": fake.url, "token_file": "token", "excluded_sha256": [blocked["sha256"]]},
    )
    project.path("token").write_text("test")
    old = project.recordings / "train/room/omit.wav"
    old.parent.mkdir(parents=True)
    old.write_bytes(omit)
    assert recordings.fetch(project).removed == 1
    assert not old.exists()
    assert [path.read_bytes() for path in audio.wavs(project.recordings)] == [keep]
    assert Scheduler(SimpleNamespace(project=project), {}).samples() == {"candidates:" + good["sha256"]}
    assert set(fake.requests) == {EXPORT, EXPORT + "/negatives", good["audio_url"]}
    assert not preflight(project)["issues"]


@pytest.mark.parametrize("digest", [None, "invalid", "a" * 64])
def test_filter_requires_reliable_export_hash_before_mutating_mirror(tmp_path, server, digest):
    data = write_wav(tmp_path / "sample.wav", chirp())
    item = clip("sample.wav", data)
    excluded = item["sha256"]
    item["sha256"] = digest
    fake = server({EXPORT: json.dumps({"candidates": [item]}).encode(), item["audio_url"]: data})
    project = Project.create(
        tmp_path / "project",
        "Hey Nova",
        collector={"url": fake.url, "token_file": "token", "excluded_sha256": [excluded]},
    )
    project.path("token").write_text("test")
    old = project.recordings / "train/room/previous.wav"
    write_wav(old, chirp(seed=2))
    with pytest.raises(ProjectError, match=r"SHA-256|changed"):
        recordings.fetch(project)
    assert audio.wavs(project.recordings) == [old]
    if digest != "a" * 64:
        with pytest.raises(ProjectError, match="SHA-256"):
            Scheduler(SimpleNamespace(project=project), {}).samples()
        assert item["audio_url"] not in fake.requests


@pytest.mark.parametrize("relative", ["train/local/sub/mine.wav", "hard/speaker/mine.wav", "eval/local/import.wav"])
def test_local_alias_survives_sync_and_blocks_training_even_with_cached_hash(tmp_path, relative):
    project = Project.create(tmp_path, "Hey Nova", recordings={"folders": ["source"]})
    write_wav(project.path("source/keep.wav"), chirp(seed=2))
    alias = project.recordings / relative
    data = write_wav(alias, chirp(seed=3))
    digest = hashlib.sha256(data).hexdigest()
    if alias.name == "import.wav":
        project.path("dataset-import.jsonl").write_text(json.dumps({"target": str(alias), "sha256": digest}) + "\n")
    preflight(project)
    project.config["collector"]["excluded_sha256"] = [digest]
    recordings.fetch(project)
    assert alias.read_bytes() == data
    with pytest.raises(ProjectError, match=r"collector\.excluded_sha256"):
        preflight(project)
