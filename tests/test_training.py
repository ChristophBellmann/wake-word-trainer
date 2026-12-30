"""Native training failures must retain a useful trace and signal name."""

import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from wake_word_trainer import training_worker
from wake_word_trainer.gpu import busy, lease
from wake_word_trainer.project import Project, ProjectError
from wake_word_trainer.training import TFLITE, _stream, train


def test_training_crash_reports_signal_and_enables_trace(tmp_path):
    project = Project.create(tmp_path / "p", "Hey Nova")
    (project.features / "own").mkdir(parents=True)
    (project.features / "own_negative").mkdir()

    def crash(command, check):
        assert command[:4] == [sys.executable, "-X", "faulthandler", "-m"]
        return subprocess.CompletedProcess(command, -signal.SIGSEGV)

    with pytest.raises(ProjectError, match=r"Training crashed \(SIGSEGV\); see training.log"):
        train(project, tmp_path / "downloads", runner=crash)


def test_stream_preserves_native_crash_trace(tmp_path):
    log = tmp_path / "training.log"
    script = (
        "import resource, signal; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); signal.raise_signal(signal.SIGABRT)"
    )
    code = _stream([sys.executable, "-X", "faulthandler", "-c", script], log, None)
    assert code == -signal.SIGABRT
    assert "Fatal Python error: Aborted" in log.read_text()
    assert 'File "<string>", line 1' in log.read_text()


def test_worker_seeds_before_loading_backend_and_preserves_arguments(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "tensorflow",
        SimpleNamespace(keras=SimpleNamespace(utils=SimpleNamespace(set_random_seed=lambda seed: calls.append(seed)))),
    )
    monkeypatch.setattr(sys, "argv", ["worker", "--seed", "42", "--train", "1", "mixednet"])
    monkeypatch.setattr(
        training_worker.runpy, "run_module", lambda name, run_name: calls.append((name, run_name, sys.argv.copy()))
    )
    training_worker.main()
    assert calls == [
        42,
        ("microwakeword.model_train_eval", "__main__", ["microwakeword.model_train_eval", "--train", "1", "mixednet"]),
    ]


@pytest.mark.parametrize("seed", [-1, 2**32, True, "42"])
def test_invalid_seed_is_rejected(tmp_path, seed):
    with pytest.raises(ProjectError, match=r"training.seed"):
        Project.create(tmp_path / "p", "Hey Nova", training={"seed": seed})


def test_satellite_negatives_get_their_own_share(tmp_path):
    from wake_word_trainer.training import feature_sets

    project = Project.create(tmp_path / "p", "Hey Nova")
    for name in ("own", "own_negative", "satellite_negative"):
        (project.features / name).mkdir(parents=True)
    weights = {Path(item["features_dir"]).name: item["sampling_weight"] for item in feature_sets(project, tmp_path)}
    assert weights["satellite_negative"] == 4.0 and weights["own_negative"] == 4.0
    for enabled in (False, True):
        project.config["training"]["satellite_negative_tail"] = enabled
        strategies = {
            Path(item["features_dir"]).name: item["truncation_strategy"] for item in feature_sets(project, tmp_path)
        }
        assert strategies["own_negative"] == "random"
        assert strategies["satellite_negative"] == ("truncate_start" if enabled else "random")


def test_missing_configured_corpus_is_visible_and_eval_stays_out_of_training(tmp_path, caplog):
    from wake_word_trainer.training import feature_sets

    p = Project.create(tmp_path / "p", "Hey Nova", negatives={"feature_sets": ["speech"]})
    (p.features / "own").mkdir(parents=True)
    (p.features / "own_negative").mkdir()
    (tmp_path / "negative_datasets/dinner_party_eval").mkdir(parents=True)
    sets = feature_sets(p, tmp_path)
    assert "speech" in caplog.text and "unavailable and omitted" in caplog.text
    ambient = next(item for item in sets if item["truncation_strategy"] == "split")
    assert ambient["sampling_weight"] == 0 and not ambient["truth"]
    assert not any(Path(item["features_dir"]).name == "speech" for item in sets)


def test_ambient_holdout_cannot_replace_negative_training_data(tmp_path):
    from wake_word_trainer.training import feature_sets

    p = Project.create(tmp_path / "p", "Hey Nova", negatives={"feature_sets": []})
    (p.features / "own").mkdir(parents=True)
    (tmp_path / "negative_datasets/dinner_party_eval").mkdir(parents=True)
    with pytest.raises(ProjectError, match="No negative features"):
        feature_sets(p, tmp_path)


@pytest.mark.parametrize("name", ["speech_background", "dinner_party_background", "no_speech_background"])
def test_legacy_corpus_cadence_is_rejected_before_training(tmp_path, name):
    from wake_word_trainer.training import feature_sets

    p = Project.create(tmp_path / "p", "Hey Nova", negatives={"feature_sets": [name]})
    (p.features / "own").mkdir(parents=True)
    (tmp_path / "negative_datasets" / name).mkdir(parents=True)
    with pytest.raises(ProjectError, match=r"20 ms.*10 ms"):
        feature_sets(p, tmp_path)


def test_report_counts_satellite_false_activations_separately(tmp_path):
    import numpy as np

    from wake_word_trainer.evaluate import Measurement, report

    project = Project.create(tmp_path / "p", "Hey Nova")
    neg = project.recordings / "negative" / "eval"
    paths = [neg / "local" / "a.wav", neg / "local" / "b.wav", neg / "sat2" / "c.wav", neg / "atoms3r" / "d.wav"]
    m = Measurement(
        model=tmp_path / "m.tflite",
        window=5,
        positives=[project.recordings / "eval" / "x.wav"],
        positive_source="own",
        positive_peaks=np.array([0.99]),
        negatives=paths,
        negative_peaks=np.array([0.95, 0.1, 0.95, 0.1]),
        faph=np.zeros(256),
        hours=1.0,
    )
    result = report(project, m, 230, 0.5)
    assert (result.own_negatives, result.own_negatives_triggered) == (4, 2)
    assert (result.satellite_negatives, result.satellite_negatives_triggered) == (2, 1)
    assert result.summary().endswith("2 of 4 own non-wake-word recordings trigger (1 of 2 from the satellites)")


def test_data_summary_traces_recordings_per_device_and_sampling_shares(tmp_path):
    import json

    from wake_word_trainer.training import data_summary

    project = Project.create(tmp_path / "p", "Hey Nova")
    for name in ("own", "tts", "own_negative", "satellite_negative"):
        (project.features / name).mkdir(parents=True)
    downloads = tmp_path / "downloads"
    (downloads / "negative_datasets" / "speech").mkdir(parents=True)
    project.path("dataset-check.json").write_text(
        json.dumps({"training_fingerprint": "f" * 64, "roles": {"train_negative": 3}})
    )
    rows = [
        {"role": "train_negative", "path": str(project.recordings / "negative/train/kitchen/a.wav")},
        {"role": "train_negative", "path": str(project.recordings / "negative/train/kitchen/b.wav")},
        {"role": "train_negative", "path": str(project.recordings / "negative/train/local/c.wav")},
        {"role": "speech", "path": "/elsewhere/speech.wav"},
    ]
    project.path("dataset-manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = data_summary(project, downloads)
    assert summary["training_fingerprint"] == "f" * 64
    assert summary["recordings"] == {"train_negative/kitchen": 2, "train_negative/local": 1}
    negative = summary["sampling_shares"]["negative"]
    assert set(negative) == {"own_negative", "satellite_negative", "speech"}
    assert sum(negative.values()) == pytest.approx(1, abs=1e-3)
    assert sum(summary["sampling_shares"]["positive"].values()) == pytest.approx(1, abs=1e-3)


def test_executor_gets_the_worker_command_with_the_local_gpu_lease(tmp_path):
    project = Project.create(tmp_path / "p", "Hey Nova")
    project.config["training"]["executor"] = ["/opt/queue/run"]
    (project.features / "own").mkdir(parents=True)
    (project.features / "own_negative").mkdir()
    calls = []

    def run(command, check):
        calls.append(command)
        (project.model_dir / TFLITE).parent.mkdir(parents=True, exist_ok=True)
        (project.model_dir / TFLITE).write_bytes(b"x")
        return subprocess.CompletedProcess(command, 0)

    class Lease:
        def fileno(self):
            return 7

    model = train(project, tmp_path / "downloads", runner=run, gpu_handle=Lease())
    assert calls[0][:2] == ["/opt/queue/run", sys.executable]
    worker = calls[0].index("wake_word_trainer.training_worker")
    assert calls[0][worker + 1 : worker + 3] == ["--gpu-lock-fd", "7"]
    assert model == project.model_dir / TFLITE


def test_executor_worker_on_the_trainer_host_shares_the_pipeline_lease(tmp_path):
    # Regression of 0.7.1: the pipeline kept its lease but did not hand it to the
    # executor, so a worker run on the trainer's own host locked it a second time
    # and failed with "GPU wird bereits ... belegt".
    path = tmp_path / "gpu.lock"
    worker = (
        "import sys; from pathlib import Path; from wake_word_trainer.gpu import lease\n"
        "fd = int(sys.argv[sys.argv.index('--gpu-lock-fd') + 1]) if '--gpu-lock-fd' in sys.argv else None\n"
        "with lease('student-training', Path(sys.argv[1]), inherited_fd=fd):\n"
        "    print('Step #1', flush=True)\n"
    )
    # Like a queue on the trainer's host: run the worker command, keep the descriptor open.
    executor = (
        "import subprocess, sys\n"
        "argv = sys.argv[1:]\n"
        "fds = (int(argv[argv.index('--gpu-lock-fd') + 1]),) if '--gpu-lock-fd' in argv else ()\n"
        "sys.exit(subprocess.run(argv, pass_fds=fds).returncode)\n"
    )
    steps = []
    with lease("training-pipeline", path) as handle:
        shared = [sys.executable, "-c", executor, sys.executable, "-c", worker, str(path)]
        delegated = [*shared, "--gpu-lock-fd", str(handle.fileno())]
        assert _stream(delegated, tmp_path / "training.log", steps.append, handle) == 0
        assert steps == [1]
        assert _stream(shared, tmp_path / "training.log", None) != 0
        assert busy(path)
    assert not busy(path)


@pytest.mark.parametrize("executor", ["run", ["relative/run"], [""], [7]])
def test_invalid_executor_is_rejected(tmp_path, executor):
    import yaml

    project = Project.create(tmp_path / "p", "Hey Nova")
    config = yaml.safe_load(project.path("wakeword.yaml").read_text())
    config.setdefault("training", {})["executor"] = executor
    project.path("wakeword.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(ProjectError, match=r"training\.executor"):
        Project.load(project.root)
