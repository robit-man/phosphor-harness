import os
from pathlib import Path

from scripts.prune_runtime_cache import prune


def test_prune_keeps_live_and_recent_runtime_sources(tmp_path):
    sources = [tmp_path / f"sources-{index:016x}" for index in range(1, 7)]
    for index, path in enumerate(sources):
        path.mkdir()
        os.utime(path, (100 + index, 100 + index))
    executable = sources[0] / "llama_cpp/build/bin/llama-server"
    executable.parent.mkdir(parents=True)
    executable.touch()
    for index, path in enumerate(sources):
        os.utime(path, (100 + index, 100 + index))
    legacy = tmp_path / "sources"
    legacy.mkdir()
    user_data = tmp_path / "weights"
    user_data.mkdir()
    (user_data / "model.gguf").touch()
    (tmp_path / "service.env").write_text(f"llama={executable}\nsources={sources[-1]}\n")
    count, _ = prune(tmp_path, process_paths=[sources[1] / "fine_tuning_suite"])
    assert count == 1
    assert not sources[2].exists()
    assert all(path.exists() for path in (sources[0],sources[1],*sources[3:],legacy,user_data))


def test_prune_preserves_running_release_and_latest_rollbacks(tmp_path):
    releases = tmp_path / "releases"
    releases.mkdir()
    versions = [releases / f"0.4.{index}" for index in range(1, 7)]
    for path in versions:
        path.mkdir()
    (tmp_path / "current").symlink_to(versions[0])
    count, _ = prune(tmp_path, process_paths=[versions[1] / "scripts/run_service.sh"])
    assert count == 1
    assert not versions[2].exists()
    assert all(path.exists() for path in (versions[0],versions[1],*versions[3:]))
