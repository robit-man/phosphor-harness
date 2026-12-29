import json
import os
from pathlib import Path
import subprocess

import pytest

from sophon_harness import preferences, resource_limits


def test_automatic_limits_follow_service_cpu_affinity(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(6)))
    assert resource_limits.resource_limits({"mode": "auto"}, True) == (
        resource_limits.ResourceLimits("auto", 3584, 3, 0, 128)
    )
    assert resource_limits.resource_limits({"mode": "manual", "cpu_threads": 12}, False).cpu_threads == 6
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0})
    assert resource_limits.resource_limits({"mode": "auto"}, False).cpu_threads == 1


@pytest.mark.parametrize("unified", [False, True])
def test_cli_and_service_read_the_same_persistent_policy(tmp_path, unified):
    source = Path(__file__).resolve().parents[1]
    root = tmp_path / "phosphor-harness"
    root.mkdir()
    (root / "current").symlink_to(source)
    (root / "service.env").write_text('declare -a jetson_args=([0]="--unified-memory")\n'
                                       if unified else 'declare -a jetson_args=()\n')
    preferences.save_preferences(root, {"volume": 70}, restart=False)
    calls = tmp_path / "service-calls"
    systemctl = tmp_path / "systemctl"
    systemctl.write_text('#!/bin/sh\necho "$@" >> "$CALLS"\n')
    systemctl.chmod(0o755)
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path), PATH=f"{tmp_path}:{os.environ['PATH']}", CALLS=str(calls))

    def cli(*args, success=True):
        result = subprocess.run(["bash", str(source / "quickstart.sh"), "resources", *args], env=env,
                                capture_output=True, text=True, timeout=10)
        assert (result.returncode == 0) == success, result.stderr
        return json.loads(result.stdout) if success else result.stderr

    initial = cli()
    assert initial["mode"] == "auto"
    assert not calls.exists()
    assert initial["memory"] == ("shared" if unified else "vram")
    manual = cli("manual", "--reserve-mib", "4096", "--cpu-threads", "1", "--microbatch", "64")
    assert manual["reserve_mib"] == 4096
    assert cli("manual", "--cpu-threads", "1") == manual
    assert cli() == manual
    assert "reserve_mib" in cli("manual", "--reserve-mib", "100", success=False)
    assert "microbatch" in cli("manual", "--microbatch", "1024", success=False)
    if unified:
        assert "cache_mib" in cli("manual", "--cache-mib", "512", success=False)
    assert cli() == manual
    output = subprocess.check_output(["/usr/bin/python3", "-m", "sophon_harness.preferences",
                                      str(root), str(root / "profile")], cwd=source, text=True)
    assert output.splitlines()[-1] == f"manual 4096 1 {manual['cache_mib']} 64"
    assert cli("auto") == initial
    assert preferences.read_preferences(root) == {"volume": 70, "resources": {"mode": "auto"}}
    assert calls.read_text().splitlines() == ["--user --no-pager try-restart phosphor.service"] * 2


def test_restart_failure_restores_previous_policy(tmp_path, monkeypatch):
    preferences.save_preferences(tmp_path, {"resources": {"mode": "auto"}}, restart=False)

    def fail_restart(*args):
        raise RuntimeError("service unavailable")

    monkeypatch.setattr(preferences, "systemctl", fail_restart)
    with pytest.raises(RuntimeError, match="service unavailable"):
        preferences.save_preferences(tmp_path, {"resources": {"mode": "manual", "cpu_threads": 1}})
    assert preferences.read_preferences(tmp_path)["resources"] == {"mode": "auto"}
