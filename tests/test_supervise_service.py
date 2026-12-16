import os
from pathlib import Path
import shutil
import subprocess


def test_memory_exit_retries_with_backoff_and_stops_on_an_unrelated_failure(tmp_path):
    supervisor = Path(__file__).resolve().parents[1] / "scripts/supervise_service.sh"
    shutil.copyfile(supervisor, tmp_path / supervisor.name)
    (tmp_path / "run_service.sh").write_text(
        'printf "%s %s\n" "$PHOSPHOR_MEMORY_RECOVERY" "$1" >> "$ATTEMPTS"\n'
        'if (( $(wc -l < "$ATTEMPTS") < 5 )); then exit 75; fi\n'
        'exit 2\n'
    )
    fake_sleep = tmp_path / "sleep"
    fake_sleep.write_text('#!/bin/sh\nprintf "%s\n" "$1" >> "$DELAYS"\n')
    fake_sleep.chmod(0o755)
    attempts, delays = tmp_path / "attempts", tmp_path / "delays"
    result = subprocess.run(
        ["bash", str(tmp_path / supervisor.name), "service settings"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
             "ATTEMPTS": str(attempts), "DELAYS": str(delays)},
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2
    assert attempts.read_text().splitlines() == ["0 service settings"] + ["1 service settings"] * 4
    assert delays.read_text().splitlines() == ["30", "60", "120", "120"]
