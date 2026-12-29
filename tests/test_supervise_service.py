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


def test_pressure_recovery_uses_the_last_attempted_context_tier(tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    shutil.copyfile(scripts / "supervise_service.sh", tmp_path / "supervise_service.sh")
    shutil.copyfile(scripts / "context_size.py", tmp_path / "context_size.py")
    (tmp_path / "run_service.sh").write_text(
        'printf "%s\\n" "${PHOSPHOR_RECOVERY_MAX_CONTEXT:-auto}" >> "$ATTEMPTS"\n'
        'if (( $(wc -l < "$ATTEMPTS") == 1 )); then echo 65536 > "$PHOSPHOR_CONTEXT_ATTEMPT_FILE"; exit 75; fi\n'
        'if (( $(wc -l < "$ATTEMPTS") == 2 )); then echo 32768 > "$PHOSPHOR_CONTEXT_ATTEMPT_FILE"; exit 75; fi\n'
        'exit 0\n'
    )
    fake_sleep = tmp_path / "sleep"
    fake_sleep.write_text("#!/bin/sh\nexit 0\n")
    fake_sleep.chmod(0o755)
    attempts = tmp_path / "attempts"
    result = subprocess.run(["bash", str(tmp_path / "supervise_service.sh"), "settings"],
                            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ATTEMPTS": str(attempts)},
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0
    assert attempts.read_text().splitlines() == ["auto", "32768", "16384"]


def test_idle_growth_restores_larger_automatic_context_after_pressure(tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    shutil.copyfile(scripts / "supervise_service.sh", tmp_path / "supervise_service.sh")
    shutil.copyfile(scripts / "context_size.py", tmp_path / "context_size.py")
    (tmp_path / "run_service.sh").write_text(
        'echo "${PHOSPHOR_RECOVERY_MAX_CONTEXT:-auto} $PHOSPHOR_MEMORY_RECOVERY" >> "$ATTEMPTS"\n'
        'if (( $(wc -l < "$ATTEMPTS") == 1 )); then echo 8192 > "$PHOSPHOR_CONTEXT_ATTEMPT_FILE"; exit 75; fi\n'
        'if (( $(wc -l < "$ATTEMPTS") == 2 )); then echo 8192 > "$PHOSPHOR_CONTEXT_GROWTH_FILE"; exit 76; fi\n'
        'exit 0\n'
    )
    fake_sleep = tmp_path / "sleep"
    fake_sleep.write_text("#!/bin/sh\nexit 0\n")
    fake_sleep.chmod(0o755)
    attempts = tmp_path / "attempts"
    result = subprocess.run(["bash", str(tmp_path / "supervise_service.sh"), "settings"],
                            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ATTEMPTS": str(attempts)},
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0
    assert attempts.read_text().splitlines() == ["auto 0", "4096 1", "8192 0"]


def test_measured_context_pressure_cap_survives_independent_service_restart(tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    shutil.copyfile(scripts / "supervise_service.sh", tmp_path / "supervise_service.sh")
    shutil.copyfile(scripts / "context_size.py", tmp_path / "context_size.py")
    weights = tmp_path / "weights"
    (weights / "backplane").mkdir(parents=True)
    model = weights / "backplane/model-q4_k_m.gguf"
    model.write_text("fixture model")
    (weights / "backplane/mmproj-bf16.gguf").write_text("fixture projector")
    state = tmp_path / "state"
    state.mkdir()
    settings = tmp_path / "settings"
    settings.write_text(f"weights={weights}\nstate={state}\ncontext=auto\n")
    (tmp_path / "run_service.sh").write_text(
        'echo "${PHOSPHOR_RECOVERY_MAX_CONTEXT:-auto} $PHOSPHOR_MEMORY_RECOVERY" >> "$ATTEMPTS"\n'
        'if (( $(wc -l < "$ATTEMPTS") == 1 )); then echo 65536 > "$PHOSPHOR_CONTEXT_ATTEMPT_FILE"; exit 75; fi\n'
        'exit 0\n'
    )
    fake_sleep = tmp_path / "sleep"
    fake_sleep.write_text("#!/bin/sh\nexit 0\n")
    fake_sleep.chmod(0o755)
    attempts = tmp_path / "attempts"
    environment = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ATTEMPTS": str(attempts)}
    command = ["bash", str(tmp_path / "supervise_service.sh"), str(settings)]
    assert subprocess.run(command, env=environment, capture_output=True, timeout=5).returncode == 0
    assert subprocess.run(command, env=environment, capture_output=True, timeout=5).returncode == 0
    (tmp_path / "preferences.json").write_text('{"volume": 80, "resources": {"mode": "auto"}}')
    assert subprocess.run(command, env=environment, capture_output=True, timeout=5).returncode == 0
    # A changed reserve invalidates a measured ceiling even with the same files.
    (tmp_path / "preferences.json").write_text('{"resources": {"mode": "manual", "reserve_mib": 4096}}')
    assert subprocess.run(command, env=environment, capture_output=True, timeout=5).returncode == 0
    (tmp_path / "preferences.json").unlink()
    model.write_text("different fixture model")
    assert subprocess.run(command, env=environment, capture_output=True, timeout=5).returncode == 0
    assert attempts.read_text().splitlines() == [
        "auto 0", "32768 1", "32768 0", "32768 0", "auto 0", "auto 0",
    ]
