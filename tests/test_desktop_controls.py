import base64
import fcntl
import hashlib
import io
import json
import subprocess
import tarfile
from urllib.error import HTTPError

import pytest

from sophon_harness import control, update


def test_prism_selection_preserves_service_startup(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(control, "systemctl", lambda *args: calls.append(args))
    token = tmp_path / "token"
    token.write_text("test credential")
    token.chmod(0o600)
    control.change_selection(tmp_path, prism={
        "url": "ws://127.0.0.1:19695/acoustic", "token_file": str(token),
    })
    assert control.selected_model(tmp_path) == "phosphor"
    assert calls == []

    control.change_selection(tmp_path, model="prism")
    assert control.selected_model(tmp_path) == "prism"
    control.change_selection(tmp_path, model="phosphor")
    assert calls == [("try-restart", control.SERVICE)] * 2


@pytest.mark.parametrize("url", ["ws://example.org:1234/acoustic", "ws://localhost:1234/tts"])
def test_prism_requires_forwarded_authentic_endpoint(tmp_path, url):
    with pytest.raises(ValueError, match="loopback"):
        control.validated_prism(url, str(tmp_path / "token"))


def test_install_keeps_existing_update_preference_and_arguments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = tmp_path / "new release"
    code.mkdir()
    config = tmp_path / "config"
    args = ["--manual", "--root", str(tmp_path), "--weights", "weights", "--context", "4096"]
    assert control.install_desktop(tmp_path, code, config, "0.4.14", args)
    runtime_python = tmp_path / "voice-cu130/bin/python"
    sources = tmp_path / "sources-pinned"
    assert not control.install_desktop(tmp_path, code, config, "0.4.15", args + ["--update-install"],
                                       voice_python=runtime_python, sources=sources, data_home=tmp_path / "data")
    assert (tmp_path / "current").resolve() == code
    assert json.loads((tmp_path / "installed.json").read_text()) == {
        "version": "0.4.15", "args": ["--weights", str(tmp_path / "weights"), "--context", "4096"],
        "voice_python": str(runtime_python), "sources": str(sources),
    }
    timer = (config / "systemd/user" / control.TIMER).read_text()
    assert "OnCalendar=*:0/15" in timer and "Persistent=true" in timer
    assert "phosphor" in (config / "autostart/phosphor-tray.desktop").read_text().lower()
    launcher = (tmp_path / "data/applications/io.github.robit_man.PhosphorObservatory.desktop").read_text()
    assert "runtime_observatory_window.py" in launcher and "observatory-icon.png" in launcher
    assert "StartupWMClass=io.github.robit_man.PhosphorObservatory" in launcher


def test_update_rejects_files_outside_package(tmp_path):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        file = tarfile.TarInfo("package/../../outside")
        file.size = 1
        archive.addfile(file, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unexpected path"):
        update.unpack_package(stream.getvalue(), tmp_path)
    assert not (tmp_path.parent / "outside").exists()


def test_updater_skips_equal_or_older_versions(tmp_path, monkeypatch):
    (tmp_path / "installed.json").write_text('{"version":"0.4.15","args":[]}')
    queries = []

    def fetch(url, _limit):
        queries.append(url)
        return b'{"name":"phosphor-harness","version":"0.4.14"}'

    monkeypatch.setattr(update, "fetch", fetch)
    update.update(tmp_path)
    assert queries == ["https://registry.npmjs.org/phosphor-harness/latest"]


@pytest.mark.parametrize("active", [True, False])
def test_equal_version_still_refreshes_hub_weights(tmp_path, monkeypatch, active):
    helper = tmp_path / "current/scripts/fetch_phosphor.py"
    helper.parent.mkdir(parents=True)
    helper.touch()
    weights = tmp_path / "weights"
    weights.mkdir()
    pending = weights / ".restart-pending"
    ready = tmp_path / "state/voice.ready"
    ready.parent.mkdir()
    ready.touch()
    (tmp_path / "installed.json").write_text('{"version":"0.4.38","args":[]}')
    fake_release(monkeypatch, "0.4.38")
    commands = []

    def run(command, *, check=False):
        commands.append(command)
        if command[-1] == "--refresh":
            pending.touch()
        return subprocess.CompletedProcess(command, 0 if active or command[:3] != ["systemctl", "--user", "is-active"] else 3)

    monkeypatch.setattr(update.subprocess, "run", run)
    update.update(tmp_path)
    assert commands[0] == [str(tmp_path / "tools/bin/python"), str(helper), str(weights), "--refresh"]
    assert (["systemctl", "--user", "try-restart", update.SERVICE] in commands) is active
    if active:
        restart = commands.index(["systemctl", "--user", "try-restart", update.SERVICE])
        assert commands[restart - 1] == ["systemctl", "--user", "reset-failed", update.SERVICE]
    assert ready.exists() is not active
    assert not pending.exists()


def test_voice_icon_events_follow_local_and_prism_playback(tmp_path):
    from sophon_harness.voice_activity import publish_activity

    for event, phase in (("listening", "listening"), ("speech_detected", "hearing"),
                         ("turn_committed", "thinking"), ("first_non_silent_pcm", "speaking"),
                         ("turn_complete", "listening"), ("client.speech_detected", "hearing"),
                         ("input.committed", "thinking"), ("client.playback_opened", "speaking"),
                         ("client.playback_drained", "listening"), ("microphone_reconnecting", "waiting")):
        publish_activity(tmp_path, event)
        assert json.loads((tmp_path / "state/voice-activity.json").read_text())["phase"] == phase


def fake_release(monkeypatch, version="0.4.22"):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, body in (("package/package.json", json.dumps({"name": "phosphor-harness", "version": version})),
                           ("package/quickstart.sh", "exit 0\n")):
            data = body.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    tarball = stream.getvalue()
    integrity = "sha512-" + base64.b64encode(hashlib.sha512(tarball).digest()).decode()
    url = f"https://registry.npmjs.org/phosphor-harness/-/phosphor-harness-{version}.tgz"
    latest = json.dumps({"name": "phosphor-harness", "version": version,
                         "dist": {"tarball": url, "integrity": integrity}}).encode()
    monkeypatch.setattr(update, "fetch", lambda target, _limit: tarball if target == url else latest)
    return latest, url, tarball


def record_commands(monkeypatch, active):
    commands = []

    def run(command, check=False):
        commands.append(command)
        if command[:3] == ["systemctl", "--user", "is-active"]:
            return subprocess.CompletedProcess(command, 0 if active.pop(0) else 3)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(update.subprocess, "run", run)
    return commands


def test_updater_waits_while_another_setup_holds_the_lock(tmp_path, monkeypatch):
    (tmp_path / "installed.json").write_text('{"version":"0.4.21","args":[]}')
    fake_release(monkeypatch)
    commands = record_commands(monkeypatch, [])
    with (tmp_path / "setup.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        update.update(tmp_path)
    assert commands == []


def test_updater_restarts_voice_that_was_running_before_the_update(tmp_path, monkeypatch):
    (tmp_path / "installed.json").write_text('{"version":"0.4.21","args":[]}')
    fake_release(monkeypatch)
    commands = record_commands(monkeypatch, [True, False])
    update.update(tmp_path)
    assert commands[1][:2] == ["bash", commands[1][1]] and commands[1][-1] == "--update-install"
    assert commands[-1] == ["systemctl", "--user", "start", "--no-block", update.SERVICE]
    assert commands[-2] == ["systemctl", "--user", "reset-failed", update.SERVICE]


def test_updater_leaves_a_stopped_voice_service_stopped(tmp_path, monkeypatch):
    (tmp_path / "installed.json").write_text('{"version":"0.4.21","args":[]}')
    fake_release(monkeypatch)
    commands = record_commands(monkeypatch, [False])
    update.update(tmp_path)
    assert not any(command[:3] == ["systemctl", "--user", "start"] for command in commands)


def test_package_upgrade_checks_weights_with_new_install_settings(tmp_path, monkeypatch):
    installed = tmp_path / "installed.json"
    old = {"version": "0.4.43", "args": []}
    new = {"version": "0.4.44", "args": ["--no-camera"]}
    installed.write_text(json.dumps(old))
    checked = []

    def upgrade(root, current):
        assert root == tmp_path and current == old
        installed.write_text(json.dumps(new))
        return True

    monkeypatch.setattr(update, "update_harness", upgrade)
    monkeypatch.setattr(update, "refresh_weights", lambda root, settings: checked.append((root, settings)))
    update.update(tmp_path)
    assert checked == [(tmp_path, new)]


@pytest.mark.parametrize("configured", ["weights", "alias", "custom"])
def test_updater_recognizes_explicit_managed_weights(tmp_path, monkeypatch, configured):
    helper = tmp_path / "current/scripts/fetch_phosphor.py"
    helper.parent.mkdir(parents=True)
    helper.touch()
    (tmp_path / "weights").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "weights", target_is_directory=True)
    commands = record_commands(monkeypatch, [])
    update.refresh_weights(tmp_path, {"args": ["--weights", str(tmp_path / configured)]})
    if configured == "custom":
        assert not commands
    else:
        assert commands == [[str(tmp_path / "tools/bin/python"), str(helper), str(tmp_path / "weights"), "--refresh"]]


@pytest.mark.parametrize("valid", [True, False])
def test_tarball_404_retries_at_a_fresh_url_and_checks_integrity(tmp_path, monkeypatch, valid):
    (tmp_path / "installed.json").write_text('{"version":"0.4.21","args":[]}')
    latest, tarball_url, tarball = fake_release(monkeypatch)
    commands = record_commands(monkeypatch, [False])
    calls, delays = [], []

    def fetch(url, limit):
        calls.append(url)
        if url.endswith("/latest"):
            return latest
        assert limit == update.MAX_PACKAGE_BYTES
        if url == tarball_url:
            raise HTTPError(url, 404, "Not Found", None, None)
        assert url.startswith(tarball_url + "?phosphor-retry=")
        return tarball if valid else b"wrong tarball"

    monkeypatch.setattr(update, "fetch", fetch)
    monkeypatch.setattr(update.time, "sleep", delays.append)
    if valid:
        update.update(tmp_path)
        assert [command[0] for command in commands] == ["systemctl", "bash"]
    else:
        with pytest.raises(ValueError, match="integrity check"):
            update.update(tmp_path)
        assert commands == []
    assert len(calls) == 3 and delays == [2]


def test_persistent_tarball_404_defers_without_installing(tmp_path, monkeypatch, capsys):
    installed = tmp_path / "installed.json"
    current = '{"version":"0.4.21","args":[]}'
    installed.write_text(current)
    latest, tarball_url, _ = fake_release(monkeypatch)
    commands = record_commands(monkeypatch, [])
    attempts, delays = [], []

    def fetch(url, _limit):
        if url.endswith("/latest"):
            return latest
        attempts.append(url)
        raise HTTPError(url, 404, "Not Found", None, None)

    monkeypatch.setattr(update, "fetch", fetch)
    monkeypatch.setattr(update.time, "sleep", delays.append)
    update.update(tmp_path)
    assert not commands and installed.read_text() == current
    assert delays == [2, 6]
    assert attempts[0] == tarball_url and len(set(attempts)) == 3
    assert "next update check" in capsys.readouterr().out


def test_updated_release_refreshes_only_the_existing_tray(tmp_path, monkeypatch):
    from sophon_harness import tray_reload

    calls = []
    monkeypatch.setattr(tray_reload, "reload_running_trays", calls.append)
    code = tmp_path / "release"
    code.mkdir()
    control.install_desktop(tmp_path, code, tmp_path / "config", "0.4.47", [])
    control.install_desktop(tmp_path, code, tmp_path / "config", "0.4.47", [])
    assert calls == []
    control.install_desktop(tmp_path, code, tmp_path / "config", "0.4.48", [])
    assert calls == [tmp_path]


def test_tray_process_matches_only_this_installation(tmp_path):
    from sophon_harness.tray_reload import tray_process

    root = tmp_path / "phosphor"
    process = tmp_path / "1234"
    process.mkdir()
    for base, expected in ((root / "current", True), (root / "releases/0.4.47", True),
                           (tmp_path / "other/current", False)):
        (process / "cmdline").write_bytes(f"/usr/bin/python3\0{base}/sophon_harness/tray.py\0{root}\0".encode())
        assert tray_process(process, root) is expected


def test_managed_prism_backend_restarts_when_its_weight_cache_changes(tmp_path, monkeypatch):
    helper = tmp_path / "current/scripts/fetch_phosphor.py"
    helper.parent.mkdir(parents=True)
    helper.touch()
    weights = tmp_path / "weights"
    weights.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    (state / "managed-prism-backend.json").write_text('{"service":"phosphor-prism-backend.service"}')
    pending = weights / ".prism-restart-pending"
    commands = []

    def run(command, *, check=False):
        commands.append(command)
        if command[-1] == "--refresh":
            pending.touch()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(update.subprocess, "run", run)
    update.refresh_weights(tmp_path, {"args": []})
    assert ["systemctl", "--user", "try-restart", "phosphor-prism-backend.service"] in commands
    restart = commands.index(["systemctl", "--user", "try-restart", "phosphor-prism-backend.service"])
    assert commands[restart - 1] == ["systemctl", "--user", "reset-failed", "phosphor-prism-backend.service"]
    assert not pending.exists()


def test_failed_managed_weight_restart_is_retried_on_next_update(tmp_path, monkeypatch):
    helper = tmp_path / "current/scripts/fetch_phosphor.py"
    helper.parent.mkdir(parents=True)
    helper.touch()
    weights = tmp_path / "weights"
    weights.mkdir()
    pending = weights / ".restart-pending"
    pending.touch()
    commands = []

    def run(command, *, check=False):
        commands.append(command)
        if command == ["systemctl", "--user", "try-restart", update.SERVICE]:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(update.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        update.refresh_weights(tmp_path, {"args": []})
    assert pending.exists()
    assert commands[-2] == ["systemctl", "--user", "reset-failed", update.SERVICE]


def test_managed_prism_runtime_is_refreshed_on_package_update(tmp_path, monkeypatch):
    from sophon_harness import tray_reload

    commands = []
    monkeypatch.setattr(control, "systemctl", lambda *args, **_kwargs: commands.append(args))
    monkeypatch.setattr(tray_reload, "reload_running_trays", lambda root: None)
    state = tmp_path / "state"
    state.mkdir()
    (state / "managed-prism-backend.json").write_text(json.dumps({
        "portal_service": "phosphor-prism-portal.service", "service": "phosphor-prism-backend.service",
        "runtime_managed": True,
    }))
    (tmp_path / "selection.json").write_text('{"model":"prism"}')
    code = tmp_path / "release"
    code.mkdir()
    control.install_desktop(tmp_path, code, tmp_path / "config", "0.4.61", [])
    commands.clear()
    control.install_desktop(tmp_path, code, tmp_path / "config", "0.4.62", [])
    assert commands == [("try-restart", "phosphor-prism-portal.service"),
                        ("is-enabled", "--quiet", "phosphor-prism-backend.service"),
                        ("disable", "--no-reload", "phosphor-prism-backend.service"),
                        ("is-active", "--quiet", control.SERVICE),
                        ("try-restart", "phosphor-prism-backend.service")]
    commands.clear()
    control.install_desktop(tmp_path, code, tmp_path / "config", "0.4.62", [])
    assert all(command[0] != "try-restart" for command in commands)
    commands.clear()
    control.install_desktop(tmp_path, code, tmp_path / "config", "0.4.63", ["--update-install"])
    assert ("try-restart", "phosphor-prism-portal.service") in commands
    assert ("try-restart", "phosphor-prism-backend.service") not in commands


def test_registered_prism_weights_follow_listening_lifecycle(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(control, "systemctl", lambda *args, **_kwargs: commands.append(args))
    control.manage_prism_backend(tmp_path, "start")
    control.manage_prism_backend(tmp_path, "stop")
    assert commands == []

    state = tmp_path / "state"
    state.mkdir()
    (state / "managed-prism-backend.json").write_text('{"service":"phosphor-prism-backend.service"}')
    (tmp_path / "selection.json").write_text('{"model":"prism"}')
    control.manage_prism_backend(tmp_path, "start")
    control.manage_prism_backend(tmp_path, "stop")
    (tmp_path / "selection.json").write_text('{"model":"phosphor"}')
    control.manage_prism_backend(tmp_path, "start")
    assert commands == [("start", "--no-block", "phosphor-prism-backend.service"),
                        ("stop", "--no-block", "phosphor-prism-backend.service")]


def test_install_does_not_wake_paused_managed_prism(tmp_path, monkeypatch):
    from sophon_harness import tray_reload

    commands = []
    def systemctl(*args, **_kwargs):
        commands.append(args)
        if args[0] == "is-active":
            raise RuntimeError("inactive")

    monkeypatch.setattr(control, "systemctl", systemctl)
    monkeypatch.setattr(tray_reload, "reload_running_trays", lambda root: None)
    state = tmp_path / "state"
    state.mkdir()
    (state / "managed-prism-backend.json").write_text('{"service":"phosphor-prism-backend.service","runtime_managed":true}')
    (tmp_path / "selection.json").write_text('{"model":"prism"}')
    code = tmp_path / "release"
    code.mkdir()
    control.install_desktop(tmp_path, code, tmp_path / "config", "0.4.86", [])
    commands.clear()
    control.install_desktop(tmp_path, code, tmp_path / "config", "0.4.87", [])
    assert ("disable", "--no-reload", "phosphor-prism-backend.service") in commands
    assert ("stop", "--no-block", "phosphor-prism-backend.service") in commands
    assert all(command[0] not in {"start", "try-restart"} for command in commands)


def test_desktop_installs_supervised_tray_and_login_entrypoint(tmp_path):
    code = tmp_path / "release"
    code.mkdir()
    config = tmp_path / "config"
    control.install_desktop(tmp_path, code, config, "0.4.69", [])
    unit = (config / "systemd/user/phosphor-tray.service").read_text()
    launcher = (config / "autostart/phosphor-tray.desktop").read_text()
    assert "Restart=on-failure" in unit
    assert "StartLimitIntervalSec=0" in unit
    assert "current/sophon_harness/tray.py" in unit
    assert "ensure-tray" in launcher
