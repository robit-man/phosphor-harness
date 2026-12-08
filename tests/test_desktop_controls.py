import io
import json
import tarfile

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
    assert not control.install_desktop(tmp_path, code, config, "0.4.15", args + ["--update-install"])
    assert (tmp_path / "current").resolve() == code
    assert json.loads((tmp_path / "installed.json").read_text()) == {
        "version": "0.4.15", "args": ["--weights", str(tmp_path / "weights"), "--context", "4096"],
    }
    assert "OnCalendar=daily" in (config / "systemd/user" / control.TIMER).read_text()
    assert "phosphor" in (config / "autostart/phosphor-tray.desktop").read_text().lower()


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


def test_voice_icon_events_follow_local_and_prism_playback(tmp_path):
    from sophon_harness.voice_activity import publish_activity

    for event, phase in (("listening", "listening"), ("speech_detected", "hearing"),
                         ("turn_committed", "thinking"), ("first_non_silent_pcm", "speaking"),
                         ("turn_complete", "listening"), ("client.speech_detected", "hearing"),
                         ("input.committed", "thinking"), ("client.playback_opened", "speaking"),
                         ("client.playback_drained", "listening"), ("microphone_reconnecting", "waiting")):
        publish_activity(tmp_path, event)
        assert json.loads((tmp_path / "state/voice-activity.json").read_text())["phase"] == phase
