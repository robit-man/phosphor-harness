import json
from types import SimpleNamespace
from unittest.mock import Mock

from sophon_harness import computer, desktop_applications, desktop_controls as controls, desktop_windows
from sophon_harness import desktop_audio


def test_gpu_picker_tolerates_unknown_jetson_memory_and_malformed_rows(monkeypatch):
    rows = "\n".join([
        "6e4e0d5f-22db-582d-b134-843ecdda5ef9, Orin (nvgpu), [N/A], 8.7",
        "GPU-incomplete, missing capability, 16384",
        "GPU-unknown, unknown capability, 24576, [N/A]",
        "GPU-older, unsupported compute capability, 16384, 7.5",
        "GPU-small, insufficient memory, 8192, 8.6",
        "GPU-eligible, GeForce RTX 3090, 24576, 8.6",
    ])
    monkeypatch.setattr(desktop_audio.subprocess, "check_output", lambda *args, **kwargs: rows)
    assert desktop_audio.gpu_devices() == [("GPU-eligible", "GeForce RTX 3090", 24576, "8.6")]


def test_dbus_application_reports_activation_error():
    app = Mock()
    app.get_is_hidden.return_value = False
    app.get_id.return_value = "org.example.Notes.desktop"
    app.get_boolean.return_value = True
    app.launch_uris_finish.side_effect = RuntimeError("The application disconnected during activation.")
    app.launch_uris_async.side_effect = lambda uris, context, cancel, callback, data: callback(app, object(), data)
    registry = Mock()
    registry.DesktopAppInfo.new.return_value = app
    glib = SimpleNamespace(MainLoop=Mock(), Error=RuntimeError)

    result = desktop_applications.applications(registry, glib, "application_open", app.get_id(), "")
    assert result["error"] == "application_activation_failed"
    assert "disconnected" in result["message"]
    app.launch_uris_as_manager.assert_not_called()


def test_application_discovery_reports_default_before_a_separate_launch():
    app = Mock()
    app.get_id.return_value = "org.example.Notes.desktop"
    app.get_display_name.return_value = "Notes"
    app.should_show.return_value = True
    app.get_is_hidden.return_value = False
    app.get_boolean.return_value = False
    app.launch_uris_as_manager.return_value = True
    registry = Mock()
    registry.AppInfo.get_all_for_type.return_value = [app]
    registry.AppInfo.get_default_for_type.return_value = app
    registry.DesktopAppInfo.new.return_value = app

    glib = SimpleNamespace(SpawnFlags=SimpleNamespace(SEARCH_PATH=1, STDOUT_TO_DEV_NULL=2, STDERR_TO_DEV_NULL=4))
    result = desktop_applications.applications(registry, glib, "application_status", "", "text/plain")
    assert result["applications"] == [{"id": app.get_id(), "name": "Notes", "default": True}]
    app.launch_uris_as_manager.assert_not_called()

    result = desktop_applications.applications(registry, glib, "application_open", app.get_id(), "")
    assert result["launch_requested"]
    app.launch_uris_as_manager.assert_called_once_with([], None, 7)


def test_application_launch_passes_existing_file_to_selected_app(tmp_path, monkeypatch):
    source = tmp_path / "review notes #30.md"
    source.write_text("Notes")
    app = Mock()
    app.get_is_hidden.return_value = False
    app.get_id.return_value = "org.example.Notes.desktop"
    app.get_display_name.return_value = "Notes"
    app.supports_files.return_value = True
    app.get_boolean.return_value = False
    registry = Mock()
    registry.DesktopAppInfo.new.return_value = app
    glib = SimpleNamespace(SpawnFlags=SimpleNamespace(SEARCH_PATH=1, STDOUT_TO_DEV_NULL=2, STDERR_TO_DEV_NULL=4))

    def run(_python, _helper, *args, timeout):
        assert timeout == 12
        return json.dumps(desktop_applications.applications(registry, glib, *args))

    monkeypatch.setattr(controls, "_run", run)
    arguments = {"action": "application_open", "application": app.get_id(), "path": str(source)}
    receipt = controls.desktop_control(arguments)
    assert receipt["launch_requested"] and receipt["path"] == str(source)
    app.launch_uris_as_manager.assert_called_once_with([source.as_uri()], None, 7)

    app.launch_uris_as_manager.reset_mock()
    missing = controls.desktop_control({**arguments, "path": str(tmp_path / "missing.md")})
    assert missing["error"] == "ToolInputError"
    app.launch_uris_as_manager.assert_not_called()


def test_application_launch_passes_http_url_only_to_selected_app(monkeypatch):
    app = Mock()
    app.get_is_hidden.return_value = False
    app.get_id.return_value = "example-browser.desktop"
    app.get_display_name.return_value = "Example Browser"
    app.supports_uris.return_value = True
    app.get_boolean.return_value = False
    registry = Mock()
    registry.DesktopAppInfo.new.return_value = app
    glib = SimpleNamespace(SpawnFlags=SimpleNamespace(SEARCH_PATH=1, STDOUT_TO_DEV_NULL=2, STDERR_TO_DEV_NULL=4))
    monkeypatch.setattr(controls, "_run", lambda _python, _helper, *args, **_: json.dumps(
        desktop_applications.applications(registry, glib, *args)))

    args = {"action": "application_open", "application": "example-browser.desktop"}
    url = "http://localhost:8888/two?from=one"
    result = controls.desktop_control({**args, "url": url})
    assert result["launch_requested"] and result["requested_url"] == url
    registry.DesktopAppInfo.new.assert_called_once_with(args["application"])
    app.launch_uris_as_manager.assert_called_once_with([url], None, 7)
    app.launch_uris_as_manager.reset_mock()

    for invalid in ("file:///tmp/test", "https://me:secret@example.test", "https://example.test:bad/",
                    "https://example.test/a\nb", ""):
        assert controls.desktop_control({**args, "url": invalid})["error"] == "ToolInputError"
    assert controls.desktop_control({**args, "url": url, "path": "/tmp/test"})["error"] == "ToolInputError"
    app.supports_uris.return_value = False
    assert controls.desktop_control({**args, "url": url})["error"] == "application_does_not_open_urls"
    app.launch_uris_as_manager.assert_not_called()


def test_application_launch_with_no_app_uses_registered_default(monkeypatch):
    app = Mock()
    app.get_is_hidden.return_value = False
    app.get_id.return_value = "org.example.Default.desktop"
    app.get_display_name.return_value = "Default App"
    app.get_boolean.return_value = False
    app.supports_uris.return_value = True
    registry = Mock()
    registry.AppInfo.get_default_for_uri_scheme.return_value = app
    registry.AppInfo.get_default_for_type.return_value = app
    registry.DesktopAppInfo.new.return_value = app
    glib = SimpleNamespace(SpawnFlags=SimpleNamespace(SEARCH_PATH=1, STDOUT_TO_DEV_NULL=2, STDERR_TO_DEV_NULL=4))
    monkeypatch.setattr(controls, "_run", lambda _python, _helper, *args, **_: json.dumps(
        desktop_applications.applications(registry, glib, *args)))

    url = "http://localhost:8888/example"
    endpoint = controls.desktop_control({"action": "application_open", "url": url})
    assert endpoint["selected_desktop_default"] and endpoint["application"] == app.get_id()
    registry.AppInfo.get_default_for_uri_scheme.assert_called_once_with("http")
    app.launch_uris_as_manager.assert_called_once_with([url], None, 7)

    assert controls.desktop_control({"action": "application_open", "mime_type": "text/plain"})["selected_desktop_default"]
    registry.AppInfo.get_default_for_type.assert_called_once_with("text/plain", False)

    registry.AppInfo.get_default_for_uri_scheme.return_value = None
    assert controls.desktop_control({"action": "application_open", "url": url})["error"] == "default_application_unavailable"
    assert controls.desktop_control({"action": "application_open", "url": "file:///tmp/example"})["error"] == "ToolInputError"


def test_focused_modal_bounds_work_without_a_window_list_entry(monkeypatch):
    run = Mock()
    monkeypatch.setattr(desktop_windows, "focused_window", lambda _run: ("0x00000019", (120, 40, 760, 300)))
    assert desktop_windows.window_bounds(run, "0x19") == (120, 40, 640, 260)
    run.assert_not_called()


def test_media_selects_the_playing_player_and_observes_the_next_track(monkeypatch):
    spotify = controls.MEDIA + ".spotify"
    other = controls.MEDIA + ".browser.instance-9"
    monkeypatch.setattr(controls, "_run", Mock(return_value=f"{spotify} 1 spotify\n{other} 2 browser"))
    calls = Mock()
    monkeypatch.setattr(controls, "_bus", calls)

    def read(service, path, interface, key):
        if key == "Identity":
            return "Spotify" if service == spotify else "Browser"
        if key == "PlaybackStatus":
            return "Playing" if service == spotify else "Paused"
        if key == "Metadata":
            name = "New title" if calls.called else "Previous title"
            return {"xesam:title": {"data": name}, "mpris:trackid": {"data": name}}
        return True

    monkeypatch.setattr(controls, "_property", read)
    result = controls.desktop_control({"action": "media_next"})
    assert result["effect_verified"] is True
    assert (result["player"], result["previous_title"], result["title"]) == ("Spotify", "Previous title", "New title")
    calls.assert_called_once_with("call", spotify, controls.MEDIA_PATH, controls.PLAYER, "Next")


def test_media_does_not_choose_between_two_playing_apps(monkeypatch):
    monkeypatch.setattr(controls, "_run", Mock(return_value=f"{controls.MEDIA}.a\n{controls.MEDIA}.b"))
    monkeypatch.setattr(controls, "_property", lambda *args: {
        "Identity": "Player", "Metadata": {}, "PlaybackStatus": "Playing",
    }[args[-1]])
    call = Mock()
    monkeypatch.setattr(controls, "_bus", call)
    receipt = controls.desktop_control({"action": "media_pause"})
    assert receipt["error"] == "media_player_ambiguous" and len(receipt["players"]) == 2
    call.assert_not_called()


def test_media_stop_verifies_a_player_that_enters_paused(monkeypatch):
    service = controls.MEDIA + ".media_app"
    monkeypatch.setattr(controls, "_run", Mock(return_value=service))
    send = Mock()
    monkeypatch.setattr(controls, "_bus", send)
    monkeypatch.setattr(controls, "_property", lambda *args: {
        "Identity": "Media App", "PlaybackStatus": "Paused" if send.called else "Playing", "CanControl": True,
        "Metadata": {"xesam:artist": {"data": "Solo Artist"}},
    }[args[-1]])
    result = controls.desktop_control({"action": "media_stop"})
    assert result["effect_verified"] and result["playback"] == "Paused"
    assert result["artists"] == ["Solo Artist"]


def test_media_shuffle_reads_back_the_requested_state(monkeypatch):
    service = controls.MEDIA + ".media_app"
    monkeypatch.setattr(controls, "_run", Mock(return_value=service))
    send = Mock()
    monkeypatch.setattr(controls, "_bus", send)
    monkeypatch.setattr(controls, "_property", lambda *args: {
        "Identity": "Media App", "PlaybackStatus": "Playing", "CanControl": True, "Shuffle": send.called,
        "Metadata": {"xesam:album": {"data": "Collection"}},
    }[args[-1]])
    result = controls.desktop_control({"action": "media_shuffle", "enabled": True})
    assert result["effect_verified"] and result["shuffle"] and result["album"] == "Collection"
    send.assert_called_once_with("set-property", service, controls.MEDIA_PATH, controls.PLAYER, "Shuffle", "b", "true")


def test_catalog_link_opens_through_the_selected_players_matching_scheme(monkeypatch):
    send = Mock(side_effect=[controls.MEDIA + ".jukebox", ""])
    monkeypatch.setattr(controls, "_run", send)
    monkeypatch.setattr(controls, "_property", lambda *args: {
        "Identity": "Jukebox", "Metadata": {}, "PlaybackStatus": "Paused", "SupportedUriSchemes": ["jukebox"],
    }[args[-1]])
    result = controls.desktop_control({"action": "media_open_link", "player": "Jukebox",
                                       "url": "https://catalog.jukebox.example/collection/abc123"})
    assert result["launch_requested"]
    send.assert_called_with("gio", "open", "jukebox:collection:abc123")


def test_short_audio_file_uses_the_current_sink_and_fails_on_playback_error(monkeypatch, tmp_path):
    source = tmp_path / "clip.wav"
    source.touch()
    metadata = json.dumps({"streams": [{"codec_name": "pcm_s16le", "channels": 1, "sample_rate": "16000"}],
                           "format": {"duration": "1.25"}})
    send = Mock(side_effect=[metadata, "speaker", "", metadata, "speaker", controls.DesktopControlError("Playback failed")])
    monkeypatch.setattr(controls, "_run", send)
    request = {"action": "audio_play", "path": str(source)}

    result = controls.desktop_control(request)
    assert result["effect_verified"] and result["duration_seconds"] == 1.25
    assert send.call_args.args == ("paplay", "--client-name=Phosphor audio file", "--device", "speaker", "--volume=65536", str(source))
    assert controls.desktop_control(request)["ok"] is False


def test_desktop_tool_does_not_offer_or_dispatch_audio_generation():
    actions = controls.DESKTOP_CONTROL_TOOL["function"]["parameters"]["properties"]["action"]["enum"]
    assert "audio_generate" not in actions
    assert controls.desktop_control({"action": "audio_generate"})["error"] == "ToolInputError"


def test_keyboard_brightness_uses_the_exposed_device(monkeypatch, tmp_path):
    hardware = tmp_path / "kbd_backlight"
    hardware.mkdir()
    brightness = hardware / "brightness"
    brightness.write_text("1")
    monkeypatch.setattr(controls, "_keyboard_devices", lambda: {"kbd_backlight": (hardware, 3)})
    monkeypatch.setattr(controls.shutil, "which", lambda _: None)
    result = controls.desktop_control({"action": "keyboard_brightness_up"})
    assert result["effect_verified"] and result["hardware_level"] == 2
    assert brightness.read_text() == "2"


def test_brightness_changes_through_the_session_service(monkeypatch):
    monkeypatch.setattr(controls, "_property", Mock(side_effect=[65, 60]))
    send = Mock()
    monkeypatch.setattr(controls, "_bus", send)
    assert controls.desktop_control({"action": "brightness_down"})["effect_verified"] is True
    send.assert_called_once_with("set-property", controls.POWER, controls.POWER_PATH, controls.SCREEN,
                                 "Brightness", "i", "60")


def test_xf86_media_next_dispatches_to_desktop_control(monkeypatch):
    media = Mock(return_value={"ok": True, "effect_verified": True})
    monkeypatch.setattr(computer, "desktop_control", media)
    computer.Desktop().key("XF86AudioNext")
    media.assert_called_once_with({"action": "media_next"})


def test_wayland_f12_and_shortcuts_use_linux_keyboard_events(monkeypatch):
    send = Mock()
    monkeypatch.setattr(computer, "_run", send)
    monkeypatch.setattr(computer, "_wayland", lambda: True)
    monkeypatch.setenv("YDOTOOL_SOCKET", "/run/user/1000/ydotool.sock")
    computer.Desktop().key("F12 ctrl+l")
    assert [call.args for call in send.call_args_list] == [
        ("ydotool", "key", "88:1", "88:0"), ("ydotool", "key", "29:1", "38:1", "38:0", "29:0"),
    ]
