from unittest.mock import Mock

from sophon_harness import computer, desktop_controls as controls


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
