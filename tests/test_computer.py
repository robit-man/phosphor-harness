import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import pytest

from sophon_harness import computer


def tool_message(data):
    return {"role": "tool", "tool_call_id": "c1", "name": "computer",
            "content": json.dumps({"status": "ok", "data": data})}


def test_newest_screenshot_only_from_current_turn_and_screenshot_folder():
    with TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"PHOSPHOR_SCREENSHOT_DIR": directory}):
        old, new = Path(directory, "a.png"), Path(directory, "b.png")
        old.write_bytes(b"x"); new.write_bytes(b"x")
        outside = Path(directory).parent / "outside-screenshot.png"
        messages = [
            {"role": "user", "content": "earlier"}, tool_message({"screenshot": {"path": str(old)}}),
            {"role": "user", "content": "now"}, tool_message({"screenshot": {"path": str(old)}}),
            {"role": "assistant", "content": ""}, tool_message({"screenshot": {"path": str(new)}}),
        ]
        assert computer.newest_screenshot(messages, 2) == (5, new.resolve())
        assert computer.newest_screenshot(messages[:3], 2) is None
        assert computer.newest_screenshot([messages[2], tool_message({"screenshot": {"path": str(outside)}})], 0) is None


def test_grid_regions_subdivide_exactly():
    desktop = computer.Desktop()
    desktop.screen = (900, 600)
    assert desktop.region([], 3) == (0, 0, 900, 600)
    assert desktop.region([5], 3) == (300, 200, 600, 400)
    assert desktop.region([5, 9], 3) == pytest.approx((500, 1000 / 3, 600, 400))
    assert desktop.region([4], 2) == (450, 300, 900, 600)


def test_scoped_input_stops_when_foreground_application_changes(monkeypatch):
    monkeypatch.setattr(computer, "display_available", lambda: True)
    monkeypatch.setattr(computer, "_desktop", None)
    monkeypatch.setattr(computer.Desktop, "screenshot", lambda *_args, **_kwargs: {"path": "p"})
    monkeypatch.setattr(computer, "_focused_text", mock.Mock(side_effect=[
        {"application": "Editor", "title": "Document"}, {"application": "Browser", "title": "New tab"},
    ]))
    execute = mock.Mock(return_value=None)
    monkeypatch.setattr(computer, "_execute", execute)

    result = computer.run_computer({"action": "key", "application": "Editor", "text": "Tab", "steps": [
        {"action": "type", "text": "Notes"},
    ]})
    assert result["ok"] is False
    assert result["cause"] == "foreground_application_mismatch"
    assert result["completed_steps"] == [{"action": "key"}]
    execute.assert_called_once()


def test_open_file_can_show_a_known_folder_in_the_default_file_manager(monkeypatch, tmp_path):
    run = mock.Mock()
    monkeypatch.setattr(computer, "_run", run)
    computer.Desktop().open_file(str(tmp_path))
    run.assert_called_once_with("gio", "open", tmp_path.as_uri())


def test_window_scoped_grid_and_click_share_the_same_coordinates(monkeypatch):
    desktop = computer.Desktop()
    desktop.screen = (1200, 900)
    bounds = mock.Mock(return_value=(600, 450, 600, 450))
    monkeypatch.setattr(computer, "window_bounds", bounds)

    assert desktop.region([2], 2, window="0x22") == (900, 450, 1200, 675)
    assert desktop.target({"cells": [2], "window": "0x22"}, 2) == (1050, 562)
    assert bounds.call_args.args[1] == "0x22"


def test_grid_defaults_to_the_focused_window_and_keeps_its_click_scope(monkeypatch, tmp_path):
    from PIL import Image

    desktop = computer.Desktop()
    monkeypatch.setenv("DISPLAY", ":55")
    monkeypatch.setenv("PHOSPHOR_SCREENSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(desktop, "_capture", lambda: Image.new("RGB", (1200, 900)))
    monkeypatch.setattr(computer, "focused_window", lambda *_: ("0x22", (600, 450, 1200, 900)))
    monkeypatch.setattr(computer, "window_bounds", lambda *_: (600, 450, 600, 450))

    assert desktop.grid([], 2)["window"] == "0x22"
    assert desktop.target({"cells": [2]}, 2) == (1050, 562)
    assert "window" not in desktop.grid([], 2, space="screen")
    assert desktop.target({"cells": [2]}, 2) == (900, 225)


def test_window_preview_coordinates_reproject_and_clamp(monkeypatch):
    desktop = computer.Desktop()
    desktop.screen = (3840, 2160)
    desktop.preview_window = "0x22"
    monkeypatch.setattr(computer, "window_bounds", lambda *_: (1920, 1080, 1920, 1080))

    assert desktop.target({"x": 120, "y": 90, "space": "window", "window": "0x22"}, 3) == (2160, 1260)
    assert desktop.target({"x": 120, "y": 90}, 3) == (2160, 1260)
    assert desktop.target({"x": 120, "y": 90, "space": "screen"}, 3) == (120, 90)
    with pytest.raises(computer.ComputerError, match="outside"):
        desktop.target({"x": 960, "y": 90, "space": "window", "window": "0x22"}, 3)


def test_color_regions_find_round_controls_and_ignore_bands(tmp_path):
    from PIL import Image, ImageDraw

    path = tmp_path / "screen.png"
    frame = Image.new("RGB", (160, 100))
    paint = ImageDraw.Draw(frame)
    paint.ellipse((20, 10, 44, 34), fill="#325edb")
    paint.rectangle((10, 65, 105, 80), fill="#325edb")
    frame.save(path)

    regions = computer.color_regions(path, "blue", "round")

    assert [(region["x"], region["y"]) for region in regions] == [(32, 22)]
    assert [(region["x"], region["y"], region["color"]) for region in computer.distinctive_controls(frame)] == [
        (32, 22, "blue"),
    ]


def test_steps_are_validated_before_input_runs(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOSPHOR_SCREENSHOT_DIR", str(tmp_path / "screens"))
    with mock.patch.object(computer, "display_available", return_value=True), \
            mock.patch.object(computer, "_execute") as execute, \
            mock.patch.object(computer.Desktop, "screenshot", return_value={"path": "p"}):
        failed = computer.run_computer({"action": "key", "text": "ctrl+l", "steps": [{"action": "launch"}]})
        assert failed["ok"] is False and failed["failed_step"] == 2
        done = computer.run_computer({"action": "key", "text": "ctrl+l", "steps": [
            {"action": "type", "text": "example.com"}, {"action": "key", "text": "Return"}]})
        assert done["ok"] and [step["action"] for step in done["completed_steps"]] == ["key", "type", "key"]
        assert execute.call_count == 4


def test_action_only_wrapper_dispatches_the_model_supplied_keyboard_step(monkeypatch):
    monkeypatch.setattr(computer, "display_available", lambda: True)
    step = {"action": "key", "text": "Ctrl+S"}
    with mock.patch.object(computer, "_execute", return_value=None) as execute, \
            mock.patch.object(computer.Desktop, "screenshot", return_value={"path": "p"}):
        assert computer.run_computer({"action": "key", "steps": [step]})["ok"]
        execute.assert_called_once_with(computer._desktop, step)


def test_mutter_restores_num_lock_after_numeric_keypad_shortcut():
    from sophon_harness.mutter_input import Session

    session = object.__new__(Session)
    session.xkb = mock.Mock()
    symbols = {b"Num_Lock": 69, b"KP_8": 72, b"Super_L": 125}
    session.xkb.xkb_keysym_from_name.side_effect = lambda name, _flags: symbols[name]
    session.num_lock = mock.Mock(return_value=False)
    session.press = mock.Mock(side_effect=[None, RuntimeError("input failed"), None])

    with pytest.raises(RuntimeError, match="input failed"):
        session.keys([["super", "KP_8"]], hold_s=None)

    assert session.press.call_args_list == [mock.call([69], physical=True), mock.call([125, 72], None, physical=True),
                                           mock.call([69], physical=True)]


def test_computer_is_offered_with_a_display():
    from sophon_harness import tools

    assert tools.COMPUTER_TOOL["function"]["name"] == "computer"
    with mock.patch.dict(os.environ, {"DISPLAY": ":9"}):
        assert computer.display_available()


def test_close_matches_tolerate_misreads_but_never_other_numbers():
    desktop = computer.Desktop()
    desktop.screen, desktop.scale = (1000, 800), 1.0
    line = [("Page", 0, 10, 40, 20), ("1", 45, 10, 10, 20), ("|", 60, 10, 4, 20), ("Pagg", 70, 10, 40, 20),
            ("3", 115, 10, 10, 20)]
    from sophon_harness.screen_text import close_matches

    found = close_matches(desktop, [line], "page 3")
    assert [match["text"] for match in found] == ["Pagg 3"]
    assert found[0]["approximate"] is True and found[0]["x"] == 98


def test_find_text_returns_points_in_screenshot_pixels():
    from PIL import Image

    desktop = computer.Desktop()
    lines = [[("Harbor", 400, 600, 120, 40), ("Lights", 530, 600, 110, 40)], [("Other", 10, 10, 50, 20)]]
    with mock.patch.object(computer.Desktop, "_capture", return_value=Image.new("RGB", (2560, 1440))), \
            mock.patch("sophon_harness.screen_text.ocr_lines", return_value=lines):
        matches, total = desktop.find_text("harbor lights")
    assert total == 1 and desktop.scale == 0.5
    assert matches == [{"text": "Harbor Lights", "x": 260, "y": 310, "box": [200, 300, 320, 320]}]


def test_obvious_argument_spellings_are_accepted():
    assert computer.normalized({"action": "type", "text": 98101})["text"] == "98101"
    assert computer.normalized({"action": "type", "text": 4.0})["text"] == "4"
    assert computer.normalized({"action": "key", "text": ["ctrl", "l"]})["text"] == "ctrl l"
    assert computer.normalized({"action": "type", "text": ["98", 101]})["text"] == "98101"
    step = computer.normalized({"action": "left_click", "x": "640", "y": 360.6, "cells": ["5", 3], "seconds": "1.5"})
    assert (step["x"], step["y"], step["cells"], step["seconds"]) == (640, 361, [5, 3], 1.5)


def test_click_text_requires_a_unique_exact_observation():
    desktop = mock.Mock()
    desktop.find_click_label.return_value = ([{"text": "Advanced", "x": 42, "y": 64}], 1)
    desktop.to_screen.return_value = (84, 128)
    assert computer._execute(desktop, {"action": "click_text", "text": "Advanced"}) == (84, 128)
    desktop.to_screen.assert_called_once_with(42, 64)
    desktop.click.assert_called_once_with("1", 1)
    desktop.click.reset_mock()
    desktop.find_click_label.return_value = ([{"text": "Advanced", "x": 42, "y": 64}], 2)
    with pytest.raises(computer.ComputerError, match="exactly one"):
        computer._execute(desktop, {"action": "click_text", "text": "Advanced"})
    desktop.click.assert_not_called()


def test_click_label_uses_focused_accessibility_coordinates(monkeypatch):
    desktop = computer.Desktop()
    desktop.screen = (1920, 1080)
    desktop.scale = 0.5
    fallback = mock.Mock(return_value=([], 0))
    monkeypatch.setattr(desktop, "find_text", fallback)
    monkeypatch.setattr(computer, "_focused_text", lambda *_args, **_kwargs: [{"text": "Open", "x": 1600, "y": 600}])

    assert desktop.find_click_label("Open") == ([{"text": "Open", "x": 800, "y": 300}], 1)
    fallback.assert_not_called()
    assert desktop.find_click_label("Open", space="screen") == ([], 0)
    fallback.assert_called_once_with("Open", window=None)


def test_click_text_handles_ocr_word_breaks(monkeypatch):
    from PIL import Image

    desktop = computer.Desktop()
    desktop._capture = mock.Mock(return_value=Image.new("RGB", (900, 600)))
    desktop.move = mock.Mock()
    desktop.click = mock.Mock()
    lines = [[("Icon", 10, 20, 20, 12), ("Choosea", 40, 20, 50, 12), ("document", 94, 20, 60, 12)]]
    monkeypatch.setattr(computer.screen_text, "ocr_lines", lambda _: lines)
    assert computer._execute(desktop, {"action": "click_text", "text": "Choose a document"}) == (97, 26)
    desktop.click.assert_called_once_with("1", 1)


def test_click_text_confirms_an_approximate_label_with_a_local_second_pass(monkeypatch):
    from PIL import Image

    desktop = computer.Desktop()
    desktop._capture = mock.Mock(return_value=Image.new("RGB", (900, 600)))
    desktop.move = mock.Mock()
    desktop.click = mock.Mock()
    first = [[("Pagg", 100, 100, 40, 12), ("3", 146, 100, 8, 12)]]
    refined = [[("Page", 96, 24, 80, 24), ("3", 188, 24, 16, 24)]]
    recognize = mock.Mock(side_effect=[first, refined])
    monkeypatch.setattr(computer.screen_text, "ocr_lines", recognize)

    assert computer._execute(desktop, {"action": "click_text", "text": "Page 3"}) == (127, 106)
    assert recognize.call_args.args[0].size == (300, 72)
    desktop.click.assert_called_once_with("1", 1)


def test_focused_window_text_is_retained_when_other_windows_fill_the_receipt(monkeypatch):
    desktop = computer.Desktop()
    lines = [[("Different application", 12, index * 12, 250, 12)] for index in range(1, 10)]
    lines.append([("Focused result", 300, 200, 120, 16)])
    monkeypatch.setattr(computer.screen_text, "ocr_lines", lambda _: lines)

    summary = computer.screen_text.visible_text(desktop, None, limit_chars=50, priority=(290, 180, 440, 250))

    assert summary[0] == "300,208: Focused result"


def test_malformed_arguments_say_what_to_send():
    for bad, words in (({"action": "type", "text": {"a": 1}}, "text must be a string"),
                       ({"action": "left_click", "x": "left", "y": 2}, "x must be a whole number"),
                       ({"action": "grid", "cells": ["top"]}, "cells must be")):
        with pytest.raises(computer.ComputerError, match=words):
            computer.normalized(bad)


def test_a_failed_step_returns_the_screen_and_how_to_recover(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOSPHOR_SCREENSHOT_DIR", str(tmp_path / "screens"))
    with mock.patch.object(computer, "display_available", return_value=True), \
            mock.patch.object(computer.Desktop, "type") as typed, \
            mock.patch.object(computer.Desktop, "screenshot", return_value={"path": "p"}):
        done = computer.run_computer({"action": "type", "text": 98101})
        assert done["ok"] and typed.call_args.args == ("98101",)
        failed = computer.run_computer({"action": "left_click", "x": "left", "y": 2})
        assert failed["ok"] is False and failed["screenshot"] == {"path": "p"} and "Nothing after" in failed["next"]
        [logged] = computer.run_computer({"action": "diagnostics"})["recent_failures"]
        assert logged["failure_id"] == failed["failure_id"]
        assert logged["failed_action"] == "left_click" and logged["cause"] == "invalid_action"
        assert "message" not in logged and "screenshot" not in logged


def test_wayland_shortcuts_and_pointer_use_the_native_session(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "ubuntu:GNOME")
    monkeypatch.delenv("PHOSPHOR_COMPUTER_DISPLAY", raising=False)
    monkeypatch.delenv("YDOTOOL_SOCKET", raising=False)
    desktop = computer.Desktop()
    desktop.screen = (1920, 1080)
    with mock.patch.object(desktop, "_mutter") as native:
        desktop.move((564, 274))
        desktop.key("Shift + Tab Control+L Ctrl++")
    assert native.call_args_list == [mock.call("move", 564, 274, 1920, 1080),
                                      mock.call("keys", [["shift", "Tab"], ["ctrl", "l"], ["ctrl", "plus"]], None,
                                                timeout=15)]
    monkeypatch.setenv("PHOSPHOR_COMPUTER_DISPLAY", ":99")
    assert computer.input_backend() == "xdotool"


def test_mutter_geometry_handles_scaled_and_rotated_monitors():
    from sophon_harness.mutter_input import display_bounds

    left, right = ("DP-1", "A", "1", "0"), ("DP-2", "B", "2", "0")
    monitors = [(spec, [("active", 1920, 1080, 60, 1, [1], {"is-current": True})], {}) for spec in (left, right)]
    logical = [(-960, 250, 2.0, 0, False, [left], {}), (0, 0, 1.0, 1, True, [right], {})]
    assert display_bounds(monitors, logical, {"layout-mode": 1}) == (
        (-960, 0, 2040, 1920), [(-960, 250, 960, 540), (0, 0, 1080, 1920)],
    )
