import subprocess
from pathlib import Path

import pytest
from PIL import Image

from sophon_harness import computer, desktop_capture


@pytest.mark.parametrize(("desktop", "first"), [("ubuntu:GNOME", "gnome-screenshot"), ("KDE", "spectacle"),
                                               ("sway", "grim")])
def test_wayland_prefers_the_desktop_capture_backend(monkeypatch, tmp_path, desktop, first):
    def run(command, *, env, **_):
        assert command[0] == first
        assert "DISPLAY" not in env
        assert env["WAYLAND_DISPLAY"] == "wayland-1"
        Image.new("RGB", (20, 12), (5, 6, 7)).save(command[-1])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(desktop_capture.shutil, "which", lambda name, **_: name)
    monkeypatch.setattr(desktop_capture.subprocess, "run", run)
    image = desktop_capture.capture({"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-1",
                                     "XDG_CURRENT_DESKTOP": desktop}, tmp_path)
    assert image.size == (20, 12)
    assert list(tmp_path.iterdir()) == []


def test_wayland_never_uses_the_xwayland_root_when_helpers_fail(monkeypatch, tmp_path):
    calls = []

    def run(command, **_):
        calls.append(command[0])
        if command[0] == "gnome-screenshot":
            Image.new("RGB", (20, 12)).save(command[-1])
            return subprocess.CompletedProcess(command, 0, "", "")
        return subprocess.CompletedProcess(command, 1, "", "unavailable")

    monkeypatch.setattr(desktop_capture.shutil, "which", lambda name, **_: name)
    monkeypatch.setattr(desktop_capture.subprocess, "run", run)
    with pytest.raises(desktop_capture.ScreenshotError, match="Wayland.*blank frame.*desktop portal: unavailable"):
        desktop_capture.capture({"DISPLAY": ":0", "XDG_SESSION_TYPE": "wayland",
                                 "XDG_CURRENT_DESKTOP": "GNOME"}, tmp_path)
    assert calls == ["gnome-screenshot", "grim", "/usr/bin/python3"]


def test_missing_wayland_helper_uses_the_portal(monkeypatch, tmp_path):
    def run(command, **_):
        assert command[0] == "/usr/bin/python3"
        assert Path(command[1]).name == "screenshot_portal.py"
        Image.new("RGB", (20, 12), "red").save(command[-1])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(desktop_capture.shutil, "which",
                        lambda name, **_: name if name == "/usr/bin/python3" else None)
    monkeypatch.setattr(desktop_capture.subprocess, "run", run)
    assert desktop_capture.capture({"WAYLAND_DISPLAY": "wayland-0"}, tmp_path).getpixel((0, 0)) == (255, 0, 0)


def test_an_explicit_x_display_uses_x11_even_inside_wayland(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("PHOSPHOR_COMPUTER_DISPLAY", ":99")
    monkeypatch.setenv("PHOSPHOR_COMPUTER_XAUTHORITY", "/test/xauth")
    calls = []

    def run(command, *, env, **_):
        calls.append(command[0])
        assert env["DISPLAY"] == ":99"
        assert env["XAUTHORITY"] == "/test/xauth"
        assert "WAYLAND_DISPLAY" not in env
        color = "black" if command[0] == "scrot" else "white"
        Image.new("RGB", (20, 12), color).save(command[-1])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(desktop_capture.shutil, "which", lambda name, **_: name)
    monkeypatch.setattr(desktop_capture.subprocess, "run", run)
    assert desktop_capture.capture(computer._display_env(), tmp_path).getpixel((0, 0)) == (255, 255, 255)
    assert calls == ["scrot", "import"]


def test_capture_failure_keeps_completed_input_and_does_not_repeat_capture(monkeypatch):
    desktop = computer.Desktop()
    actions = []
    captures = []

    def fail():
        captures.append(None)
        raise desktop_capture.ScreenshotError("Wayland screenshot request was denied")

    monkeypatch.setattr(computer, "_desktop", desktop)
    monkeypatch.setattr(computer, "_diagnostics", lambda *_: [])
    monkeypatch.setattr(computer, "display_available", lambda: True)
    monkeypatch.setattr(desktop, "_capture", fail)
    monkeypatch.setattr(desktop, "key", lambda keys, **_: actions.append(keys))
    monkeypatch.setattr(computer, "SETTLE_S", 0)
    result = computer.run_computer({"action": "key", "text": "ctrl+k"})
    assert result["error"] == "computer_capture_failed"
    assert result["completed_steps"] == [{"action": "key"}]
    assert "screenshot" not in result
    assert actions == ["ctrl+k"]
    assert len(captures) == 1


def test_find_text_returns_the_same_frame_that_was_read(monkeypatch, tmp_path):
    desktop = computer.Desktop()
    image = Image.new("RGB", (20, 12), "red")
    captures = []

    def capture():
        captures.append(image)
        return image

    def ocr(frame):
        assert frame is image
        return [[("Search", 1, 2, 10, 6)]]

    monkeypatch.setenv("PHOSPHOR_SCREENSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(computer, "_desktop", desktop)
    monkeypatch.setattr(computer, "display_available", lambda: True)
    monkeypatch.setattr(desktop, "_capture", capture)
    monkeypatch.setattr(desktop, "_pointer", lambda: None)
    monkeypatch.setattr(computer.screen_text, "ocr_lines", ocr)
    result = computer.run_computer({"action": "find_text", "text": "Search"})
    assert result["ok"] and result["match_count"] == 1
    with Image.open(result["screenshot"]["path"]) as shot:
        assert shot.tobytes() == image.tobytes()
    assert captures == [image]
