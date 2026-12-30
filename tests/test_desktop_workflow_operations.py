import hashlib
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sophon_harness import desktop_windows, focused_text
from sophon_harness.tools import PortalTools


def test_window_quadrant_is_verified_on_the_windows_monitor(monkeypatch):
    monkeypatch.setattr(desktop_windows.time, "sleep", lambda _: None)
    bounds = (2100, 100, 1000, 750)

    def run(*command):
        nonlocal bounds
        if command == ("wmctrl", "-lx"):
            return "0x1234 0 app.Editor host Report"
        if command[0] == "xwininfo":
            return "\n".join(f"{field}: {value}" for field, value in zip(
                ("Absolute upper-left X", "Absolute upper-left Y", "Width", "Height"), bounds,
            ))
        if command[0] == "xrandr":
            return "0: +DP-1 1920/300x1080/170+0+0\n1: +DP-2 2560/600x1440/340+1920+0"
        if command[-2] == "-e":
            bounds = tuple(map(int, command[-1].split(",")[1:]))
        return ""

    receipt = desktop_windows.manage_window("window_place", "Editor", "bottom_right", run)
    assert receipt["effect_verified"] and receipt["bounds"] == (3200, 720, 1280, 720)


def test_exact_editor_selection_is_verified(monkeypatch):
    accessible = Mock()
    accessible.get_text.side_effect = TypeError("The accessible method takes no offsets")
    text_interface = Mock()
    atspi = SimpleNamespace(Text=text_interface)
    content = "One: queued\nTwo: queued"
    text_interface.get_character_count.return_value = len(content)
    text_interface.get_text.return_value = content
    text_interface.get_n_selections.return_value = 0
    text_interface.get_selection.return_value = SimpleNamespace(start_offset=0, end_offset=11)
    monkeypatch.setattr(focused_text, "editor", lambda _: (Mock(get_name=lambda: "Editor"), Mock(), accessible, True))
    assert focused_text.inspect(atspi, None)["text"] == content
    with pytest.raises(RuntimeError, match="exact passage"):
        focused_text.inspect(atspi, "queued")
    text_interface.add_selection.assert_not_called()
    assert focused_text.inspect(atspi, "One: queued")["end"] == 11
    text_interface.add_selection.assert_called_once_with(accessible, 0, 11)
    text_interface.set_selection.assert_not_called()

    text_interface.get_n_selections.return_value = 1
    assert focused_text.inspect(atspi, "One: queued")["end"] == 11
    text_interface.set_selection.assert_called_once_with(accessible, 0, 0, 11)
    accessible.get_text.assert_not_called()


def test_workspace_copy_and_checksum_use_verified_file_bytes(tmp_path):
    source = tmp_path / "original with spaces.bin"
    destination = tmp_path / "copy with spaces.bin"
    content = b"original\x00\x01"
    source.write_bytes(content)
    tools = PortalTools.__new__(PortalTools)

    def adapter(name, arguments):
        assert name == "shell"
        result = subprocess.run(["bash", "-c", arguments["command"]], cwd=tmp_path, text=True, capture_output=True)
        return {"stdout": result.stdout, "stderr": result.stderr, "exit_code": result.returncode}

    tools._adapter_result = adapter
    request = {"action": "copy", "path": source.name, "destination": destination.name}
    receipt = tools._workspace_operation(request)
    assert receipt["effect_verified"] and destination.read_bytes() == content
    assert receipt["sha256"] == hashlib.sha256(content).hexdigest()
    assert tools._workspace_operation(request)["effect_verified"]
    assert tools._workspace_operation({"action": "checksum", "path": destination.name,
                                       "expected_sha256": receipt["sha256"]})["effect_verified"]
    destination.write_text("different content")
    assert not tools._workspace_operation(request)["ok"]
    assert destination.read_text() == "different content"
