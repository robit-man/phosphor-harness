"""Locate, position, and verify windows registered with an EWMH window manager."""

from __future__ import annotations

from ast import literal_eval
import re
import time

from .computer_errors import ComputerError

QUADRANTS = ("top_left", "top_right", "bottom_left", "bottom_right")
_MONITOR = re.compile(r"(\d+)/\d+x(\d+)/\d+([+-]\d+)([+-]\d+)")
_WINDOW_ID = re.compile(r"0x[0-9a-f]+", re.I)
_TILE_KEYS = {"toggle-tiled-left": "left_half", "toggle-tiled-right": "right_half",
              "tile-left-half": "left_half", "tile-right-half": "right_half",
              "tile-top-half": "top_half", "tile-bottom-half": "bottom_half",
              **{f"tile-{name.replace('_', '')}-quarter": name for name in QUADRANTS}}


def _tiling_shortcuts(run):
    shortcuts = {}
    schemas = ["org.gnome.mutter.keybindings"]
    try:
        enabled = run("gnome-extensions", "list", "--enabled")
        if any(name.startswith("tiling-assistant@") for name in enabled.splitlines()):
            schemas.append("org.gnome.shell.extensions.tiling-assistant")
    except ComputerError:
        pass
    for schema in schemas:
        try:
            rows = run("gsettings", "list-recursively", schema).splitlines()
        except ComputerError:
            continue
        for row in rows:
            fields = row.split(None, 2)
            if len(fields) != 3 or fields[1] not in _TILE_KEYS:
                continue
            try:
                accelerators = literal_eval(fields[2].removeprefix("@as "))
            except (ValueError, SyntaxError):
                continue
            chords = []
            for accelerator in accelerators:
                modifiers = re.findall(r"<([^>]+)>", accelerator)
                key = accelerator.rsplit(">", 1)[-1]
                if key:
                    chords.append("+".join([*("Ctrl" if item == "Primary" else item for item in modifiers), key]))
            if chords:
                shortcuts[_TILE_KEYS[fields[1]]] = chords
    return shortcuts


def _windows(run):
    try:
        rows = run("wmctrl", "-lx").splitlines()
    except ComputerError as error:
        raise ComputerError("Window listing needs an X11 or XWayland window manager and wmctrl.") from error
    windows = []
    for row in rows:
        fields = row.split(None, 4)
        if len(fields) == 5 and _WINDOW_ID.fullmatch(fields[0]) and fields[1] != "-1":
            window_id, _, app, _, title = fields
            windows.append({"id": window_id, "app": app, "title": title[:180]})
    return windows


def _bounds(run, window_id):
    text = run("xwininfo", "-id", window_id)
    values = re.findall(r"^\s*(?:Absolute upper-left [XY]|Width|Height):\s+(-?\d+)", text, re.M)
    if len(values) != 4:
        raise ComputerError("The window manager did not report the window geometry.")
    return tuple(map(int, values))


def _quadrant(monitors, bounds, quadrant):
    if not monitors:
        raise ComputerError("The active monitor geometry is unavailable.")
    x, y, width, height = bounds
    cx, cy = x + width // 2, y + height // 2
    left, top, screen_width, screen_height = next(
        (monitor for monitor in monitors if monitor[0] <= cx < monitor[0] + monitor[2]
         and monitor[1] <= cy < monitor[1] + monitor[3]), monitors[0],
    )
    half_width, half_height = screen_width // 2, screen_height // 2
    if quadrant.endswith("right"):
        left += half_width
        half_width = screen_width - half_width
    if quadrant.startswith("bottom"):
        top += half_height
        half_height = screen_height - half_height
    return left, top, half_width, half_height


def _monitors(run):
    return [(int(x), int(y), int(w), int(h))
            for w, h, x, y in _MONITOR.findall(run("xrandr", "--listactivemonitors"))]


def _matching_windows(run, query):
    windows = _windows(run)
    if query:
        name = query.casefold()
        exact = [window for window in windows
                 if name in {window["id"].casefold(), window["app"].casefold(), *window["app"].casefold().split(".")}]
        windows = exact or [window for window in windows if name in window["title"].casefold()]
    return windows


def window_bounds(run, query):
    if _WINDOW_ID.fullmatch(query or ""):
        active = focused_window(run)
        if active and int(active[0], 16) == int(query, 16):
            left, top, right, bottom = active[1]
            return left, top, right - left, bottom - top
    windows = _matching_windows(run, query)
    if len(windows) != 1:
        raise ComputerError("Select one visible window using its ID from window_status.")
    return _bounds(run, windows[0]["id"])


def focused_window(run):
    try:
        active = run("xprop", "-root", "_NET_ACTIVE_WINDOW").split()[-1]
        if _WINDOW_ID.fullmatch(active) and int(active, 16):
            x, y, width, height = _bounds(run, active)
            return f"0x{int(active, 16):08x}", (x, y, x + width, y + height)
    except (ComputerError, IndexError):
        pass
    return None


def manage_window(action, query, quadrant, run):
    windows = _matching_windows(run, query)
    if action == "window_status":
        shown = windows[:16]
        try:
            monitors = _monitors(run)
        except ComputerError:
            monitors = []
        for window in shown:
            try:
                bounds = _bounds(run, window["id"])
            except ComputerError:
                continue  # A listed window can close before its geometry is read.
            window["bounds"] = bounds
            if monitors:
                x, y, w, h = bounds
                for name in QUADRANTS:
                    left, top, width, height = _quadrant(monitors, bounds, name)
                    if x >= left - 2 and y >= top - 2 and x + w <= left + width + 2 and y + h <= top + height + 2:
                        window["quadrant"] = name
                        break
        return {"ok": True, "action": action, "windows": shown, "monitors": monitors, "count": len(windows),
                "tiling_shortcuts": _tiling_shortcuts(run)}
    if len(windows) != 1:
        raise ComputerError("Choose one window ID from window_status. Native Wayland windows may require screen controls.")
    window = windows[0]
    if action in {"window_focus", "window_close"}:
        run("wmctrl", "-i", "-a" if action == "window_focus" else "-c", window["id"])
        for _ in range(8):
            time.sleep(0.15)
            if action == "window_focus":
                verified = "_NET_WM_STATE_FOCUSED" in run("xprop", "-id", window["id"], "_NET_WM_STATE")
            else:
                verified = all(candidate["id"] != window["id"] for candidate in _windows(run))
            if verified:
                break
        return {"ok": True, "action": action, "window": window, "effect_verified": verified,
                **({} if verified else {"next": "Check the app for a dialog or confirmation before acting again."})}
    before = _bounds(run, window["id"])
    target = _quadrant(_monitors(run), before, quadrant)
    wa = ("wmctrl", "-i", "-r", window["id"])
    if before != target:
        run(*wa, "-b", "remove,maximized_vert,maximized_horz")
        run(*wa, "-b", "remove,fullscreen")
        time.sleep(0.3)
        run(*wa, "-e", "0," + ",".join(str(value) for value in target))
    for _ in range(8):
        after = _bounds(run, window["id"])
        verified = all(abs(actual - expected) <= 2 for actual, expected in zip(after, target))
        if verified:
            break
        time.sleep(0.15)
    return {"ok": True, "action": action, "window": window, "quadrant": quadrant, "previous_bounds": before,
            "bounds": after, "requested_bounds": target, "effect_verified": verified,
            **({} if verified else {"next": "The compositor applied different bounds. Inspect the window before claiming placement."})}
