"""Literal desktop control: screenshots, pointer and keyboard, executed exactly as requested.

Every action returns a fresh screenshot, which the backplane attaches to the model's context as an
image. Coordinates are pixels of the latest screenshot view. For small targets the model can zoom
with ``grid``: the screen (or a cell) is split into numbered cells, the chosen cell is cropped and
enlarged, and a click can then name the cell path instead of guessing coordinates.
"""

from __future__ import annotations

import json
import os
import re
import select
import shutil
import subprocess
import time
from pathlib import Path
from threading import Lock
from uuid import uuid4

from . import desktop_capture, screen_text
from .computer_errors import ComputerError
from .desktop_controls import desktop_control
from .desktop_windows import focused_window, window_bounds

SCREENSHOT_EDGE = 1280
FOCUSED_EDGE = 960
ZOOM_EDGE = 1024
KEEP_SCREENSHOTS = 40
SETTLE_S = 0.35
_ACTIONS = (
    "screenshot", "grid", "mouse_move", "click", "left_click", "right_click", "middle_click", "double_click",
    "triple_click", "left_click_drag", "left_mouse_down", "left_mouse_up", "type", "key", "hold_key",
    "scroll", "wait", "cursor_position", "find_text", "click_text", "open_file", "diagnostics",
    "read_focused_text", "select_text", "locate_control",
)
INPUT_ACTIONS = frozenset(_ACTIONS) - {"screenshot", "grid", "wait", "cursor_position", "find_text", "diagnostics",
                                       "read_focused_text", "locate_control"}
MAX_STEPS = 24
_REQUIRES_ARGUMENT = frozenset({"type", "key", "hold_key", "open_file", "click_text"})
_BUTTONS = {"click": ("1", 1), "left_click": ("1", 1), "right_click": ("3", 1), "middle_click": ("2", 1),
            "double_click": ("1", 2), "triple_click": ("1", 3)}
_SCROLL = {"up": "4", "down": "5", "left": "6", "right": "7"}
_EVDEV_BUTTONS = {"1": 272, "2": 274, "3": 273}
_KEY_ALIASES = {
    "control": "ctrl", "ctl": "ctrl", "esc": "Escape", "enter": "Return", "return": "Return",
    "pageup": "Page_Up", "pagedown": "Page_Down", "pgup": "Page_Up", "pgdn": "Page_Down",
    "backtab": "shift+Tab", "win": "super", "windows": "super", "meta": "super", "del": "Delete",
    "numlock": "Num_Lock",
}
_SYSTEM_KEYS = {
    "xf86audionext": "media_next", "xf86audioprev": "media_previous", "xf86audioplay": "media_toggle",
    "xf86audiopause": "media_pause", "xf86audiostop": "media_stop", "xf86audiomute": "mute_toggle",
    "xf86audioraisevolume": "volume_up", "xf86audiolowervolume": "volume_down",
    "xf86monbrightnessup": "brightness_up", "xf86monbrightnessdown": "brightness_down",
    "xf86kbdbrightnessup": "keyboard_brightness_up", "xf86kbdbrightnessdown": "keyboard_brightness_down",
    "xf86kbdlightonoff": "keyboard_brightness_toggle",
}
_LINUX_KEYS = {
    "escape": 1, "backspace": 14, "tab": 15, "return": 28, "enter": 28, "ctrl": 29, "control": 29,
    "shift": 42, "alt": 56, "space": 57, "caps_lock": 58, "num_lock": 69, "f11": 87, "f12": 88, "home": 102,
    "up": 103, "page_up": 104, "left": 105, "right": 106, "end": 107, "down": 108, "page_down": 109,
    "insert": 110, "delete": 111, "super": 125, "minus": 12, "equal": 13, "bracketleft": 26,
    "bracketright": 27, "semicolon": 39, "apostrophe": 40, "grave": 41, "backslash": 43,
    "comma": 51, "period": 52, "slash": 53,
    **dict(zip((f"kp_{number}" for number in range(10)), (82, 79, 80, 81, 75, 76, 77, 71, 72, 73))),
    **{f"f{number}": 58 + number for number in range(1, 11)},
    **dict(zip("1234567890", range(2, 12))), **dict(zip("qwertyuiop", range(16, 26))),
    **dict(zip("asdfghjkl", range(30, 39))), **dict(zip("zxcvbnm", range(44, 51))),
}
_SHIFTED_KEYS = {"plus": 13, "underscore": 12, "question": 53, "colon": 39, "quotedbl": 40}
_DIAGNOSTICS_LOCK = Lock()

COMPUTER_TOOL = {
    "type": "function",
    "function": {
        "name": "computer",
        "description": (
            "Control this computer's screen directly with the mouse and keyboard, like a person. Every action "
            "returns a new screenshot you can see. x and y are pixels in the latest screenshot view. To hit a "
            "small target precisely, call grid: it numbers cells in the focused window when available (1 is top left, reading "
            "order); call grid again with a longer cells path such as [5, 3] to zoom further, then click with "
            "that cells path instead of x and y. Use space screen when working across the whole desktop. "
            "click_text clicks a unique visible label using the text argument. "
            "A screenshot can show the focused window in detail. Set space to screen for the full desktop view. "
            "find_text reads the screen and returns pixel positions for visible text matches. "
            "locate_control estimates the position of a described visual control such as an icon. "
            "For a distinctive color, pass color and optionally shape to list positions measured directly from the screen. "
            "Pass steps to run several actions in order with one screenshot at the end, e.g. ctrl+l, type a URL, Return, wait. "
            "key takes chords such as Ctrl+L, Shift+Tab, Alt+Left, F1 through F12, Return, Space, and Escape. "
            "Tab and Shift+Tab move focus. Use KP_0 through KP_9 for keypad keys and a space between separate chords. type enters "
            "literal text. read_focused_text reads the active editable surface. select_text selects one exact "
            "passage from it for replacement with type. open_file opens a known absolute local file or folder in its default desktop application. "
            "diagnostics reports recent computer tool failures with their failed actions and recovery guidance."
            " For input in a selected app, pass the focused application name from the screenshot as application. "
            "Pass the focused window ID when available to match the exact window. Inspect the screen after acting."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS),
                           "description": "The action, or the first action when steps follow."},
                "steps": {
                    "type": "array", "maxItems": MAX_STEPS,
                    "description": "Further actions run in order. Each step inherits the outer application unless it supplies its own.",
                    "items": {"type": "object"},
                },
                "x": {"type": "integer", "minimum": 0},
                "y": {"type": "integer", "minimum": 0},
                "to_x": {"type": "integer", "minimum": 0, "description": "Drag end x."},
                "to_y": {"type": "integer", "minimum": 0, "description": "Drag end y."},
                "cells": {
                    "type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 9}, "maxItems": 8,
                    "description": "Cell path in the current grid scope, for grid zoom or as a click target.",
                },
                "divisions": {"type": "integer", "enum": [2, 3],
                              "description": "Cells per side for grid: 2 is quadrants, 3 is a 3 by 3 grid."},
                "text": {"type": "string", "maxLength": 4000,
                         "description": "Text to type, key names, a visible label, or the icon description for locate_control."},
                "path": {"type": "string", "maxLength": 4096,
                         "description": "Absolute path of an existing local file or folder for open_file."},
                "window": {"type": "string", "maxLength": 180,
                           "description": "Window ID from the screenshot or window_status. Scopes text lookup, grid, and window-space coordinates."},
                "application": {"type": "string", "maxLength": 180,
                                "description": "Focused application name from the screenshot. Input requires this app to still be active."},
                "space": {"type": "string", "enum": ["screen", "window"],
                          "description": "Use screen for full-screen x/y, such as find_text matches. The default follows the latest screenshot view."},
                "color": {"type": "string", "maxLength": 32, "description": "CSS color name or hex color for locate_control."},
                "shape": {"type": "string", "enum": ["round"], "description": "Optional round silhouette for locate_control."},
                "direction": {"type": "string", "enum": list(_SCROLL)},
                "amount": {"type": "integer", "minimum": 1, "maximum": 30, "description": "Scroll clicks."},
                "seconds": {"type": "number", "minimum": 0, "maximum": 30, "description": "For wait and hold_key."},
            },
        },
    },
}




def _display_env() -> dict:
    """The session to control: PHOSPHOR_COMPUTER_DISPLAY selects another X display, such as a virtual one."""
    env = dict(os.environ)
    if target := os.environ.get("PHOSPHOR_COMPUTER_DISPLAY"):
        env["DISPLAY"] = target
        env["XDG_SESSION_TYPE"] = "x11"
        env.pop("WAYLAND_DISPLAY", None)
        if authority := os.environ.get("PHOSPHOR_COMPUTER_XAUTHORITY"):
            env["XAUTHORITY"] = authority
        else:
            env.pop("XAUTHORITY", None)
    return env


def display_available() -> bool:
    env = _display_env()
    return bool(env.get("DISPLAY") or desktop_capture.wayland_session(env))


def _state_dir() -> Path:
    root = os.environ.get("PHOSPHOR_SCREENSHOT_DIR") or os.path.join(
        os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
        "phosphor-harness", "state", "screenshots",
    )
    path = Path(root)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def _run(*command, input_text=None, timeout=15):
    env = _display_env()
    if command[0] == "ydotool":
        client = shutil.which("ydotool")
        if not client:
            local_client = Path.home() / ".local/bin/ydotool"
            client = str(local_client) if os.access(local_client, os.X_OK) else None
        if not client:
            raise ComputerError("Wayland input requires GNOME's input service or ydotool 1.0+ and a permitted daemon socket.",
                                cause="input_backend_missing")
        command = (client, *command[1:])
    try:
        done = subprocess.run(command, input=input_text, capture_output=True, text=True, timeout=timeout,
                              env=env)
    except FileNotFoundError as error:
        raise ComputerError(f"{command[0]} is not installed", cause="input_backend_missing") from error
    except subprocess.TimeoutExpired as error:
        raise ComputerError(f"{command[0]} timed out. Inspect the desktop before retrying.", cause="input_timeout") from error
    if done.returncode:
        raise ComputerError(f"{command[0]} failed: {(done.stderr or done.stdout).strip()[:300]}",
                            cause="application_open_failed" if command[0] == "gio" else "input_backend_failed")
    if command[0] == "xdotool" and "No such key name" in done.stderr:
        raise ComputerError("X11 did not recognize a key. Inspect the screen before retrying the shortcut.",
                            cause="invalid_shortcut")
    return done.stdout


def _wayland() -> bool:
    return desktop_capture.wayland_session(_display_env())


def _focused_text(selection=None, *, timeout=9):
    helper = Path(__file__).with_name("focused_text.py")
    return json.loads(_run("/usr/bin/python3", str(helper), input_text=json.dumps(selection), timeout=timeout))


def input_backend():
    if not _wayland():
        return "xdotool"
    env = _display_env()
    desktops = (env.get("XDG_CURRENT_DESKTOP", "") + ":" + env.get("XDG_SESSION_DESKTOP", "")).casefold().split(":")
    if not env.get("YDOTOOL_SOCKET") and any(name.startswith("gnome") for name in desktops):
        return "mutter"
    return "ydotool"


def _chords(keys):
    names = re.sub(r"\s*\+\s*", "+", keys.strip()).split()
    chords = []
    for name in names:
        if name == "+" or name.endswith("++"):
            name = name[:-1] + "plus"
        parts = []
        for key in name.split("+"):
            lower = key.casefold()
            if not key:
                raise ComputerError("Each shortcut needs a key after '+', such as Ctrl+L.", cause="invalid_shortcut")
            alias = _KEY_ALIASES.get(lower.replace("-", "").replace("_", ""))
            if alias:
                parts.extend(alias.split("+"))
            elif lower in _LINUX_KEYS:
                parts.append(lower if len(key) == 1 or lower in {"ctrl", "alt", "super", "shift", "space"}
                             else lower.upper() if lower.startswith("kp_") or re.fullmatch(r"f\d+", lower)
                             else lower.title())
            else:
                parts.append(key)
        chords.append(parts)
    if not chords:
        raise ComputerError("Supply a key name such as Tab or a shortcut such as Ctrl+L.", cause="invalid_shortcut")
    return chords


def _linux_chord(chord):
    codes = []
    for name in chord:
        name = name.casefold()
        if name in _SHIFTED_KEYS:
            if _LINUX_KEYS["shift"] not in codes:
                codes.append(_LINUX_KEYS["shift"])
            codes.append(_SHIFTED_KEYS[name])
        else:
            codes.append(_LINUX_KEYS[name])
    return codes


def _diagnostics(failure=None):
    """Keep a small private history without input, screen contents, or opened paths."""
    with _DIAGNOSTICS_LOCK:
        try:
            folder = _state_dir().parent / "diagnostics"
            path = folder / "computer-failures.json"
            try:
                entries = json.loads(path.read_text())
            except (FileNotFoundError, ValueError):
                entries = []
            if failure:
                entries = [failure, *entries][:20]
                folder.mkdir(mode=0o700, exist_ok=True)
                temp = folder / (".computer-" + failure["failure_id"])
                try:
                    with os.fdopen(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as output:
                        json.dump(entries, output)
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
            return entries
        except OSError:
            return []


def _failure(error, action, steps, next_step, *, message, cause, backend=None):
    record = {"failure_id": uuid4().hex[:12], "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "error": error, "cause": cause, "failed_action": action if action in _ACTIONS else None,
              "backend": backend or input_backend(),
              "failed_step": len(steps) + 1, "completed_actions": [step["action"] for step in steps],
              "next": next_step}
    _diagnostics(record)
    return {"ok": False, **record, "message": message, "completed_steps": steps}


class Desktop:
    """Executes literal input and captures the screen of the current graphical session."""

    def __init__(self):
        self.scale = 1.0
        self.screen = (0, 0)
        self.grid_window = None
        self.preview_window = None
        self._input_process = None
        self._input_lock = Lock()

    def _mutter(self, action, *arguments, timeout=15):
        with self._input_lock:
            process = self._input_process
            try:
                if process is None or process.poll() is not None:
                    helper = Path(__file__).with_name("mutter_input.py")
                    process = self._input_process = subprocess.Popen(
                        ("/usr/bin/python3", str(helper)), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        text=True, env=_display_env())
                process.stdin.write(json.dumps((action, arguments)) + "\n")
                process.stdin.flush()
                if not select.select([process.stdout], [], [], timeout)[0]:
                    raise TimeoutError("GNOME input timed out")
                response = json.loads(process.stdout.readline())
            except (OSError, ValueError) as error:
                if process is not None and process.poll() is None:
                    process.terminate()
                raise ComputerError(f"GNOME input {action} ended without a receipt. Inspect the screen before retrying.",
                                    cause="input_receipt_unavailable") from error
        if not response["ok"]:
            raise ComputerError(f"GNOME input {action} failed: {response['message'][:300]}",
                                cause=response.get("cause", "input_backend_failed"))

    # Capture -------------------------------------------------------------------------------
    def _capture(self):
        return desktop_capture.capture(_display_env(), _state_dir())

    def capture_full(self):
        """Capture the screen at full resolution and update the screenshot scale."""
        full = self._capture()
        self.screen = full.size
        self.scale = min(1.0, SCREENSHOT_EDGE / max(full.size))
        return full

    def _pointer(self):
        if _wayland():
            return None
        try:
            fields = dict(line.split("=", 1) for line in _run("xdotool", "getmouselocation", "--shell").split())
            return int(fields["X"]), int(fields["Y"])
        except (ComputerError, KeyError, ValueError):
            return None

    def _save(self, image, label):
        directory = _state_dir()
        path = directory / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.monotonic_ns() % 10**6:06d}-{label}.png"
        image.save(path, optimize=False)
        os.chmod(path, 0o600)
        for old in sorted(directory.glob("*.png"))[:-KEEP_SCREENSHOTS]:
            old.unlink(missing_ok=True)
        return path

    def screenshot(self, with_text=True, *, full=None, preview=False):
        from PIL import Image, ImageDraw

        if full is None:
            full = self._capture()
        image = full
        self.screen = image.size
        self.scale = min(1.0, SCREENSHOT_EDGE / max(image.size))
        focus = focused_window(_run) if (with_text or preview) and _display_env().get("DISPLAY") else None
        try:
            text = screen_text.visible_text(self, full, priority=focus[1] if focus else None) if with_text else None
        except ComputerError:
            text = None
        editor = None
        foreground = {}
        if with_text:
            try:
                foreground = _focused_text({"foreground": True, "editor": True}, timeout=2)
                editor = foreground.pop("editor", None)
            except (ComputerError, ValueError):
                pass
        if self.scale < 1.0:
            image = image.resize((round(image.width * self.scale), round(image.height * self.scale)), Image.LANCZOS)
        pointer = self._pointer()
        if pointer is not None:
            x, y = (round(v * self.scale) for v in pointer)
            draw = ImageDraw.Draw(image)
            draw.line((x - 9, y, x + 9, y), fill=(255, 0, 255), width=2)
            draw.line((x, y - 9, x, y + 9), fill=(255, 0, 255), width=2)
        path = self._save(image, "screen")
        detail = None
        self.preview_window = None
        if preview and focus:
            window, (left, top, right, bottom) = focus
            left, top = max(0, left), max(0, top)
            right, bottom = min(full.width, right), min(full.height, bottom)
            width, height = right - left, bottom - top
            if width > 0 and height > 0 and width * height < 0.8 * full.width * full.height:
                scale = min(1.0, FOCUSED_EDGE / max(width, height))
                crop = full.crop((left, top, right, bottom)).resize((round(width * scale), round(height * scale)), Image.LANCZOS)
                detail = {"path": str(self._save(crop, "window")), "window": window, "width": crop.width, "height": crop.height}
                if regions := distinctive_controls(crop):
                    detail["distinctive_controls"] = [
                        {**hit, "click": {"action": "left_click", "x": hit["x"], "y": hit["y"],
                                          "space": "window", "window": window}}
                        for hit in regions
                    ]
                    detail["annotated_path"] = str(self._save(_mark_controls(crop, regions), "window-controls"))
                self.preview_window = window
        return {"path": str(path), "width": image.width, "height": image.height,
                "screen_width": self.screen[0], "screen_height": self.screen[1],
                "pointer": None if pointer is None else [round(v * self.scale) for v in pointer],
                **({"focused_window": focus[0]} if focus else {}),
                **({"foreground": foreground} if foreground else {}),
                **({"focus_preview": detail} if detail else {}),
                **({"focused_editor": editor} if editor else {}),
                **({"visible_text": text} if text is not None else {})}

    # Grid zoom -----------------------------------------------------------------------------
    def _window_region(self, window):
        x, y, width, height = window_bounds(_run, window)
        bounds = max(0, x), max(0, y), min(self.screen[0], x + width), min(self.screen[1], y + height)
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ComputerError("The requested window is outside the visible screenshot.")
        return bounds

    def region(self, cells, divisions, *, window=None):
        if not self.screen[0]:
            self.screenshot(with_text=False)
        left, top, right, bottom = self._window_region(window) if window else (0, 0, *self.screen)
        for cell in cells:
            if not 1 <= cell <= divisions * divisions:
                raise ComputerError(f"cell {cell} does not exist in a {divisions} by {divisions} grid")
            row, column = divmod(cell - 1, divisions)
            width, height = (right - left) / divisions, (bottom - top) / divisions
            left, top = left + column * width, top + row * height
            right, bottom = left + width, top + height
        return left, top, right, bottom

    def grid(self, cells, divisions, *, window=None, space=None):
        from PIL import Image, ImageDraw, ImageFont

        full = self._capture()
        self.preview_window = None
        self.screen = full.size
        self.scale = min(1.0, SCREENSHOT_EDGE / max(full.size))
        if window is None and space != "screen" and _display_env().get("DISPLAY"):
            if active := focused_window(_run):
                try:
                    self._window_region(active[0])
                except ComputerError:
                    pass
                else:
                    window = active[0]
        left, top, right, bottom = self.region(cells, divisions, window=window)
        self.grid_window = window
        crop = full.crop((int(left), int(top), max(int(left) + 1, round(right)), max(int(top) + 1, round(bottom))))
        enlarge = (ZOOM_EDGE if cells else SCREENSHOT_EDGE) / max(crop.size)
        image = crop.resize((max(1, round(crop.width * enlarge)), max(1, round(crop.height * enlarge))),
                            Image.LANCZOS if enlarge < 1 else Image.NEAREST if enlarge > 4 else Image.BICUBIC)
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.load_default(size=max(16, min(image.width, image.height) // (divisions * 6)))
        except TypeError:
            font = ImageFont.load_default()
        width, height = image.width / divisions, image.height / divisions
        for index in range(1, divisions):
            draw.line((index * width, 0, index * width, image.height), fill=(255, 0, 255), width=2)
            draw.line((0, index * height, image.width, index * height), fill=(255, 0, 255), width=2)
        for cell in range(1, divisions * divisions + 1):
            row, column = divmod(cell - 1, divisions)
            x, y = column * width + 6, row * height + 4
            draw.text((x, y), str(cell), fill=(255, 255, 0), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
        path = self._save(image, "grid")
        center = self.to_model(((left + right) / 2, (top + bottom) / 2))
        return {"path": str(path), "width": image.width, "height": image.height, "cells": list(cells),
                "divisions": divisions, "region_center": list(center),
                **({"window": window} if window else {}),
                "region_size_px": [round(right - left), round(bottom - top)]}

    # Reading ---------------------------------------------------------------------------------
    def find_text(self, query, *, full=None, window=None):
        if not window:
            return screen_text.find_text(self, query, full=full)
        if full is None:
            full = self.capture_full()
        return screen_text.find_text(self, query, full=full, region=self._window_region(window))

    def find_click_label(self, label, *, space=None, window=None):
        focus = focused_window(_run) if window and space != "screen" else None
        if space != "screen" and (not window or focus and focus[0] == window):
            try:
                available = _focused_text({"label": label}, timeout=3)
            except (ComputerError, ValueError):
                available = []
            if available:
                if not self.screen[0]:
                    self.capture_full()
                visible = []
                width, height = self.screen
                for hit in available:
                    if 0 <= hit["x"] < width and 0 <= hit["y"] < height:
                        x, y = self.to_model((hit["x"], hit["y"]))
                        visible.append({**hit, "x": x, "y": y})
                if visible:
                    return visible, len(visible)
        return self.find_text(label, window=window)

    # Input ---------------------------------------------------------------------------------
    def to_model(self, point):
        return round(point[0] * self.scale), round(point[1] * self.scale)

    def to_screen(self, x, y):
        if not self.screen[0]:
            self.screenshot(with_text=False)
        sx, sy = round(x / self.scale), round(y / self.scale)
        if not (0 <= sx < self.screen[0] and 0 <= sy < self.screen[1]):
            raise ComputerError(f"({x}, {y}) is outside the {self.to_model(self.screen)} screenshot")
        return sx, sy

    def target(self, arguments, divisions):
        if arguments.get("cells"):
            window = arguments.get("window")
            if window is None and arguments.get("space") != "screen":
                window = self.grid_window
            left, top, right, bottom = self.region(arguments["cells"], divisions, window=window)
            return round((left + right) / 2), round((top + bottom) / 2)
        if "x" in arguments and "y" in arguments:
            space = arguments.get("space") or ("window" if self.preview_window else "screen")
            if space == "window":
                window = arguments.get("window") or self.preview_window
                if not window:
                    raise ComputerError("Window-space coordinates need the ID from the window preview.")
                if not self.screen[0]:
                    self.capture_full()
                left, top, right, bottom = self._window_region(window)
                scale = min(1.0, FOCUSED_EDGE / max(right - left, bottom - top))
                x, y = arguments["x"], arguments["y"]
                if not (0 <= x < round((right - left) * scale) and 0 <= y < round((bottom - top) * scale)):
                    raise ComputerError("The point is outside this window preview. Take a fresh screenshot.")
                return left + round(x / scale), top + round(y / scale)
            return self.to_screen(arguments["x"], arguments["y"])
        return None

    def move(self, point):
        backend = input_backend()
        if backend == "mutter":
            if not self.screen[0]:
                self.capture_full()
            self._mutter("move", *point, *self.screen)
            time.sleep(0.035)
        elif backend == "ydotool":
            _run("ydotool", "mousemove", "--absolute", "-x", str(point[0]), "-y", str(point[1]))
        else:
            # Waiting for movement hangs when the pointer is already at the target.
            _run("xdotool", "mousemove", str(point[0]), str(point[1]))

    def click(self, button, repeat):
        backend = input_backend()
        if backend == "mutter":
            for _ in range(repeat):
                self._mutter("button", _EVDEV_BUTTONS[button], True)
                self._mutter("button", _EVDEV_BUTTONS[button], False)
                time.sleep(0.08)
        elif backend == "ydotool":
            code = {"1": "0xC0", "3": "0xC1", "2": "0xC2"}[button]
            for _ in range(repeat):
                _run("ydotool", "click", code)
        else:
            _run("xdotool", "click", "--repeat", str(repeat), "--delay", "80", button)

    def button(self, down):
        backend = input_backend()
        if backend == "mutter":
            self._mutter("button", _EVDEV_BUTTONS["1"], down)
        elif backend == "ydotool":
            _run("ydotool", "click", "0x40" if down else "0x80")
        else:
            _run("xdotool", "mousedown" if down else "mouseup", "1")

    def type(self, text):
        backend = input_backend()
        if backend == "mutter":
            self._mutter("type", text, timeout=120)
        elif backend == "ydotool":
            _run("ydotool", "type", "--", text, timeout=120)
        else:
            _run("xdotool", "type", "--delay", "12", "--", text, timeout=120)

    def key(self, keys, *, hold_s=None):
        names = keys.split()
        if hold_s is None and len(names) == 1 and (action := _SYSTEM_KEYS.get(names[0].casefold())):
            result = desktop_control({"action": action})
            if not (result.get("ok") and result.get("effect_verified")):
                raise ComputerError(result.get("message") or "The desktop did not confirm the requested key's effect.")
            return
        chords = _chords(keys)
        backend = input_backend()
        if backend == "mutter":
            self._mutter("keys", chords, hold_s, timeout=15 if hold_s is None else 15 + hold_s * len(chords))
            return
        if backend == "ydotool":
            try:
                chords = [_linux_chord(chord) for chord in chords]
            except KeyError as error:
                raise ComputerError(f"This Wayland keyboard backend does not recognize {error.args[0]}.",
                                    cause="invalid_shortcut") from None
            for chord in chords:
                pressed = [f"{code}:1" for code in chord]
                released = [f"{code}:0" for code in reversed(chord)]
                if hold_s is None:
                    _run("ydotool", "key", *pressed, *released)
                else:
                    try:
                        _run("ydotool", "key", *pressed)
                        time.sleep(hold_s)
                    finally:
                        _run("ydotool", "key", *released)
            return
        names = ["+".join(chord) for chord in chords]
        if hold_s is None:
            _run("xdotool", "key", "--delay", "40", *names)
        else:
            _run("xdotool", "keydown", *names)
            try:
                time.sleep(hold_s)
            finally:
                _run("xdotool", "keyup", *names)

    def scroll(self, direction, amount):
        backend = input_backend()
        if backend == "mutter":
            axis, sign = {"up": (0, -1), "down": (0, 1), "left": (1, -1), "right": (1, 1)}[direction]
            self._mutter("scroll", axis, sign * amount)
        elif backend == "ydotool":
            dx, dy = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}[direction]
            _run("ydotool", "mousemove", "--wheel", "-x", str(dx * amount), "-y", str(dy * amount))
        else:
            _run("xdotool", "click", "--repeat", str(amount), "--delay", "30", _SCROLL[direction])

    def open_file(self, value):
        if not value:
            raise ComputerError("Supply an existing absolute file or folder path. Use desktop_controls application_status to "
                                "discover installed apps, or application_open to launch one.", cause="file_path_required")
        if isinstance(value, str) and value.lower().startswith(("http://", "https://")):
            raise ComputerError("Use desktop_controls application_open with url for an installed browser, or "
                                "browser_interact for the managed Chromium tab.", cause="use_link_tool")
        path = Path(value or "")
        if not path.is_absolute() or not (path.is_file() or path.is_dir()) or not os.access(path, os.R_OK):
            raise ComputerError("open_file needs the absolute path of a readable, existing file or folder.",
                                cause="file_unavailable")
        _run("gio", "open", path.as_uri())


_desktop = None
_INTEGERS = ("x", "y", "to_x", "to_y", "amount", "divisions")


def _number_text(value):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def normalized(step: dict) -> dict:
    """Accept the obvious spellings of each argument: 98101 for "98101", "640" or 640.0 for 640.

    Anything still malformed raises a ComputerError that says exactly what to send instead.
    """
    step = dict(step)
    text = step.get("text")
    if isinstance(text, bool):
        raise ComputerError('text must be a string, such as "98101" or "ctrl+l"')
    if isinstance(text, (int, float)):
        step["text"] = _number_text(text)
    elif isinstance(text, list) and all(isinstance(part, (str, int, float)) for part in text):
        joined = [_number_text(part) for part in text]
        step["text"] = " ".join(joined) if step.get("action") in ("key", "hold_key") else "".join(joined)
    elif text is not None and not isinstance(text, str):
        raise ComputerError('text must be a string, such as "98101" or "ctrl+l"')
    for name in _INTEGERS:
        value = step.get(name)
        if value is None or (isinstance(value, int) and not isinstance(value, bool)):
            continue
        try:
            step[name] = round(float(value))
        except (TypeError, ValueError):
            raise ComputerError(f"{name} must be a whole number of pixels, such as 640, not {value!r}") from None
    if step.get("cells") is not None:
        try:
            step["cells"] = [int(cell) for cell in step["cells"]]
        except (TypeError, ValueError):
            raise ComputerError("cells must be a list of grid numbers from 1 to 9, such as [5, 3]") from None
    if step.get("seconds") is not None:
        try:
            step["seconds"] = float(step["seconds"])
        except (TypeError, ValueError):
            raise ComputerError("seconds must be a number, such as 1.5") from None
    return step


def _execute(desktop, arguments):
    """Run one literal action; return the screen point it acted on, if any."""
    action = arguments.get("action")
    divisions = arguments.get("divisions") or 3
    point = None if action in ("screenshot", "wait", "type", "key", "hold_key", "cursor_position", "find_text", "click_text",
                               "open_file") \
        else desktop.target(arguments, divisions)
    if action in _BUTTONS:
        if point is not None:
            desktop.move(point)
        desktop.click(*_BUTTONS[action])
    elif action == "click_text":
        label = arguments.get("text") or ""
        wanted = screen_text.label_key(label)
        if not wanted:
            raise ComputerError("click_text needs the visible label in text")
        matches, total = desktop.find_click_label(label, space=arguments.get("space"), window=arguments.get("window"))
        exact = [match for match in matches if not match.get("approximate")
                 and screen_text.label_key(match["text"]) == wanted]
        if len(exact) != 1 or total != len(matches):
            raise ComputerError("No click was sent. click_text needs exactly one visible match. "
                                "To click a known text match, call left_click with its x and y in space screen. "
                                "For a visible icon, call locate_control with its description and any distinctive color or shape. "
                                "You can also use the window grid or a keyboard shortcut.",
                                cause="label_not_unique" if exact else "label_not_found", matches=matches)
        point = desktop.to_screen(exact[0]["x"], exact[0]["y"])
        desktop.move(point)
        desktop.click(*_BUTTONS["left_click"])
    elif action == "mouse_move":
        if point is None:
            raise ComputerError("mouse_move needs x and y or cells")
        desktop.move(point)
    elif action == "left_click_drag":
        if point is None or "to_x" not in arguments or "to_y" not in arguments:
            raise ComputerError("left_click_drag needs a start (x, y or cells) and to_x, to_y")
        end = desktop.target({"x": arguments["to_x"], "y": arguments["to_y"],
                              "space": arguments.get("space"), "window": arguments.get("window")}, divisions)
        desktop.move(point)
        desktop.button(True)
        try:
            steps = 12
            for step in range(1, steps + 1):
                desktop.move((point[0] + (end[0] - point[0]) * step // steps,
                              point[1] + (end[1] - point[1]) * step // steps))
                time.sleep(0.015)
        finally:
            desktop.button(False)
    elif action in ("left_mouse_down", "left_mouse_up"):
        if point is not None:
            desktop.move(point)
        desktop.button(action == "left_mouse_down")
    elif action == "type":
        if not arguments.get("text"):
            raise ComputerError("To clear a focused editable field, use key with Ctrl+A BackSpace. "
                                "Use type to insert nonempty text.", cause="empty_text")
        desktop.type(arguments["text"])
    elif action in ("key", "hold_key"):
        if not arguments.get("text"):
            raise ComputerError(f"{action} needs key names in text")
        desktop.key(arguments["text"], hold_s=arguments.get("seconds", 0.5) if action == "hold_key" else None)
    elif action == "scroll":
        if point is not None:
            desktop.move(point)
        desktop.scroll(arguments.get("direction") or "down", arguments.get("amount") or 3)
    elif action == "wait":
        time.sleep(arguments.get("seconds", 1))
    elif action == "open_file":
        desktop.open_file(arguments.get("path"))
    elif action not in ("screenshot", "cursor_position"):
        raise ComputerError(f"unknown action {action!r}")
    return point


def run_computer(arguments: dict) -> dict:
    """Execute one action, or a sequence of steps, and return the screenshot that follows."""
    global _desktop
    if arguments.get("action") == "diagnostics" and not arguments.get("steps"):
        return {"ok": True, "action": "diagnostics", "recent_failures": _diagnostics()}
    if not display_available():
        return _failure("no_display", arguments.get("action"), [], "Check that the graphical session is running.",
                        message="No graphical session is reachable from Phosphor.", cause="display_unavailable",
                        backend="unavailable")
    desktop = _desktop = _desktop or Desktop()
    first = {key: value for key, value in arguments.items() if key != "steps"}
    followups = arguments.get("steps") or []
    steps = [first, *followups]
    done = []
    action = first.get("action")
    try:
        if len(steps) > MAX_STEPS + 1 or not all(isinstance(step, dict) for step in steps):
            raise ComputerError(f"pass at most {MAX_STEPS} step objects")
        if (action in _REQUIRES_ARGUMENT and first.keys() <= {"action", "application"}
                and followups and followups[0].get("action") == action):
            steps = steps[1:]
        for number, step in enumerate(steps):
            action = step.get("action")
            if action not in _ACTIONS or "steps" in step:
                raise ComputerError(f"step {number + 1} has no valid action")
            step = normalized(step)
            if (action in INPUT_ACTIONS or action == "select_text") and action not in {"open_file", "left_mouse_up"}:
                if application := step.get("application", first.get("application")):
                    foreground = _focused_text({"foreground": True}, timeout=2)
                    if foreground.get("application") != application:
                        raise ComputerError("Focus the intended application and take a fresh screenshot before sending input.",
                                            cause="foreground_application_mismatch")
                if window := step.get("window"):
                    active = focused_window(_run)
                    if (not isinstance(window, str) or not re.fullmatch(r"0x[0-9a-f]+", window, re.I)
                            or not active or int(active[0], 16) != int(window, 16)):
                        raise ComputerError("Focus the intended window and use its ID from the current window receipt.",
                                            cause="foreground_window_mismatch")
            if action == "grid":
                if number != len(steps) - 1:
                    raise ComputerError("grid must be the last step")
                shot = desktop.grid(step.get("cells") or [], step.get("divisions") or 3,
                                    window=step.get("window"), space=step.get("space"))
                return {"ok": True, "action": action, "backend": input_backend(), "completed_steps": done, "screenshot": shot,
                        "next": "Zoom with a longer cells path, or click with this cells path. Keep the same window if specified."}
            if action == "find_text":
                if number != len(steps) - 1:
                    raise ComputerError("find_text must be the last step")
                if number:
                    time.sleep(SETTLE_S)
                full = desktop.capture_full()
                matches, total = desktop.find_text(step.get("text") or "", full=full, window=step.get("window"))
                shot = desktop.screenshot(with_text=False, full=full, preview=step.get("space") != "screen")
                return {"ok": True, "action": action, "backend": input_backend(), "completed_steps": done, "query": step.get("text"),
                        "matches": matches, "match_count": total, "coordinate_space": "screen", "screenshot": shot}
            if action in {"read_focused_text", "select_text"}:
                if number != len(steps) - 1:
                    raise ComputerError(f"{action} must be the last step so its receipt is visible before further edits")
                selection = (step.get("text") or "") if action == "select_text" else None
                return {"ok": True, "action": action, "backend": "at-spi", "completed_steps": done,
                        **_focused_text(selection)}
            point = _execute(desktop, step)
            done.append({"action": action, **({"at": list(desktop.to_model(point))} if point else {}),
                         **({"launch_requested": True} if action == "open_file" else {})})
        if steps[-1].get("action") != "screenshot":
            time.sleep(SETTLE_S)
        action = "screenshot"
        shot = desktop.screenshot(preview=steps[-1].get("space") != "screen")
        receipt = {"ok": True, "action": first.get("action"), "backend": input_backend(), "screenshot": shot}
        if len(done) > 1:
            receipt["completed_steps"] = done
        elif done and "at" in done[0]:
            receipt["at"] = done[0]["at"]
        elif done and done[0].get("launch_requested"):
            receipt.update(launch_requested=True, next="Verify that the app opened the file and started playback if requested.")
        return receipt
    except desktop_capture.ScreenshotError as error:
        return _failure("computer_capture_failed", "screenshot", [step for step in done if step["action"] != "screenshot"],
                        "Request a fresh screenshot once capture is available. Preserve completed input.",
                        message=str(error), cause="capture_backend_failed")
    except (ComputerError, OSError, TypeError, ValueError) as error:
        cause = getattr(error, "cause", "invalid_action")
        next_step = ("Use the appropriate link tool with the address already observed."
                     if cause == "use_link_tool" else
                     "Nothing after the failed step ran. Inspect the screen and fix that action or choose another route.")
        failure = _failure("computer_action_failed", action, done,
                           next_step, message=str(error), cause=cause)
        if getattr(error, "matches", None):
            failure["matches"] = [{key: value for key, value in match.items() if key != "box"} for match in error.matches]
        try:
            failure["screenshot"] = desktop.screenshot(with_text=False, preview=True)
        except ComputerError:
            pass
        return failure


def screenshot_root() -> Path:
    return _state_dir().resolve()


def _screenshot_path(path):
    if not isinstance(path, str):
        return None
    try:
        resolved = Path(path).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if resolved.is_relative_to(screenshot_root()) and resolved.suffix == ".png" and resolved.is_file():
        return resolved
    return None


def screenshot_focus(message):
    try:
        focus = json.loads(message["content"])["data"]["screenshot"]["focus_preview"]
        window = focus["window"]
        if isinstance(window, str) and re.fullmatch(r"0x[0-9a-f]+", window):
            if path := _screenshot_path(focus.get("annotated_path")) or _screenshot_path(focus["path"]):
                return window, path, focus.get("distinctive_controls", [])
    except (TypeError, ValueError, KeyError):
        pass
    return None


def color_regions(path, color, shape):
    """Return centers and extents of visible connected regions in the requested color."""
    import numpy as np
    from PIL import Image, ImageColor
    target = Image.new("RGB", (1, 1), ImageColor.getrgb(color)).convert("HSV").getpixel((0, 0))
    with Image.open(path) as image:
        hue, saturation, value = np.asarray(image.convert("HSV"), dtype=np.int16).transpose(2, 0, 1)
    if target[1] < 45:
        mask = (saturation < 55) & (np.abs(value - target[2]) <= 65)
    else:
        difference = np.abs(hue - target[0])
        mask = (np.minimum(difference, 256 - difference) <= 22) & (saturation >= 75) & (value >= 65)
    return [hit for hit, _ in _visible_regions(mask, shape)]


def _visible_regions(mask, shape):
    import numpy as np
    from scipy import ndimage

    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    regions = []
    for index, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None or sizes[index] < 35:
            continue
        rows, columns = region
        width, height = columns.stop - columns.start, rows.stop - rows.start
        if min(width, height) < 5:
            continue
        if shape == "round":
            fill = sizes[index] / (width * height)
            if not 0.75 <= width / height <= 1.33 or not 0.49 <= fill <= 0.89:
                continue
        regions.append(({"x": (columns.start + columns.stop) // 2, "y": (rows.start + rows.stop) // 2,
                         "width": width, "height": height, "pixels": int(sizes[index])}, region))
    return sorted(regions, key=lambda item: -item[0]["pixels"])[:12]


def distinctive_controls(image):
    """Measure prominent saturated round regions in a focused view without identifying their function."""
    try:
        import numpy as np

        hue, saturation, value = np.asarray(image.convert("HSV")).transpose(2, 0, 1)
        mask = (saturation >= 100) & (value >= 85)
        regions = _visible_regions(mask, "round")
    except ImportError:
        return []
    hints = []
    colors = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta", "red")
    for hit, region in regions:
        if not 11 <= min(hit["width"], hit["height"]) <= min(image.size) * 0.25:
            continue
        hue_bins = np.digitize(hue[region][mask[region]], [10, 27, 47, 112, 139, 184, 209, 245])
        color = colors[int(np.bincount(hue_bins).argmax())]
        hints.append({**hit, "color": color, "shape": "round"})
    return hints[:6]


def _mark_controls(image, controls):
    from PIL import ImageDraw, ImageFont

    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:
        font = ImageFont.load_default()
    for number, hit in enumerate(controls, start=1):
        x, y = hit["x"], hit["y"]
        radius = max(hit["width"], hit["height"]) // 2 + 3
        box = (x - radius, y - radius, x + radius, y + radius)
        draw.ellipse(box, outline="black", width=3)
        draw.ellipse(box, outline="white", width=1)
        label_x = x + radius + 3 if x + radius + 20 < image.width else x - radius - 16
        draw.text((label_x, y - 9), str(number), fill="white", stroke_width=2, stroke_fill="black", font=font)
    return marked


def newest_screenshot(messages, turn_index):
    """Return (message index, PNG path) of the newest computer screenshot after ``turn_index``."""
    import json

    if turn_index is None:
        return None
    for index in range(len(messages) - 1, turn_index, -1):
        message = messages[index]
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        try:
            envelope = json.loads(message["content"])
        except ValueError:
            continue
        data = envelope.get("data") if isinstance(envelope, dict) else None
        shot = data.get("screenshot") if isinstance(data, dict) else None
        path = shot.get("path") if isinstance(shot, dict) else None
        if not isinstance(path, str):
            continue
        if resolved := _screenshot_path(path):
            return index, resolved
        return None
    return None
