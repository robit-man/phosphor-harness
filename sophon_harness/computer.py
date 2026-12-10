"""Literal desktop control: screenshots, pointer and keyboard, executed exactly as requested.

Every action returns a fresh screenshot, which the backplane attaches to the model's context as an
image. Coordinates are pixels of the latest full screenshot. For small targets the model can zoom
with ``grid``: the screen (or a cell) is split into numbered cells, the chosen cell is cropped and
enlarged, and a click can then name the cell path instead of guessing coordinates.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from . import desktop_capture, screen_text
from .computer_errors import ComputerError
from .desktop_controls import desktop_control

SCREENSHOT_EDGE = 1280
ZOOM_EDGE = 1024
KEEP_SCREENSHOTS = 40
SETTLE_S = 0.35
_ACTIONS = (
    "screenshot", "grid", "mouse_move", "left_click", "right_click", "middle_click", "double_click",
    "triple_click", "left_click_drag", "left_mouse_down", "left_mouse_up", "type", "key", "hold_key",
    "scroll", "wait", "cursor_position", "find_text", "click_text",
)
MAX_STEPS = 24
_BUTTONS = {"left_click": ("1", 1), "right_click": ("3", 1), "middle_click": ("2", 1),
            "double_click": ("1", 2), "triple_click": ("1", 3)}
_SCROLL = {"up": "4", "down": "5", "left": "6", "right": "7"}
_SYSTEM_KEYS = {
    "xf86audionext": "media_next", "xf86audioprev": "media_previous", "xf86audioplay": "media_toggle",
    "xf86audiopause": "media_pause", "xf86audiostop": "media_stop", "xf86audiomute": "mute_toggle",
    "xf86audioraisevolume": "volume_up", "xf86audiolowervolume": "volume_down",
    "xf86monbrightnessup": "brightness_up", "xf86monbrightnessdown": "brightness_down",
}
_LINUX_KEYS = {
    "escape": 1, "backspace": 14, "tab": 15, "return": 28, "enter": 28, "ctrl": 29, "control": 29,
    "shift": 42, "alt": 56, "space": 57, "caps_lock": 58, "f11": 87, "f12": 88, "home": 102,
    "up": 103, "page_up": 104, "left": 105, "right": 106, "end": 107, "down": 108, "page_down": 109,
    "insert": 110, "delete": 111, "super": 125,
    **{f"f{number}": 58 + number for number in range(1, 11)},
    **dict(zip("1234567890", range(2, 12))), **dict(zip("qwertyuiop", range(16, 26))),
    **dict(zip("asdfghjkl", range(30, 39))), **dict(zip("zxcvbnm", range(44, 51))),
}

COMPUTER_TOOL = {
    "type": "function",
    "function": {
        "name": "computer",
        "description": (
            "Control this computer's screen directly with the mouse and keyboard, like a person. Every action "
            "returns a new screenshot you can see. x and y are pixels in the latest full screenshot. To hit a "
            "small target precisely, call grid: it numbers cells across the screen (1 is top left, reading "
            "order); call grid again with a longer cells path such as [5, 3] to zoom further, then click with "
            "that cells path instead of x and y. click_text clicks a unique visible label using the text argument. "
            "find_text reads the screen and returns pixel positions for visible text matches. Pass steps to run "
            "several actions in order with one screenshot at the end, e.g. ctrl+l, type a URL, Return, wait. "
            "key takes names such as F1 through F12, Return, ctrl+l, Page_Down, End, alt+Left, super. type enters "
            "literal text."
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
                    "description": "Further actions run in order after action, each an object with the same fields.",
                    "items": {"type": "object"},
                },
                "x": {"type": "integer", "minimum": 0},
                "y": {"type": "integer", "minimum": 0},
                "to_x": {"type": "integer", "minimum": 0, "description": "Drag end x."},
                "to_y": {"type": "integer", "minimum": 0, "description": "Drag end y."},
                "cells": {
                    "type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 9}, "maxItems": 8,
                    "description": "Grid cell path from the screen down, for grid zoom or as a click target.",
                },
                "divisions": {"type": "integer", "enum": [2, 3],
                              "description": "Cells per side for grid: 2 is quadrants, 3 is a 3 by 3 grid."},
                "text": {"type": "string", "maxLength": 4000,
                         "description": "Text to type, key names for key or hold_key, or the visible label for find_text or click_text."},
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
    try:
        done = subprocess.run(command, input=input_text, capture_output=True, text=True, timeout=timeout,
                              env=_display_env())
    except FileNotFoundError as error:
        raise ComputerError(f"{command[0]} is not installed") from error
    except subprocess.TimeoutExpired as error:
        raise ComputerError(f"{command[0]} timed out") from error
    if done.returncode:
        raise ComputerError(f"{command[0]} failed: {(done.stderr or done.stdout).strip()[:300]}")
    return done.stdout


def _wayland() -> bool:
    env = _display_env()
    return desktop_capture.wayland_session(env) and not (env.get("DISPLAY") and shutil.which("xdotool"))


class Desktop:
    """Executes literal input and captures the screen of the current graphical session."""

    def __init__(self):
        self.scale = 1.0
        self.screen = (0, 0)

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

    def screenshot(self, with_text=True, *, full=None):
        from PIL import Image, ImageDraw

        if full is None:
            full = self._capture()
        image = full
        self.screen = image.size
        self.scale = min(1.0, SCREENSHOT_EDGE / max(image.size))
        try:
            text = self.visible_text(full) if with_text else None
        except ComputerError:
            text = None
        if self.scale < 1.0:
            image = image.resize((round(image.width * self.scale), round(image.height * self.scale)), Image.LANCZOS)
        pointer = self._pointer()
        if pointer is not None:
            x, y = (round(v * self.scale) for v in pointer)
            draw = ImageDraw.Draw(image)
            draw.line((x - 9, y, x + 9, y), fill=(255, 0, 255), width=2)
            draw.line((x, y - 9, x, y + 9), fill=(255, 0, 255), width=2)
        path = self._save(image, "screen")
        return {"path": str(path), "width": image.width, "height": image.height,
                "screen_width": self.screen[0], "screen_height": self.screen[1],
                "pointer": None if pointer is None else [round(v * self.scale) for v in pointer],
                **({"visible_text": text} if text is not None else {})}

    # Grid zoom -----------------------------------------------------------------------------
    def region(self, cells, divisions):
        if not self.screen[0]:
            self.screenshot(with_text=False)
        left, top, right, bottom = 0.0, 0.0, float(self.screen[0]), float(self.screen[1])
        for cell in cells:
            if not 1 <= cell <= divisions * divisions:
                raise ComputerError(f"cell {cell} does not exist in a {divisions} by {divisions} grid")
            row, column = divmod(cell - 1, divisions)
            width, height = (right - left) / divisions, (bottom - top) / divisions
            left, top = left + column * width, top + row * height
            right, bottom = left + width, top + height
        return left, top, right, bottom

    def grid(self, cells, divisions):
        from PIL import Image, ImageDraw, ImageFont

        full = self._capture()
        self.screen = full.size
        self.scale = min(1.0, SCREENSHOT_EDGE / max(full.size))
        left, top, right, bottom = self.region(cells, divisions)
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
                "region_size_px": [round(right - left), round(bottom - top)]}

    # Reading ---------------------------------------------------------------------------------
    def visible_text(self, full):
        return screen_text.visible_text(self, full)

    def find_text(self, query, *, full=None):
        return screen_text.find_text(self, query, full=full)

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
            left, top, right, bottom = self.region(arguments["cells"], divisions)
            return round((left + right) / 2), round((top + bottom) / 2)
        if "x" in arguments and "y" in arguments:
            return self.to_screen(arguments["x"], arguments["y"])
        return None

    def move(self, point):
        if _wayland():
            _run("ydotool", "mousemove", "--absolute", "-x", str(point[0]), "-y", str(point[1]))
        else:
            # Waiting for movement hangs when the pointer is already at the target.
            _run("xdotool", "mousemove", str(point[0]), str(point[1]))

    def click(self, button, repeat):
        if _wayland():
            code = {"1": "0xC0", "3": "0xC1", "2": "0xC2"}[button]
            for _ in range(repeat):
                _run("ydotool", "click", code)
        else:
            _run("xdotool", "click", "--repeat", str(repeat), "--delay", "80", button)

    def button(self, down):
        if _wayland():
            _run("ydotool", "click", "0x40" if down else "0x80")
        else:
            _run("xdotool", "mousedown" if down else "mouseup", "1")

    def type(self, text):
        if _wayland():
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
        env = _display_env()
        if _wayland() or desktop_capture.wayland_session(env) and env.get("YDOTOOL_SOCKET"):
            try:
                chords = [[_LINUX_KEYS[key.casefold()] for key in name.split("+")] for name in names]
            except KeyError as error:
                raise ComputerError(f"This Wayland keyboard backend does not recognize {error.args[0]}.") from None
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
        if hold_s is None:
            _run("xdotool", "key", "--delay", "40", *names)
        else:
            _run("xdotool", "keydown", *names)
            try:
                time.sleep(hold_s)
            finally:
                _run("xdotool", "keyup", *names)

    def scroll(self, direction, amount):
        if _wayland():
            dx, dy = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}[direction]
            _run("ydotool", "mousemove", "--wheel", "-x", str(dx * amount), "-y", str(dy * amount))
        else:
            _run("xdotool", "click", "--repeat", str(amount), "--delay", "30", _SCROLL[direction])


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
    point = None if action in ("screenshot", "wait", "type", "key", "hold_key", "cursor_position", "find_text", "click_text") \
        else desktop.target(arguments, divisions)
    if action in _BUTTONS:
        if point is not None:
            desktop.move(point)
        desktop.click(*_BUTTONS[action])
    elif action == "click_text":
        label = " ".join((arguments.get("text") or "").casefold().split())
        if not label:
            raise ComputerError("click_text needs the visible label in text")
        matches, total = desktop.find_text(label)
        exact = [match for match in matches if not match.get("approximate")
                 and " ".join(match["text"].casefold().split()) == label]
        if len(exact) != 1 or total != len(matches):
            raise ComputerError("click_text needs exactly one visible match. Inspect matches with find_text or use grid.")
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
        end = desktop.to_screen(arguments["to_x"], arguments["to_y"])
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
            raise ComputerError("type needs text")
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
    elif action not in ("screenshot", "cursor_position"):
        raise ComputerError(f"unknown action {action!r}")
    return point


def run_computer(arguments: dict) -> dict:
    """Execute one action, or a sequence of steps, and return the screenshot that follows."""
    global _desktop
    if not display_available():
        return {"ok": False, "error": "no_display", "message": "No graphical session is reachable from Phosphor."}
    desktop = _desktop = _desktop or Desktop()
    first = {key: value for key, value in arguments.items() if key != "steps"}
    steps = [first, *(arguments.get("steps") or [])]
    done = []
    try:
        if len(steps) > MAX_STEPS + 1 or not all(isinstance(step, dict) for step in steps):
            raise ComputerError(f"pass at most {MAX_STEPS} step objects")
        for number, step in enumerate(steps):
            action = step.get("action")
            if action not in _ACTIONS or "steps" in step:
                raise ComputerError(f"step {number + 1} has no valid action")
            step = normalized(step)
            if action == "grid":
                if number != len(steps) - 1:
                    raise ComputerError("grid must be the last step")
                shot = desktop.grid(step.get("cells") or [], step.get("divisions") or 3)
                return {"ok": True, "action": action, "completed_steps": done, "screenshot": shot,
                        "next": "Zoom with a longer cells path, or click with this cells path."}
            if action == "find_text":
                if number != len(steps) - 1:
                    raise ComputerError("find_text must be the last step")
                if number:
                    time.sleep(SETTLE_S)
                full = desktop.capture_full()
                matches, total = desktop.find_text(step.get("text") or "", full=full)
                shot = desktop.screenshot(with_text=False, full=full)
                return {"ok": True, "action": action, "completed_steps": done, "query": step.get("text"),
                        "matches": matches, "match_count": total, "screenshot": shot}
            point = _execute(desktop, step)
            done.append({"action": action, **({"at": list(desktop.to_model(point))} if point else {})})
        if steps[-1].get("action") != "screenshot":
            time.sleep(SETTLE_S)
        shot = desktop.screenshot()
        receipt = {"ok": True, "action": first.get("action"), "screenshot": shot}
        if len(done) > 1:
            receipt["completed_steps"] = done
        elif done and "at" in done[0]:
            receipt["at"] = done[0]["at"]
        return receipt
    except desktop_capture.ScreenshotError as error:
        return {"ok": False, "error": "computer_capture_failed",
                "completed_steps": [step for step in done if step["action"] != "screenshot"],
                "message": str(error), "next": "Request a fresh screenshot once capture is available."}
    except (ComputerError, TypeError, ValueError) as error:
        failure = {"ok": False, "error": "computer_action_failed", "completed_steps": done,
                   "failed_step": len(done) + 1, "message": str(error),
                   "next": "Nothing after the failed step ran. Fix that step and send it again."}
        try:
            failure["screenshot"] = desktop.screenshot(with_text=False)
        except ComputerError:
            pass
        return failure


def screenshot_root() -> Path:
    return _state_dir().resolve()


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
        try:
            resolved = Path(path).resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        if resolved.is_relative_to(screenshot_root()) and resolved.suffix == ".png" and resolved.is_file():
            return index, resolved
        return None
    return None
