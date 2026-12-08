"""Small, cached block frames for the desktop status indicator."""

from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from gi.repository import GdkPixbuf, GLib

from control import read_json


# Each entry contains an accessible description, frame duration, fill and 3×3 frames.
STATES = {
    "paused": ("Paused", 0, "#989da8", ("000000111",)),
    "starting": ("Starting", 0.55, "#f6bc63", ("000000100", "000000110", "000000111", "000000011", "000000001")),
    "waiting": ("Waiting for audio devices", 0.80, "#d9a653", ("000101101", "000000101")),
    "listening": ("Listening", 0.60, "#65dfa7", ("000010111", "000110111", "000011111", "000010111")),
    "hearing": ("Hearing speech", 0.24, "#78efaf", ("000111111", "010111111", "101111111", "100110111")),
    "thinking": ("Thinking", 0.32, "#f7c569", ("100010001", "010001100", "001100010")),
    "speaking": ("Speaking", 0.20, "#61d8ff", ("010011111", "100110111", "001011111", "101111111")),
    "dreaming": ("Consolidating memory", 0.65, "#c8a5ff", ("011101110", "110101011", "101010101", "010111010")),
    "failed": ("Voice service failed", 0, "#ff7479", ("101010101",)),
}


def raster(frame, color, scale=2):
    """Rasterize a 24-pixel symbol at 2× resolution for high-DPI panels."""
    size = 24 * scale
    rgba = bytearray(size * size * 4)
    fill = bytes.fromhex(color.lstrip("#")) + b"\xff"
    edge = bytes.fromhex("263043dd")
    for index, lit in enumerate(frame):
        if lit != "1":
            continue
        column, row = index % 3, index // 3
        for dy in range(6 * scale):
            for dx in range(6 * scale):
                x = (2 + column * 7) * scale + dx
                y = (2 + row * 7) * scale + dy
                outline = min(dx, dy, 6 * scale - 1 - dx, 6 * scale - 1 - dy) < scale
                if outline and (dx == 0 or dx == 6 * scale - 1) and (dy == 0 or dy == 6 * scale - 1):
                    continue
                index = (y * size + x) * 4
                rgba[index:index + 4] = edge if outline else fill
    return GdkPixbuf.Pixbuf.new_from_bytes(
        GLib.Bytes.new(bytes(rgba)), GdkPixbuf.Colorspace.RGB, True, 8, size, size, size * 4,
    )


class BlockIcon:
    def __init__(self, indicator, state_dir):
        self.indicator = indicator
        self.state_dir = state_dir
        self.frames_dir = self.state_dir / "tray-icon-v1"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.frames_dir) as scratch:
            for state, (_, _, color, frames) in STATES.items():
                for frame, pattern in enumerate(frames):
                    path = self.frames_dir / (self.name(state, frame) + ".png")
                    if not path.is_file():
                        pending = Path(scratch) / path.name
                        raster(pattern, color).savev(str(pending), "png", [], [])
                        pending.replace(path)
        self.indicator.set_icon_theme_path(str(self.frames_dir))
        self.service = "paused"
        self.current = None
        self.timer = None
        self.draw()

    @staticmethod
    def name(state, frame):
        return f"phosphor-blocks-{state}-{frame}"

    def update_service(self, mode):
        if mode != self.service:
            self.service = mode
            animated = mode in {"starting", "running"}
            if animated and self.timer is None:
                self.timer = GLib.timeout_add(200, self.draw)
            elif not animated and self.timer is not None:
                GLib.source_remove(self.timer)
                self.timer = None
        self.draw()

    def state(self):
        if self.service not in {"starting", "running"}:
            return self.service
        try:
            phase = read_json(self.state_dir / "voice-activity.json", {}).get("phase")
        except (OSError, ValueError):
            phase = None
        if self.service == "starting":
            return "waiting" if phase == "waiting" else "starting"
        if phase in {"hearing", "thinking", "speaking", "waiting"}:
            return phase
        if (self.state_dir / "dreaming.active").is_file():
            return "dreaming"
        return "listening"

    def draw(self):
        state = self.state()
        label, speed, _, frames = STATES[state]
        frame = floor(time.monotonic() / speed) % len(frames) if speed else 0
        name = self.name(state, frame)
        if self.current != name:
            self.indicator.set_icon_full(name, f"Phosphor · {label}")
            self.current = name
        return True
