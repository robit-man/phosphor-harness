"""Capture the current Linux desktop using the session's display protocol."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .computer_errors import ComputerError


class ScreenshotError(ComputerError):
    """No backend returned usable desktop pixels."""


def wayland_session(env: dict) -> bool:
    return bool(env.get("WAYLAND_DISPLAY") or env.get("XDG_SESSION_TYPE", "").lower() == "wayland")


def _backends(env: dict, path: Path):
    if not wayland_session(env):
        return [
            ("scrot", ("scrot", "--overwrite", str(path)), 8),
            ("ImageMagick", ("import", "-window", "root", str(path)), 8),
        ]

    desktops = (env.get("XDG_CURRENT_DESKTOP", "") + ":" + env.get("XDG_SESSION_DESKTOP", "")).lower().split(":")
    backends = []
    if any(name.startswith("gnome") for name in desktops):
        backends.append(("GNOME Screenshot", ("gnome-screenshot", "-f", str(path)), 8))
    if {"kde", "plasma"}.intersection(desktops):
        backends.append(("Spectacle", ("spectacle", "-b", "-n", "-f", "-o", str(path)), 8))
    portal_helper = Path(__file__).with_name("screenshot_portal.py")
    return [
        *backends,
        ("grim", ("grim", str(path)), 8),
        ("desktop portal", ("/usr/bin/python3", str(portal_helper), str(path)), 25),
    ]


def capture(env: dict, state: Path):
    from PIL import Image

    wayland = wayland_session(env)
    capture_env = env.copy()
    if wayland:
        # GTK and Qt screenshot helpers can otherwise fall back to the XWayland root.
        capture_env.pop("DISPLAY", None)
        capture_env.update(GDK_BACKEND="wayland", QT_QPA_PLATFORM="wayland")
    failures = []
    with TemporaryDirectory(prefix="capture-", dir=state) as directory:
        path = Path(directory) / "screen.png"
        for name, command, timeout in _backends(env, path):
            if not shutil.which(command[0], path=capture_env.get("PATH", os.defpath)):
                continue
            path.unlink(missing_ok=True)
            try:
                result = subprocess.run(command, env=capture_env, capture_output=True, text=True, timeout=timeout)
                if result.returncode:
                    detail = result.stderr.strip().splitlines() or [f"exit status {result.returncode}"]
                    failures.append(f"{name}: {detail[-1][:160]}")
                    continue
                with Image.open(path) as source:
                    image = source.convert("RGB")
                if image.getbbox():
                    return image
                failures.append(f"{name}: blank frame")
            except subprocess.TimeoutExpired:
                failures.append(f"{name}: timed out")
            except (OSError, ValueError) as error:
                failures.append(f"{name}: {str(error)[:160]}")
    session = "Wayland" if wayland else "X11"
    help_text = ("Check the desktop portal or install the screenshot helper for this desktop."
                 if wayland else "Check the selected display and install scrot or ImageMagick.")
    detail = "; ".join(failures) or "no screenshot backend is installed"
    raise ScreenshotError(f"{session} screen capture failed ({detail}). {help_text}")
