"""Resolve standard user folders without listing personal files."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess


FILE_LOCATIONS_TOOL = {"type": "function", "function": {
    "name": "file_locations",
    "description": "Read this user's configured Desktop, Documents, Downloads and other standard folder paths.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}}

_DIRECTORIES = {
    "DESKTOP": "Desktop", "DOCUMENTS": "Documents", "DOWNLOAD": "Downloads",
    "MUSIC": "Music", "PICTURES": "Pictures", "VIDEOS": "Videos", "PUBLICSHARE": "Public", "TEMPLATES": "Templates",
}
_CONFIG_NAMES = {f"XDG_{key}_DIR": key for key in _DIRECTORIES}


def _configured(home):
    config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "user-dirs.dirs"
    try:
        with config.open(encoding="utf-8", errors="replace") as handle:
            lines = handle.read(65_536).splitlines()
    except OSError:
        return {}
    directories = {}
    for line in lines:
        name, separator, raw = line.partition("=")
        if not separator or name not in _CONFIG_NAMES:
            continue
        try:
            values = shlex.split(raw, comments=True)
        except ValueError:
            continue
        if len(values) == 1:
            value = values[0]
            if value == "$HOME" or value.startswith("$HOME/"):
                value = str(home) + value.removeprefix("$HOME")
            path = Path(value)
            if path.is_absolute():
                directories[_CONFIG_NAMES[name]] = path
    return directories


def file_locations():
    home = Path.home()
    configured = _configured(home)
    resolver = shutil.which("xdg-user-dir")
    paths = {}
    for key, default in _DIRECTORIES.items():
        path = configured.get(key)
        if resolver and path is None:
            try:
                result = subprocess.run([resolver, key], capture_output=True, text=True, check=True, timeout=2)
                resolved = Path(result.stdout.strip())
                if resolved.is_absolute():
                    path = resolved
            except (OSError, subprocess.SubprocessError):
                pass
        if path is None and (home / default).is_dir():
            path = home / default
        paths[default.lower()] = str(path) if path is not None else None
    return {"ok": True, "home": str(home), "folders": paths}
