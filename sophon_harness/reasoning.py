"""The tray's reasoning choice for Prism turns, read again at every speech stop."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

# Auto sends nothing, so the server keeps its profile's level and the model decides how long to think.
LEVELS = {"auto": "Auto", "off": "Off", "low": "Low", "high": "High", "xhigh": "Extra high"}


def reasoning_file(root) -> Path:
    return Path(root) / "state/reasoning.json"


def read_reasoning(root) -> str:
    try:
        level = json.loads(reasoning_file(root).read_text()).get("level")
    except (FileNotFoundError, ValueError, AttributeError):
        return "auto"
    return level if level in LEVELS else "auto"


def write_reasoning(root, level) -> None:
    if level not in LEVELS:
        raise ValueError(f"unknown reasoning level {level!r}")
    path = reasoning_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", prefix=".reasoning.", delete=False) as file:
        json.dump({"level": level}, file)
        file.write("\n")
    os.replace(file.name, path)
