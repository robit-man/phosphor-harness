"""Persistent user preferences shared by the tray and voice service."""

import json
from pathlib import Path
import re
import subprocess

if __package__:
    from .control import SERVICE, read_json, systemctl, write_file
    from .resource_limits import resource_limits, shared_memory
    from .runtime_observatory import publish_runtime_event
else:
    from control import SERVICE, read_json, systemctl, write_file
    from resource_limits import resource_limits, shared_memory
    from runtime_observatory import publish_runtime_event


RANGES = {"volume": (0, 100), "silence_ms": (100, 2000), "buffer_ms": (0, 2000),
          "idle_seconds": (15, 3600)}
TOGGLES = {"interrupt", "echo_cancel", "memory", "perception_memory", "neural_memory"}
POWER_MODES = {"plugged_in": "Plugged in only", "adaptive": "Battery-aware", "off": "Pause dreaming"}


def read_preferences(root):
    return read_json(root / "preferences.json", {})


def save_preferences(root, changes, *, restart=True):
    for key, value in changes.items():
        if key in RANGES:
            low, high = RANGES[key]
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be between {low} and {high}.")
        elif key in TOGGLES:
            if type(value) is not bool:
                raise ValueError(f"{key} must be on or off.")
        elif key in {"microphone", "speaker"}:
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{0,255}", value):
                raise ValueError("Select an audio device from the list.")
        elif key == "gpu":
            if not isinstance(value, str) or not re.fullmatch(r"|GPU-[0-9a-fA-F-]{36}", value):
                raise ValueError("Select a GPU from the list.")
        elif key == "resources":
            resource_limits(value, shared_memory(root))
        elif key == "dream_power":
            if value not in POWER_MODES:
                raise ValueError("Select a dreaming power policy.")
        else:
            raise ValueError(f"Unknown preference {key}.")
    previous = read_preferences(root)
    updated = previous | changes
    if updated == previous:
        return
    path = root / "preferences.json"
    write_file(path, json.dumps(updated) + "\n")
    if restart:
        try:
            systemctl("try-restart", SERVICE)
        except (OSError, RuntimeError, subprocess.SubprocessError):
            write_file(path, json.dumps(previous) + "\n")
            raise
    publish_runtime_event(root, {"event": "preferences_changed", "names": list(changes), "restart": restart})


def voice_profile(root, profile):
    if root is None:
        return profile
    settings = read_preferences(root)
    merge = {"volume": "playback_volume", "silence_ms": "turn_silence_ms",
             "buffer_ms": "playback_prebuffer_ms", "interrupt": "interrupt_replies",
             "echo_cancel": "echo_cancel", "memory": "episodic_memory"}
    return profile | {name: settings[key] for key, name in merge.items() if key in settings}


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    preferences = read_preferences(root)
    for field in ("microphone", "speaker", "gpu"):
        print(preferences.get(field, "-"))
    profile_memory = read_json(Path(sys.argv[2]), {}).get("episodic_memory", False)
    print("yes" if preferences.get("memory", profile_memory) else "no")
    limits = resource_limits(preferences.get("resources", {"mode": "auto"}), shared_memory(root))
    print(limits.mode, limits.reserve_mib, limits.cpu_threads, limits.cache_mib, limits.microbatch)
