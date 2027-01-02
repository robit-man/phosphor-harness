"""Persistent user preferences shared by the tray and voice service."""

import json
from pathlib import Path
import re
import shlex
import subprocess
from urllib.parse import urlsplit

if __package__:
    from .control import SERVICE, read_json, settings, systemctl, write_file
    from .resource_limits import resource_limits, shared_memory
    from .runtime_observatory import publish_runtime_event
else:
    from control import SERVICE, read_json, settings, systemctl, write_file
    from resource_limits import resource_limits, shared_memory
    from runtime_observatory import publish_runtime_event


RANGES = {"volume": (0, 100), "silence_ms": (100, 2000), "buffer_ms": (0, 2000),
          "idle_seconds": (15, 3600)}
TOGGLES = {"interrupt", "echo_cancel", "memory", "perception_memory", "automatic_camera_identity",
           "neural_memory", "direct_usb_playback"}
POWER_MODES = {"plugged_in": "Plugged in only", "adaptive": "Battery-aware", "off": "Pause dreaming"}

SPOKEN_REPLY_GUIDANCE = (
    "Talk directly to the person as yourself. When the user message has both audio and text, they represent the same "
    "utterance from that person. Carry out an action the person asks you to take. Quote their words when requested. "
    "For ordinary conversation, give a short reply and elaborate when asked. Use a name only when it is established. "
    "When you miss an important detail, ask about that detail conversationally. "
    "Keep internal input processing private. Discuss how you heard them when they ask about it."
)

TASK_OUTCOME_GUIDANCE = (
    "The latest request sets the active goal. Earlier turns help resolve references. Resume an earlier task when the person asks to continue it. "
    "Follow the requested outcome in the current environment. For requests to put something on screen, work in an "
    "appropriate desktop app and verify the visible result. When the person names an app, carry the task through in that app. "
    "An intermediate lookup or calculation can inform the next action. Continue until the requested change or display is verified. "
    "For questions about how to do something, explain the steps the person asks for."
)

TOOL_RESOLUTION_GUIDANCE = (
    "Treat each request as a goal to pursue. Answer from knowledge when it is sufficient. For current, local, "
    "unfamiliar, or actionable requests, inspect the available tools, discover relevant capabilities, and use "
    "them before drawing a conclusion. Read the results and try relevant alternatives when a route fails. "
    "Give the verified outcome and the exact information or access needed for any remaining work."
)


LIVE_SYSTEM_MESSAGE = (
    "You are Phosphor, speaking with the person on this device. Answer ordinary conversation directly. "
    + TOOL_RESOLUTION_GUIDANCE + " Speak briefly before starting work. Put that acknowledgment in the first "
    "call's acknowledgment field. Use Bash for local work and delegate or tool_search for discovery. "
    "Continue with the actual work after discovery. "
    "Respect permissions and clarify genuine ambiguity. Keep internal observations and reasoning private. "
    + SPOKEN_REPLY_GUIDANCE + " " + TASK_OUTCOME_GUIDANCE
)


def default_system_message(profile):
    return f"{LIVE_SYSTEM_MESSAGE}\n\n{profile['system_prompt']}"


def installed_profile(root):
    """Read the same profile the listening service uses."""
    profile = root / "current/ornith-profile.example.json"
    service = root / "service.env"
    if service.is_file():
        for line in service.read_text().splitlines():
            if line.startswith("profile="):
                profile = Path(shlex.split(line.partition("=")[2])[0])
                break
    return read_json(profile, {})


def installed_system_message(root):
    return default_system_message(installed_profile(root))


def read_preferences(root):
    return read_json(root / "preferences.json", {})


def memory_preferences(root, profile=None):
    settings = read_preferences(root) if root is not None else {}
    if profile is None:
        profile = installed_profile(root) if root is not None and "memory" not in settings else {}
    memory = settings.get("memory", profile.get("episodic_memory", True))
    return {"memory": memory, "perception_memory": True, "neural_memory": memory, **settings}


def installed_runtime_root():
    release = Path(__file__).resolve().parents[1]
    return release.parent.parent if release.parent.name == "releases" else None


def prism_system_message(root):
    selection = settings(root)
    if selection.get("model") != "prism":
        return None
    backend = read_json(root / "state/managed-prism-backend.json", {})
    if backend.get("runtime_managed") is not True:
        return None
    actual = read_json(root / "state/prism-system-message.json", {})
    prism = selection.get("prism", {})
    token = prism.get("token_file")
    if (token and actual.get("token_file") == str(Path(token).resolve())
            and actual.get("port") == urlsplit(prism.get("url", "")).port):
        return actual.get("default")
    return None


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
        elif key in {"system_prompt", "prism_system_prompt"}:
            if value is not None and (not isinstance(value, str) or not value.strip()
                                      or len(value) > 4096 or "\0" in value):
                raise ValueError("Enter a system message of 1–4,096 characters or restore the default.")
        elif key == "dream_power":
            if value not in POWER_MODES:
                raise ValueError("Select a dreaming power policy.")
        else:
            raise ValueError(f"Unknown preference {key}.")
    previous = read_preferences(root)
    updated = previous | changes
    for key in ("system_prompt", "prism_system_prompt"):
        if updated.get(key) is None:
            updated.pop(key, None)
    if updated == previous:
        return
    path = root / "preferences.json"
    write_file(path, json.dumps(updated) + "\n")
    if restart:
        try:
            unit = SERVICE
            if "memory" in changes and prism_system_message(root) is not None:
                backend = read_json(root / "state/managed-prism-backend.json", {})
                if backend.get("portal_service") == "phosphor-prism-portal.service":
                    unit = backend["portal_service"]
            systemctl("try-restart", unit)
        except (OSError, RuntimeError, subprocess.SubprocessError):
            write_file(path, json.dumps(previous) + "\n")
            raise
    publish_runtime_event(root, {"event": "preferences_changed", "names": list(changes), "restart": restart})


def voice_profile(root, profile, *, native=False):
    if root is None:
        return profile
    settings = memory_preferences(root, profile)
    if native:
        default = default_system_message(profile)
        profile = {**profile, "system_prompt": default, "default_system_message": default}
    merge = {"volume": "playback_volume", "silence_ms": "turn_silence_ms",
             "buffer_ms": "playback_prebuffer_ms", "interrupt": "interrupt_replies",
             "echo_cancel": "echo_cancel", "memory": "episodic_memory", "system_prompt": "system_prompt",
             "direct_usb_playback": "direct_usb_playback"}
    return profile | {name: settings[key] for key, name in merge.items() if key in settings}


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    preferences = memory_preferences(root, read_json(Path(sys.argv[2]), {}))
    for field in ("microphone", "speaker", "gpu"):
        print(preferences.get(field, "-"))
    print("yes" if preferences["memory"] else "no")
    limits = resource_limits(preferences.get("resources", {"mode": "auto"}), shared_memory(root))
    print(limits.mode, limits.reserve_mib, limits.cpu_threads, limits.cache_mib, limits.microbatch)
