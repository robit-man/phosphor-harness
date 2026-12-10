"""Use desktop session APIs for media transport, brightness and output volume."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time


MEDIA = "org.mpris.MediaPlayer2"
PLAYER = MEDIA + ".Player"
MEDIA_PATH = "/org/mpris/MediaPlayer2"
PLAYER_NAME = re.compile(r"org\.mpris\.MediaPlayer2\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*\Z")
POWER = "org.gnome.SettingsDaemon.Power"
SCREEN = POWER + ".Screen"
POWER_PATH = "/org/gnome/SettingsDaemon/Power"
SINK = "@DEFAULT_AUDIO_SINK@"
MEDIA_METHODS = {"media_play": ("Play", "CanPlay"), "media_pause": ("Pause", "CanPause"),
                 "media_next": ("Next", "CanGoNext"), "media_previous": ("Previous", "CanGoPrevious"),
                 "media_toggle": ("PlayPause", "CanControl"), "media_stop": ("Stop", "CanControl")}
ACTIONS = (*MEDIA_METHODS, "media_status", "brightness_status", "brightness_up", "brightness_down",
           "brightness_set", "volume_status", "volume_up", "volume_down", "volume_set", "mute", "unmute", "mute_toggle")

DESKTOP_CONTROL_TOOL = {"type": "function", "function": {
    "name": "desktop_controls",
    "description": "Control the computer's media players, screen brightness and speaker volume through its desktop session. "
                   "Use media_next to skip a track, media_previous to go back, and media_play or media_pause for playback. "
                   "Use media_status for the current track and playback state. An optional player name selects an app. "
                   "Brightness and volume can be read, stepped up or down, or set to a percentage. "
                   "Check effect_verified before reporting a change.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["action"], "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "player": {"type": "string", "maxLength": 128, "description": "Optional media player name from media_status."},
        "level": {"type": "integer", "minimum": 0, "maximum": 100, "description": "Percentage for brightness_set or volume_set."},
    }},
}}


class DesktopControlError(ValueError):
    """The session could not provide or verify the requested device control."""


def _run(*command):
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=4, check=True,
                                 env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.SubprocessError) as error:
        raise DesktopControlError(f"The desktop control service {command[0]} did not respond successfully.") from error
    return process.stdout.strip()


def _bus(*arguments):
    return _run("busctl", "--user", "--timeout=3s", "--no-pager", "--json=short", *arguments)


def _property(service, path, interface, name):
    return json.loads(_bus("get-property", service, path, interface, name))["data"]


def _wait_for_effect(read, matches):
    for attempt in range(6):
        if attempt:
            time.sleep(0.2)
        observed = read()
        if matches(observed):
            return observed, True
    return observed, False


def _now_playing(service):
    metadata = _property(service, MEDIA_PATH, PLAYER, "Metadata")
    data = {key: value.get("data") for key, value in metadata.items() if isinstance(value, dict)}
    return {"title": data.get("xesam:title"), "artists": data.get("xesam:artist") or [],
            "track_id": data.get("mpris:trackid"), "playback": _property(service, MEDIA_PATH, PLAYER, "PlaybackStatus")}


def _media(action, requested):
    listed = _run("busctl", "--user", "--timeout=3s", "--no-pager", "--no-legend", "list")
    services = {line.split()[0] for line in listed.splitlines() if line.strip()}
    players = {}
    for service in sorted(filter(PLAYER_NAME.fullmatch, services)):
        try:
            name = _property(service, MEDIA_PATH, MEDIA, "Identity")
            players[service] = {"player": name, "id": service.removeprefix(MEDIA + "."), **_now_playing(service)}
        except DesktopControlError:
            continue  # A player may disappear between listing and reading it.
    observed = list(players.values())
    if action == "media_status" and not requested:
        return {"ok": True, "players": observed, "count": len(observed)}
    if requested:
        matches = [service for service, info in players.items()
                   if requested.casefold() in {info["player"].casefold(), info["id"].casefold()}]
    else:
        matches = [service for service, info in players.items() if info["playback"] == "Playing"] or list(players)
    if len(matches) != 1:
        return {"ok": False, "error": "media_player_ambiguous" if matches else "media_player_unavailable",
                "players": observed, "message": "Select an available player by its name or id." if observed else
                "No controllable media player is open in this desktop session."}
    service = matches[0]
    before = players[service]
    if action == "media_status":
        return {"ok": True, **before}
    method, capability = MEDIA_METHODS[action]
    if not all(_property(service, MEDIA_PATH, PLAYER, key) for key in ("CanControl", capability)):
        return {"ok": False, "error": "media_action_unavailable", **before}
    _bus("call", service, MEDIA_PATH, PLAYER, method)
    expected = {"media_play": "Playing", "media_pause": "Paused", "media_stop": "Stopped",
                "media_toggle": "Paused" if before["playback"] == "Playing" else "Playing"}.get(action)

    def matches(after):
        if expected:
            return after["playback"] == expected
        return any(after[key] != before[key] for key in ("track_id", "title", "artists"))

    after, verified = _wait_for_effect(lambda: _now_playing(service), matches)
    return {"ok": True, "action": action, "player": before["player"], "effect_verified": verified,
            "previous_title": before["title"], **after}


def _brightness(action, level):
    def gnome():
        value = int(_property(POWER, POWER_PATH, SCREEN, "Brightness"))
        if not 0 <= value <= 100:
            raise DesktopControlError("The desktop reports no controllable screen backlight.")
        return value

    def portable():
        return int(_run("brightnessctl", "-m", "-c", "backlight").splitlines()[0].split(",")[3].removesuffix("%"))

    try:
        before = gnome()
        backend = gnome
    except DesktopControlError:
        if not shutil.which("brightnessctl"):
            raise
        before = portable()
        backend = portable
    if action == "brightness_status":
        after, verified = before, True
    else:
        target = level if action == "brightness_set" else max(0, min(100, before + (5 if action == "brightness_up" else -5)))
        if backend is gnome:
            _bus("set-property", POWER, POWER_PATH, SCREEN, "Brightness", "i", str(target))
        else:
            _run("brightnessctl", "-c", "backlight", "set", f"{target}%")
        after, verified = _wait_for_effect(backend, lambda observed: abs(observed - target) <= 1)
    return {"ok": True, "action": action, "brightness_percent": after, "previous_percent": before,
            "effect_verified": verified}


def _volume(action, level):
    wireplumber = bool(shutil.which("wpctl"))
    pulse_sink = "@DEFAULT_SINK@"

    def read():
        if wireplumber:
            reply = _run("wpctl", "get-volume", SINK)
            return round(100 * float(reply.split()[1])), "[MUTED]" in reply
        reply = _run("pactl", "get-sink-volume", pulse_sink)
        matches = re.findall(r"(\d+)%", reply)
        return int(matches[0]), _run("pactl", "get-sink-mute", pulse_sink) == "Mute: yes"

    before, muted = read()
    mute_state = {"mute": True, "unmute": False, "mute_toggle": not muted}.get(action)
    if mute_state is not None:
        value = "1" if mute_state else "0"
        if wireplumber:
            _run("wpctl", "set-mute", SINK, value)
        else:
            _run("pactl", "set-sink-mute", pulse_sink, value)
    elif action != "volume_status":
        target = level if action == "volume_set" else max(0, min(100, before + (5 if action == "volume_up" else -5)))
        if wireplumber:
            _run("wpctl", "set-volume", SINK, f"{target}%")
        else:
            _run("pactl", "set-sink-volume", pulse_sink, f"{target}%")
    if action == "volume_status":
        (after, now_muted), verified = (before, muted), True
    else:
        def matches(observed):
            return observed[1] == mute_state if mute_state is not None else abs(observed[0] - target) <= 1

        (after, now_muted), verified = _wait_for_effect(read, matches)
    return {"ok": True, "action": action, "volume_percent": after, "muted": now_muted,
            "previous_percent": before, "previously_muted": muted, "effect_verified": verified}


def desktop_control(arguments):
    action = arguments.get("action")
    level = arguments.get("level")
    player = arguments.get("player")
    if (action not in ACTIONS or action.endswith("_set") and (type(level) is not int or not 0 <= level <= 100)
            or player is not None and (not isinstance(player, str) or not player.strip())):
        return {"ok": False, "error": "ToolInputError", "message": "Choose a supported action and supply 0–100 for a set action."}
    try:
        if action.startswith("media_"):
            return _media(action, player.strip() if player else None)
        if action.startswith("brightness_"):
            return _brightness(action, level)
        return _volume(action, level)
    except (DesktopControlError, KeyError, IndexError, TypeError, ValueError) as error:
        return {"ok": False, "error": "desktop_control_unavailable", "action": action,
                "message": str(error) if isinstance(error, DesktopControlError) else "The desktop reported an unreadable state."}
