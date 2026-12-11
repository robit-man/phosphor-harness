"""Use desktop session APIs for media transport, brightness and output volume."""

from __future__ import annotations

import json
import math
import os
from array import array
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, mkdtemp
import time
from urllib.parse import urlsplit
import wave

from .computer_errors import ComputerError
from .desktop_windows import QUADRANTS, manage_window

MEDIA = "org.mpris.MediaPlayer2"
PLAYER = MEDIA + ".Player"
MEDIA_PATH = "/org/mpris/MediaPlayer2"
PLAYER_NAME = re.compile(r"org\.mpris\.MediaPlayer2\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*\Z")
POWER = "org.gnome.SettingsDaemon.Power"
SCREEN = POWER + ".Screen"
POWER_PATH = "/org/gnome/SettingsDaemon/Power"
UPOWER = "org.freedesktop.UPower"
KEYBOARD_LIGHT = UPOWER + ".KbdBacklight"
KEYBOARD_PATH = "/org/freedesktop/UPower/KbdBacklight"
SINK = "@DEFAULT_AUDIO_SINK@"
MEDIA_METHODS = {"media_play": ("Play", "CanPlay"), "media_pause": ("Pause", "CanPause"),
                 "media_next": ("Next", "CanGoNext"), "media_previous": ("Previous", "CanGoPrevious"),
                 "media_toggle": ("PlayPause", "CanControl"), "media_stop": ("Stop", "CanControl")}
KEYBOARD_ACTIONS = tuple("keyboard_brightness_" + suffix for suffix in ("status", "up", "down", "set", "toggle"))
ACTIONS = (*MEDIA_METHODS, "media_status", "media_shuffle", "media_open_link", "audio_generate", "audio_info", "audio_play",
           "window_status", "window_focus", "window_place", "window_close",
           "application_status", "application_open",
           "capabilities",
           *KEYBOARD_ACTIONS,
           "brightness_status", "brightness_up", "brightness_down",
           "brightness_set", "volume_status", "volume_up", "volume_down", "volume_set", "mute", "unmute", "mute_toggle")

DESKTOP_CONTROL_TOOL = {"type": "function", "function": {
    "name": "desktop_controls",
    "description": "Control media, window placement, display and keyboard brightness, and speaker volume. "
                   "Use capabilities to see the controls the active system exposes. "
                   "Use media_next to skip a track, media_previous to go back, and media_play or media_pause for playback. "
                   "Use media_status for the current track, album, playback, and shuffle state. "
                   "Use media_shuffle with enabled true or false. An optional player name selects an app. "
                   "Use media_open_link to open a catalog page obtained from web_search in a compatible desktop player. "
                   "Supply the observed URL and the player name, then verify the opened item in the app. "
                   "Use audio_generate to create a new mono WAV tone at a specified frequency and duration. "
                   "If no destination was requested, omit path and use the new file path from its receipt. "
                   "Use audio_info to read the duration and format of a local audio file. Use audio_play to play a short "
                   "audio file once through the current speaker and wait for completion. Supply its absolute path. "
                   "Use window_status for window IDs, geometry and known tiling shortcuts. "
                   "Use window_focus for the intended app, window_place to position it, or window_close to request a graceful close. "
                   "Use application_status to discover installed apps by name or MIME type, and application_open to launch a listed app by ID. "
                   "Give application_open an absolute file path to open that file in the selected app. "
                   "Brightness and volume can be read, stepped up or down, or set to a percentage. "
                   "Check effect_verified before reporting a change.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["action"], "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "player": {"type": "string", "maxLength": 128, "description": "Optional media player name from media_status."},
        "enabled": {"type": "boolean", "description": "Requested shuffle state for media_shuffle."},
        "url": {"type": "string", "maxLength": 4096, "description": "Observed HTTPS catalog link for media_open_link."},
        "path": {"type": "string", "maxLength": 4096,
                 "description": "Absolute file to open with application_open, or a WAV path for audio_generate, audio_info or audio_play."},
        "frequency_hz": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 24000,
                         "description": "Frequency of the generated tone in hertz."},
        "duration_seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 60},
        "window": {"type": "string", "maxLength": 180, "description": "Window ID or app name from window_status."},
        "application": {"type": "string", "maxLength": 180,
                        "description": "Name query for application_status, or an installed ID for application_open."},
        "mime_type": {"type": "string", "maxLength": 128, "description": "Optional file MIME type for application_status."},
        "quadrant": {"type": "string", "enum": list(QUADRANTS), "description": "Destination for window_place."},
        "level": {"type": "integer", "minimum": 0, "maximum": 100, "description": "Percentage for a brightness or volume set action."},
        "device": {"type": "string", "maxLength": 180, "description": "Keyboard backlight ID from capabilities, if multiple are exposed."},
    }},
}}


class DesktopControlError(ValueError):
    """The session could not provide or verify the requested device control."""


def _run(*command, timeout=4):
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True,
                                 env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.SubprocessError) as error:
        raise DesktopControlError(f"The desktop control service {command[0]} did not respond successfully.") from error
    return process.stdout.strip()


def _audio_file(action, filename, tool_timeout):
    path = Path(filename)
    if not path.is_absolute() or not path.is_file():
        raise DesktopControlError("Supply the absolute path of an existing audio file. For a workspace file, use the shell receipt's cwd.")
    probe = json.loads(_run("ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "a:0",
                            "-show_entries", "stream=codec_name,sample_rate,channels:format=duration", "-of", "json", str(path)))
    if not probe.get("streams"):
        raise DesktopControlError("The file has no readable audio stream.")
    stream = probe["streams"][0]
    duration = float(probe.get("format", {}).get("duration", "nan"))
    if not math.isfinite(duration) or duration <= 0:
        raise DesktopControlError("The audio file has no finite, positive duration.")
    result = {"ok": True, "action": action, "path": str(path), "duration_seconds": duration,
              "sample_rate": int(stream["sample_rate"]), "channels": stream["channels"], "codec": stream["codec_name"]}
    if action == "audio_play":
        if duration + 6 >= tool_timeout:
            raise DesktopControlError("The file exceeds this tool call's time budget. Open it in the desktop media player instead.")
        sink = _run("pactl", "get-default-sink")
        _run("paplay", "--client-name=Phosphor audio file", "--device", sink, "--volume=65536", str(path),
             timeout=duration + 2)
        result.update(sink=sink, playback="completed", effect_verified=True)
    return result


def _generate_tone(filename, frequency, duration):
    rate = 48_000
    if (type(frequency) not in {int, float} or not 0 < frequency < rate / 2
            or type(duration) not in {int, float} or not 0 < duration <= 60):
        raise DesktopControlError("Give a frequency below 24,000 hertz and a positive duration up to 60 seconds.")
    path = Path(filename) if filename else Path(mkdtemp(prefix="phosphor-audio-")) / "tone.wav"
    if not path.is_absolute() or path.suffix.casefold() != ".wav" or not path.parent.is_dir():
        raise DesktopControlError("Choose an absolute .wav path in an existing writable directory.")
    count = max(1, round(rate * duration))
    phase = math.tau * frequency / rate
    fade = min(count // 2, rate // 100)
    samples = array("h", (round(8191 * math.sin(phase * frame) * min(1, frame / fade, (count - 1 - frame) / fade))
                          for frame in range(count))) if fade else array("h", [0]) * count
    if sys.byteorder != "little":
        samples.byteswap()
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".phosphor-tone-") as output:
            with wave.open(output, "wb") as wav:
                wav.setparams((1, 2, rate, count, "NONE", "not compressed"))
                wav.writeframes(samples.tobytes())
            output.flush()
            os.link(output.name, path)
    except FileExistsError as error:
        raise DesktopControlError("That WAV file already exists. Choose a new path.") from error
    except wave.Error as error:
        raise DesktopControlError("The WAV encoder could not save the tone.") from error
    return {"ok": True, "action": "audio_generate", "path": str(path), "frequency_hz": frequency,
            "duration_seconds": count / rate, "sample_rate": rate, "channels": 1, "effect_verified": True}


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
    artists = data.get("xesam:artist") or []
    return {"title": data.get("xesam:title"), "artists": [artists] if isinstance(artists, str) else artists,
            "album": data.get("xesam:album"), "uri": data.get("xesam:url"), "track_id": data.get("mpris:trackid"),
            "playback": _property(service, MEDIA_PATH, PLAYER, "PlaybackStatus")}


def _media(action, requested, enabled, url=None):
    listed = _run("busctl", "--user", "--timeout=3s", "--no-pager", "--no-legend", "list")
    services = {line.split()[0] for line in listed.splitlines() if line.strip()}
    players = {}
    def shuffle(service):
        try:
            value = _property(service, MEDIA_PATH, PLAYER, "Shuffle")
            return value if isinstance(value, bool) else None
        except (DesktopControlError, KeyError, ValueError):
            return None

    for service in sorted(filter(PLAYER_NAME.fullmatch, services)):
        try:
            name = _property(service, MEDIA_PATH, MEDIA, "Identity")
            players[service] = {"player": name, "id": service.removeprefix(MEDIA + "."), **_now_playing(service)}
            if action in {"media_status", "media_shuffle"}:
                players[service]["shuffle"] = shuffle(service)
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
    if action == "media_open_link":
        page = urlsplit(url)
        parts = page.path.strip("/").split("/")
        if (page.scheme != "https" or not page.hostname or page.username is not None or page.port is not None
                or len(parts) != 2 or not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in parts)):
            raise DesktopControlError("Use a catalog link with a type and item identifier in its path.")
        schemes = _property(service, MEDIA_PATH, MEDIA, "SupportedUriSchemes")
        matching = set(schemes) & set(page.hostname.split("."))
        matching -= {"http", "https", "file", "data", "javascript"}
        if len(matching) != 1:
            raise DesktopControlError("This catalog link does not match a native URI scheme reported by the selected player.")
        scheme = next(iter(matching))
        _run("gio", "open", ":".join([scheme, *parts]))
        return {"ok": True, "action": action, "player": before["player"], "url": url, "launch_requested": True,
                "next": "Inspect the opened item in the player and verify its playback separately."}
    if action == "media_shuffle":
        if before["shuffle"] is None or not _property(service, MEDIA_PATH, PLAYER, "CanControl"):
            return {"ok": False, "error": "media_shuffle_unavailable", **before,
                    "message": "The player does not expose shuffle control. Inspect its desktop controls."}
        if before["shuffle"] != enabled:
            _bus("set-property", service, MEDIA_PATH, PLAYER, "Shuffle", "b", "true" if enabled else "false")
        observed, verified = _wait_for_effect(lambda: shuffle(service), lambda value: value is enabled)
        return {"ok": True, "action": action, **before, "shuffle": observed, "effect_verified": verified}
    method, capability = MEDIA_METHODS[action]
    if not all(_property(service, MEDIA_PATH, PLAYER, key) for key in ("CanControl", capability)):
        return {"ok": False, "error": "media_action_unavailable", **before}
    _bus("call", service, MEDIA_PATH, PLAYER, method)
    expected = {"media_play": {"Playing"}, "media_pause": {"Paused"}, "media_stop": {"Stopped", "Paused"},
                "media_toggle": {"Paused", "Stopped"} if before["playback"] == "Playing" else {"Playing"}}.get(action)

    def matches(after):
        if expected:
            return after["playback"] in expected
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


def _power_call(path, interface, method, *args):
    output = _run("busctl", "--system", "--timeout=2s", "--json=short", "call", UPOWER, path, interface, method, *args)
    if output:
        reply = json.loads(output)["data"]
        return reply[0]


def _keyboard_devices():
    try:
        paths = _power_call("/org/freedesktop/UPower", UPOWER, "EnumerateKbdBacklights")
    except (DesktopControlError, KeyError, IndexError, ValueError):
        paths = [KEYBOARD_PATH]
    devices = {}
    for path in paths or []:
        try:
            maximum = int(_power_call(path, KEYBOARD_LIGHT, "GetMaxBrightness"))
        except (DesktopControlError, KeyError, IndexError, TypeError, ValueError):
            continue
        if maximum > 0:
            devices[path.rsplit("/", 1)[-1]] = (path, maximum)
    if devices:
        return devices
    for path in Path("/sys/class/leds").glob("*kbd_backlight*"):
        try:
            maximum = int((path / "max_brightness").read_text())
        except (OSError, ValueError):
            continue
        if maximum > 0:
            devices[path.name] = (path, maximum)
    return devices


def _keyboard_brightness(action, level, device):
    devices = _keyboard_devices()
    if device is None and len(devices) == 1:
        device = next(iter(devices))
    if device not in devices:
        return {"ok": False, "error": "keyboard_backlight_unavailable" if not devices else "keyboard_backlight_ambiguous",
                "devices": list(devices), "message": "Select an exposed keyboard backlight ID." if devices
                else "Linux does not expose a controllable keyboard backlight in this session."}
    path, maximum = devices[device]

    def read():
        if isinstance(path, Path):
            return int((path / "brightness").read_text())
        return int(_power_call(path, KEYBOARD_LIGHT, "GetBrightness"))

    before = read()
    step = max(1, round(maximum / 10))
    target = {"keyboard_brightness_up": min(maximum, before + step),
              "keyboard_brightness_down": max(0, before - step),
              "keyboard_brightness_set": round(maximum * (level or 0) / 100),
              "keyboard_brightness_toggle": 0 if before else maximum}.get(action, before)
    if target != before:
        if isinstance(path, Path):
            if shutil.which("brightnessctl"):
                _run("brightnessctl", "-c", "leds", "-d", path.name, "set", str(target))
            else:
                (path / "brightness").write_text(str(target))
        else:
            _power_call(path, KEYBOARD_LIGHT, "SetBrightness", "i", str(target))
    after, verified = _wait_for_effect(read, lambda value: value == target)
    return {"ok": True, "action": action, "device": device, "brightness_percent": round(after * 100 / maximum),
            "hardware_level": after, "maximum_level": maximum, "effect_verified": verified}


def _capabilities():
    result = {"ok": True, "action": "capabilities", "function_keys": [f"F{n}" for n in range(1, 13)],
              "keyboard_backlights": list(_keyboard_devices())}
    for name, query in (("media_players", lambda: _media("media_status", None, None)["players"]),
                        ("display_brightness", lambda: _brightness("brightness_status", None)["brightness_percent"]),
                        ("speaker_volume", lambda: _volume("volume_status", None)["volume_percent"])):
        try:
            result[name] = query()
        except (DesktopControlError, KeyError, IndexError, ValueError):
            result[name] = None
    return result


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


def desktop_control(arguments, *, tool_timeout=35):
    action = arguments.get("action")
    level = arguments.get("level")
    player = arguments.get("player")
    enabled = arguments.get("enabled")
    window = arguments.get("window")
    quadrant = arguments.get("quadrant")
    device = arguments.get("device")
    filename = arguments.get("path")
    url = arguments.get("url")
    application = arguments.get("application")
    mime_type = arguments.get("mime_type")
    if action == "application_open" and (
        not isinstance(application, str) or not application.endswith(".desktop")
        or application.startswith(".") or "/" in application
    ):
        return {"ok": False, "error": "ToolInputError",
                "message": "Use the installed .desktop ID returned by application_status as application."}
    if (action not in ACTIONS or action.endswith("_set") and (type(level) is not int or not 0 <= level <= 100)
            or action == "media_shuffle" and type(enabled) is not bool
            or action == "media_open_link" and (not isinstance(url, str) or not url)
            or action in {"audio_info", "audio_play"} and (not isinstance(filename, str) or not filename)
            or action in {"audio_generate", "application_open"} and filename is not None
            and (not isinstance(filename, str) or not filename)
            or action in {"window_focus", "window_place", "window_close"} and not window
            or action == "window_place" and quadrant not in QUADRANTS
            or application is not None and (not isinstance(application, str) or not application.strip())
            or mime_type is not None and (not isinstance(mime_type, str) or not mime_type.strip())
            or window is not None and (not isinstance(window, str) or not window.strip())
            or device is not None and (not isinstance(device, str) or not device.strip())
            or player is not None and (not isinstance(player, str) or not player.strip())):
        return {"ok": False, "error": "ToolInputError", "message": "Choose an action and supply its required arguments."}
    try:
        if action == "capabilities":
            return _capabilities()
        if action in KEYBOARD_ACTIONS:
            return _keyboard_brightness(action, level, device.strip() if device else None)
        if action.startswith("window_"):
            from .computer import _run as run_input

            return manage_window(action, window.strip() if window else None, quadrant, run_input)
        if action.startswith("application_"):
            helper = Path(__file__).with_name("desktop_applications.py")
            return json.loads(_run("/usr/bin/python3", str(helper), action, application or "", mime_type or "",
                                   filename if action == "application_open" and filename else "",
                                   timeout=12 if action == "application_open" else 4))
        if action.startswith("media_"):
            return _media(action, player.strip() if player else None, enabled, url)
        if action == "audio_generate":
            return _generate_tone(filename, arguments.get("frequency_hz"), arguments.get("duration_seconds"))
        if action in {"audio_info", "audio_play"}:
            return _audio_file(action, filename, tool_timeout)
        if action.startswith("brightness_"):
            return _brightness(action, level)
        return _volume(action, level)
    except (ComputerError, DesktopControlError, OSError, KeyError, IndexError, TypeError, ValueError) as error:
        return {"ok": False, "error": "desktop_control_unavailable", "action": action,
                "message": str(error) if isinstance(error, (ComputerError, DesktopControlError))
                else "The desktop reported an unreadable state."}
