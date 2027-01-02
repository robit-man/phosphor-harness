"""Audio and deployed-path diagnostics used by the tray dialogs."""

from array import array
import json
import math
import subprocess
import sys
import wave
from io import BytesIO

if __package__:
    from .pulse_audio import _inventory, _pactl
    from .alsa_duplex import profile_record
    from .control import read_json
else:
    from pulse_audio import _inventory, _pactl
    from alsa_duplex import profile_record
    from control import read_json


VOICE_UNIT = "phosphor.service"


def audio_devices(root=None):
    direct = read_json(profile_record(root), {}) if root else {}

    def devices(kind):
        names = [(item["name"], item.get("description", item["name"])) for item in _inventory(kind)
                 if not item["name"].endswith(".monitor") and not item["name"].startswith("phosphor_duplex_")]
        reserved = direct.get("source" if kind == "sources" else "sink")
        if reserved and reserved not in dict(names):
            names.append((reserved, f"Direct ALSA · {reserved}"))
        return names

    return devices("sources"), devices("sinks")


def input_level(device, root=None):
    if root and device and read_json(profile_record(root), {}).get("source") == device:
        return float(profile_record(root).with_suffix(".level").read_text())
    device = device or _pactl("get-default-source").strip()
    if not device or device.endswith(".monitor"):
        raise ValueError("Choose a microphone input.")
    try:
        audio = subprocess.check_output(
            ["parec", "--raw", "--rate=16000", "--format=s16le", "--channels=1",
             "--latency-msec=35", "--client-name=Phosphor mic test", "--device", device],
            stderr=subprocess.DEVNULL, timeout=0.24,
        )
    except subprocess.TimeoutExpired as result:
        audio = result.output or b""
    if not audio:
        raise ValueError("The selected microphone returned no audio frames.")
    samples = array("h", audio[:len(audio) & ~1])
    if sys.byteorder != "little":
        samples.byteswap()
    return min(1, max(abs(sample) for sample in samples) / 32768)


def test_speaker(device, volume, *, direct=False, root=None):
    if volume == 0:
        raise ValueError("Raise playback volume above zero before testing the speaker.")
    audio = BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        pcm = array("h", (int(8000 * math.sin(2 * math.pi * 660 * i / 24000)
                              * math.sin(math.pi * i / 7200) ** 2) for i in range(7200)))
        if sys.byteorder != "little":
            pcm.byteswap()
        wav.writeframes(pcm.tobytes())
    if direct:
        if __package__:
            from .alsa_playback import direct_device, start_direct_player
        else:
            from alsa_playback import direct_device, start_direct_player
        reserved = read_json(profile_record(root), {}) if root else {}
        target = reserved["device"] if reserved.get("sink") == device else direct_device(device)
        player = start_direct_player(target, None, volume / 100)
        try:
            player.communicate(input=pcm.tobytes(), timeout=4)
            if player.returncode:
                raise ValueError("Direct USB playback failed. Check the selected speaker.")
        finally:
            if player.poll() is None:
                player.kill()
                player.wait(timeout=3)
        return
    command = ["paplay", f"--volume={round(volume * 65536 / 100)}"]
    if device:
        command.extend(("--device", device))
    subprocess.run(command, input=audio.getvalue(), capture_output=True, check=True, timeout=4)


def voice_events(*, since=None, count=120):
    command = ["journalctl", "--user", "--no-pager", "-u", VOICE_UNIT, "-o", "cat", "-n", str(count)]
    if since is not None:
        command.extend(("--since", f"@{since:.6f}"))
    raw = subprocess.check_output(command, text=True, timeout=4)
    for line in raw.splitlines():
        if line.startswith("{"):
            try:
                value = json.loads(line)
                if isinstance(value, dict):
                    yield value
            except ValueError:
                continue


def active_audio():
    route = None
    for event in voice_events(count=180):
        phase = event.get("event")
        if phase == "listening" and event.get("source") and event.get("sink"):
            route = event["source"], event["sink"]
        elif phase == "microphone_reconnecting":
            route = None
    return route


def voice_check(since):
    detected = committed = played = False
    failure = None
    for event in voice_events(since=since):
        name = event.get("event") or event.get("type")
        if name in {"speech_detected", "client.speech_detected"}:
            detected, committed, played = True, False, False
            failure = None
        elif name in {"turn_committed", "input.committed"}:
            detected = committed = True
            failure = None
        elif name in {"first_non_silent_pcm", "client.playback_drained"} and committed:
            played = True
        elif name == "microphone_reconnecting":
            failure = "The microphone disconnected or changed."
        elif name == "turn_failed" or (name == "response.done" and event.get("status") != "ok"):
            failure = {"PlaybackPipeClosed": "The speaker stream closed before playback.",
                       "NoIntelligibleSpeech": "Phosphor could not understand the speech."}.get(
                event.get("error_type"), "The accepted turn did not finish successfully."
            )
        elif name in {"response.cancel", "barge_in"}:
            failure = "The reply was interrupted."
    return detected, committed, played, failure


def gpu_devices():
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    devices = []
    for row in rows.splitlines():
        fields = [value.strip() for value in row.split(",")]
        if len(fields) != 4:
            continue
        uuid, name, memory, capability = fields
        try:
            memory_mib = int(memory)
            compute_capability = float(capability)
        except ValueError:
            # Integrated GPUs can report no dedicated memory. They use the
            # automatic device selection instead of this discrete GPU list.
            continue
        if memory_mib >= 16000 and compute_capability >= 8:
            devices.append((uuid, name, memory_mib, capability))
    return devices
