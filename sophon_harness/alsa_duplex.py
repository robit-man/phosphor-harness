"""Reserve a paired USB speech array for direct ALSA capture and playback."""

from contextlib import contextmanager
from pathlib import Path
import json
import shutil

if __package__:
    from .control import read_json, write_file
    from .pulse_audio import AudioRouteChanged, _inventory, _pactl, _usb_reconnect
else:
    from control import read_json, write_file
    from pulse_audio import AudioRouteChanged, _inventory, _pactl, _usb_reconnect


def profile_record(root):
    return Path(root) / "state" / "alsa-duplex.json"


def installed_route(root, source, sink):
    """An in-place upgrade can inspect the active array while its desktop profile is off."""
    saved = read_json(profile_record(root), {})
    if not saved or not (Path(root) / "state" / "voice.ready").is_file():
        return None
    # The reservation records the current endpoints. The installer arguments
    # may still name the same card's earlier profile or instance.
    requested = ((source, saved["source"]), (sink, saved["sink"]))
    if any(configured and configured != active and _usb_reconnect(configured, [active]) is None
           for configured, active in requested):
        return None
    if not any(item["name"] == saved["card"] and item["active_profile"] == "off" for item in _inventory("cards")):
        return None
    return saved["source"], saved["sink"], 6


def restore_profile(root):
    """Recover after normal exit, service termination or an interrupted startup."""
    record = profile_record(root)
    saved = read_json(record, {})
    if not saved:
        return
    card = next((item for item in _inventory("cards") if item["name"] == saved["card"]), None)
    if card is None:
        return
    if card["active_profile"] == "off":
        if saved["profile"] not in card["profiles"]:
            raise AudioRouteChanged("Waiting for the selected USB card profile")
        _pactl("set-card-profile", card["name"], saved["profile"])
    record.unlink(missing_ok=True)
    record.with_suffix(".level").unlink(missing_ok=True)


def duplex_card(source, sink, channels, channel):
    """Only an explicitly selected, paired six-channel ReSpeaker has the loopback ABI."""
    if channels != 6 or channel != 0 or "respeaker" not in source.casefold() or not source.startswith("alsa_input.usb-"):
        return None
    if not sink.startswith("alsa_output.usb-"):
        return None

    def properties(kind, name):
        return next((item["properties"] for item in _inventory(kind) if item["name"] == name), {})

    mic = properties("sources", source)
    output = properties("sinks", sink)
    card = mic.get("device.name", "")
    if (not card.startswith("alsa_card.usb-") or card != output.get("device.name") or not mic.get("alsa.id")
            or mic.get("alsa.id") != output.get("alsa.id") or mic.get("alsa.device") != output.get("alsa.device")):
        return None
    return next((item for item in _inventory("cards") if item["name"] == card), None)


@contextmanager
def reserve_card(root, card, source, sink, device):
    """Release the desktop PCM handles only for the selected array."""
    if not shutil.which("arecord"):
        raise AudioRouteChanged("Direct USB duplex requires arecord from alsa-utils.")
    from .alsa_echo import HardwareEcho

    try:
        echo = HardwareEcho()
    except OSError as error:
        raise AudioRouteChanged(f"Direct USB duplex needs SpeexDSP: {error}") from error
    try:
        profile = card["active_profile"]
        if profile == "off" or profile not in card["profiles"]:
            raise AudioRouteChanged("USB card profile changed before capture")
        write_file(profile_record(root), json.dumps({
            "card": card["name"], "profile": profile, "source": source, "sink": sink, "device": device,
        }))
        try:
            _pactl("set-card-profile", card["name"], "off")
            yield echo
        finally:
            restore_profile(root)
    finally:
        echo.close()
