"""Find and maintain the harness's own PulseAudio routes."""

from contextlib import contextmanager, suppress
import json
import os
import subprocess


class AudioRouteChanged(RuntimeError):
    """A configured PulseAudio device or capture stream needs to reconnect."""


def _pactl(*arguments):
    try:
        return subprocess.check_output(["pactl", *arguments], text=True, stderr=subprocess.DEVNULL, timeout=3)
    except (OSError, subprocess.SubprocessError) as error:
        raise AudioRouteChanged("PulseAudio route is unavailable") from error


def _inventory(kind):
    return json.loads(_pactl("-f", "json", "list", kind))


def select_input(sources, configured, default):
    names = [source["name"] for source in sources]
    if configured is not None:
        return configured if configured in names else None
    physical = [name for name in names if not name.endswith(".monitor") and (
        name.startswith(("alsa_input.", "bluez_input."))
    )]
    respeakers = [name for name in physical if "respeaker" in name.casefold()]
    preferred = respeakers or physical
    if default in preferred:
        return default
    return next(iter(preferred), None)


def select_devices(source, sink, sources=None, *, prefer_default=False):
    if sources is None:
        sources = _inventory("sources")
    defaults = json.loads(_pactl("-f", "json", "info"))
    default_source = defaults["default_source_name"]
    if prefer_default and source is None and not default_source.endswith(".monitor"):
        source = default_source
    microphone = select_input(sources, source, default_source)
    speaker = sink or defaults["default_sink_name"]
    if not microphone or not speaker or speaker.startswith("phosphor_duplex_"):
        raise AudioRouteChanged("waiting for the microphone and speaker")
    return microphone, speaker


def restore_capture(pid, name, sources=None):
    if sources is None:
        sources = _inventory("sources")
    target = next((source["index"] for source in sources if source["name"] == name), None)
    capture = next((stream for stream in _inventory("source-outputs")
                    if stream.get("properties", {}).get("application.process.id") == str(pid)), None)
    if target is None or capture is None:
        raise AudioRouteChanged("the microphone stream disappeared")
    if capture["source"] == target:
        return False
    _pactl("move-source-output", str(capture["index"]), name)
    return True


@contextmanager
def echo_cancel(source, sink, enabled):
    if not enabled:
        yield source, sink
        return
    name = f"phosphor_duplex_{os.getpid()}"
    microphone, speaker = f"{name}_input", f"{name}_output"
    module = _pactl("load-module", "module-echo-cancel", f"source_master={source}", f"sink_master={sink}",
                    f"source_name={microphone}", f"sink_name={speaker}", "aec_method=webrtc",
                    "use_master_format=0", "rate=16000", "channels=1").strip()
    try:
        yield microphone, speaker
    finally:
        with suppress(AudioRouteChanged):
            _pactl("unload-module", module)
