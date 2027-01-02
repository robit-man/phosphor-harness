"""Find and maintain the harness's own PulseAudio routes."""

import asyncio
from contextlib import ExitStack, contextmanager, suppress
import json
import os
import re
import shutil
import subprocess
from threading import RLock
import time

if __package__:
    from .voice_sources import process_start
else:
    from voice_sources import process_start


_ROUTE_LOCK = RLock()
_ACTIVE_ROUTES = set()
_ROUTE_OWNER = re.compile(r'(?:^|\s)(?:source_name|sink_name)=(phosphor_duplex_(\d+)(?:_(\d+)_(\d+))?)_(?:selected_input|input|reference)(?:\s|$)')


class AudioRouteChanged(RuntimeError):
    """A configured PulseAudio device or capture stream needs to reconnect."""


def _pactl(*arguments):
    try:
        return subprocess.check_output(["pactl", *arguments], text=True, stderr=subprocess.DEVNULL, timeout=3)
    except (OSError, subprocess.SubprocessError) as error:
        raise AudioRouteChanged("PulseAudio route is unavailable") from error


def _inventory(kind):
    return json.loads(_pactl("-f", "json", "list", kind))


def _owned_audio_modules():
    """PulseAudio's older JSON module inventory omits numeric IDs."""
    owned = []
    for line in _pactl('list', 'short', 'modules').splitlines():
        fields = line.split('\t', 2)
        if len(fields) != 3 or not fields[0].isdigit() or fields[1] not in {
                'module-remap-source', 'module-echo-cancel', 'module-null-sink'}:
            continue
        match = _ROUTE_OWNER.search(fields[2])
        if match is None:
            continue
        route, pid, birth, _ = match.groups()
        if fields[1] == 'module-null-sink' and not re.search(
                rf'(?:^|\s)sink_name={re.escape(route)}_reference(?:\s|$)', fields[2]):
            continue
        # The echo-cancel module must own both ends of its own named route.
        if fields[1] == 'module-echo-cancel' and not all(re.search(
                rf'(?:^|\s){key}={re.escape(route)}_{suffix}(?:\s|$)', fields[2])
                for key, suffix in (("source_name", "input"), ("sink_name", "output"))):
            continue
        owned.append((fields[0], fields[1], route, int(pid), int(birth) if birth else None))
    return owned


def _route_alive(route, pid, birth):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if pid == os.getpid() and route not in _ACTIVE_ROUTES:
        return False
    actual_birth = process_start(pid) if birth is not None else None
    return birth is None or actual_birth is None or actual_birth == birth


def reap_stale_echo_routes():
    """Release only this harness's routes whose recorded owner has exited."""
    with _ROUTE_LOCK:
        try:
            modules = _owned_audio_modules()
        except AudioRouteChanged:
            return 0
        removed = 0
        # Remove the dependent echo-cancellation stream before its remap input.
        for module in sorted(modules, key=lambda entry: entry[1] != 'module-echo-cancel'):
            index, _, route, pid, birth = module
            if _route_alive(route, pid, birth):
                continue
            try:
                # IDs may change after a PulseAudio/PipeWire restart. Recheck
                # the exact owner identity before unloading any module.
                if module not in _owned_audio_modules() or _route_alive(route, pid, birth):
                    continue
                _pactl('unload-module', index)
                removed += 1
            except AudioRouteChanged:
                continue
        return removed


def _new_route_name():
    pid = os.getpid()
    birth = process_start(pid)
    return f'phosphor_duplex_{pid}_{birth}_{time.monotonic_ns()}' if birth is not None else f'phosphor_duplex_{pid}'


def _usb_reconnect(configured, names):
    profile = re.sub(r"\.\d+$", "", configured)
    card, separator, _ = profile.rpartition(".")
    if not separator:
        return None
    endpoints = [(name, re.sub(r"\.\d+$", "", name)) for name in names if not name.endswith(".monitor")]
    candidates = [(name, endpoint) for name, endpoint in endpoints if endpoint.rpartition(".")[0] == card]
    same_profile = [name for name, endpoint in candidates if endpoint == profile]
    matches = same_profile or [name for name, _ in candidates]
    return matches[0] if len(matches) == 1 else None


def select_input(sources, configured, default):
    names = [source["name"] for source in sources]
    if configured is not None:
        if configured in names:
            return configured
        # PipeWire can change a USB input's profile when the device reconnects.
        # Only follow an unambiguous profile change on the same physical card.
        return _usb_reconnect(configured, names) if configured.startswith("alsa_input.usb-") else None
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
    if any(defaults[key].startswith('phosphor_duplex_') for key in ('default_source_name', 'default_sink_name')):
        if reap_stale_echo_routes():
            sources = _inventory('sources')
            defaults = json.loads(_pactl('-f', 'json', 'info'))
    default_source = defaults["default_source_name"]
    if (prefer_default and source is None and not default_source.endswith(".monitor")
            and any(item["name"] == default_source for item in sources)):
        source = default_source
    microphone = select_input(sources, source, default_source)
    speaker = sink or defaults["default_sink_name"]
    if sink and sink.startswith("alsa_output.usb-"):
        # PipeWire may renumber the endpoint or change its active profile.
        names = [item["name"] for item in _inventory("sinks")]
        if sink not in names:
            speaker = _usb_reconnect(sink, names)
            if speaker is None:
                raise AudioRouteChanged("waiting for the configured USB speaker")
    if sink and sink.startswith("bluez_output.") and sink != defaults["default_sink_name"]:
        # Bluetooth profile switches may change the sink's numeric suffix.
        prefix = sink.rsplit(".", 1)[0] + "."
        speaker = next((item["name"] for item in _inventory("sinks")
                        if item["name"].startswith(prefix)), speaker)
    if not microphone or not speaker or speaker.startswith("phosphor_duplex_"):
        raise AudioRouteChanged("waiting for the microphone and speaker")
    return microphone, speaker


def prefer_high_fidelity_output(source, sink):
    """Use an available playback profile when an independent mic is selected."""
    if not sink.startswith("bluez_output.") or source.startswith("bluez_input."):
        return source, sink
    try:
        address = sink.split(".")[1]
        card_name = "bluez_card." + address
        card = next((item for item in _inventory("cards") if item.get("name") == card_name), None)
        if card is None or not card.get("active_profile", "").startswith("headset-head-unit"):
            return source, sink
        # Do not reconfigure a Bluetooth device being used for someone else's call or playback.
        capture_ids = {item["index"] for item in _inventory("sources")
                       if item.get("name", "").startswith("bluez_input." + address + ".")}
        speaker_ids = {item["index"] for item in _inventory("sinks")
                       if item.get("name", "").startswith("bluez_output." + address + ".")}
        if any(stream.get("source") in capture_ids and not stream.get("corked", False)
               for stream in _inventory("source-outputs")):
            return source, sink
        if any(stream.get("sink") in speaker_ids and not stream.get("corked", False)
               for stream in _inventory("sink-inputs")):
            return source, sink
        profiles = [(name, value) for name, value in card.get("profiles", {}).items()
                    if name.startswith("a2dp-sink") and value.get("available") in (True, "yes")]
        if not profiles:
            return source, sink
        profile = max(profiles, key=lambda item: item[1].get("priority", 0))[0]
        _pactl("set-card-profile", card_name, profile)
        replacement = next((item["name"] for item in _inventory("sinks")
                            if item.get("name", "").startswith("bluez_output." + address + ".")), sink)
        return source, replacement
    except (AudioRouteChanged, ValueError, KeyError, IndexError, TypeError):
        # A changing audio route must never block readiness.
        return source, sink


def playback_latency_ms(sink):
    # A2DP scheduling can introduce tens of milliseconds of jitter even while
    # the native producer is keeping up. Give wireless playback a small reserve.
    return 160 if sink.startswith("bluez_output.") else 40


async def prepare_wireless_output(sink, report, *, sample_rate=24000):
    """Keep the selected A2DP transport awake during a committed voice turn."""
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            "pacat", "--playback", "--raw", f"--rate={sample_rate}", "--format=s16le",
            "--channels=1", f"--latency-msec={playback_latency_ms(sink)}",
            "--client-name=Phosphor wireless preparation", f"--device={sink}",
            stdin=asyncio.subprocess.PIPE,
        )
        # Prepare the physical transport while inference is already underway.
        # The speaker's real speech stream remains unmodified and drains separately.
        report("wireless_output_preparing")
        silence = bytes(sample_rate * 2 // 10)
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        while process.returncode is None:
            process.stdin.write(silence)
            await asyncio.wait_for(process.stdin.drain(), timeout=2)
            deadline = max(deadline + .1, loop.time())
            await asyncio.sleep(max(0, deadline - loop.time()))
    except (OSError, TimeoutError) as error:
        report("wireless_output_prepare_failed", error_type=type(error).__name__)
    finally:
        if process is not None:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.wait()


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
def _temporary_module(*arguments):
    module = _pactl("load-module", *arguments).strip()
    try:
        yield
    finally:
        with suppress(AudioRouteChanged):
            _pactl("unload-module", module)


@contextmanager
def _monitor_echo_cancel(source, sink, name):
    """Keep a private PipeWire echo canceller alive for this capture session."""
    microphone = f"{name}_input"
    args = (
        "{ monitor.mode = true audio.rate = 16000 audio.channels = 1 audio.position = [ MONO ] "
        f"capture.props = {{ node.name = {name}_capture target.object = {json.dumps(source)} }} "
        f"source.props = {{ node.name = {microphone} node.description = Phosphor }} "
        f"sink.props = {{ node.name = {name}_reference target.object = {json.dumps(sink)} "
        "stream.capture.sink = true } }"
    )
    process = subprocess.Popen(["pw-cli"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, text=True)
    try:
        process.stdin.write(f"load-module libpipewire-module-echo-cancel {args}\n")
        process.stdin.flush()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and process.poll() is None:
            if any(item["name"] == microphone for item in _inventory("sources")):
                break
            time.sleep(.05)
        else:
            raise AudioRouteChanged("PipeWire monitor echo cancellation did not start")
        yield microphone, sink
    finally:
        with suppress(BrokenPipeError):
            process.stdin.close()
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def echo_cancel(source, sink, enabled, *, channel=0, full_mix=False, direct_output=False):
    with _ROUTE_LOCK:
        reap_stale_echo_routes()
        name = _new_route_name() if enabled else None
        if name:
            _ACTIVE_ROUTES.add(name)
    if not enabled:
        yield source, sink
        return
    microphone, speaker = f"{name}_input", f"{name}_output"
    try:
        physical = next((device for device in _inventory("sources") if device["name"] == source), {})
        positions = (physical.get("channel_map") or "").split(",")
        if not 0 <= channel < len(positions) or not positions[channel]:
            raise AudioRouteChanged(f"microphone {source} has no channel {channel}; channel map: {positions}")

        with ExitStack() as modules:
            if direct_output:
                # The USB device is opened by ALSA. Keep the echo reference
                # on a private sink so only one stream reaches the hardware.
                sink = f"{name}_reference"
                modules.enter_context(_temporary_module(
                    "module-null-sink", f"sink_name={sink}", "rate=48000", "channels=1", "channel_map=mono",
                ))
            if len(positions) > 1:
                selected_source = f"{name}_selected_input"
                modules.enter_context(_temporary_module(
                    "module-remap-source", f"master={source}", f"source_name={selected_source}",
                    "channels=1", f"master_channel_map={positions[channel]}", "channel_map=mono", "remix=no",
                ))
                source = selected_source
            if full_mix and not direct_output and shutil.which("pw-cli"):
                server = json.loads(_pactl("-f", "json", "info")).get("server_name", "")
                if "PipeWire" in server:
                    try:
                        route = modules.enter_context(_monitor_echo_cancel(source, sink, name))
                    except (AudioRouteChanged, OSError):
                        pass
                    else:
                        yield route
                        return
            modules.enter_context(_temporary_module(
                "module-echo-cancel", f"source_master={source}", f"sink_master={sink}",
                f"source_name={microphone}", f"sink_name={speaker}", "aec_method=webrtc",
                "use_master_format=0", "rate=16000", "channels=1",
            ))
            yield microphone, speaker
    finally:
        with _ROUTE_LOCK:
            _ACTIVE_ROUTES.discard(name)
