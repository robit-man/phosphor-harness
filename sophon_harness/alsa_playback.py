"""Direct USB playback with an optional private echo reference."""

from array import array
from contextlib import ExitStack, suppress
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys


def direct_device(sink):
    if __package__:
        from .pulse_audio import AudioRouteChanged, _inventory
    else:
        from pulse_audio import AudioRouteChanged, _inventory

    if not shutil.which("aplay"):
        raise AudioRouteChanged("Direct USB playback requires aplay from alsa-utils.")
    selected = next((item for item in _inventory("sinks") if item["name"] == sink), {})
    properties = selected.get("properties", {})
    card = properties.get("alsa.id", "")
    device = str(properties.get("alsa.device", ""))
    if (not sink.startswith("alsa_output.usb-") or not re.fullmatch(r"[a-zA-Z0-9_-]+", card)
            or not device.isdecimal()):
        raise AudioRouteChanged("The selected USB output has no stable ALSA card and device IDs.")
    return f"plughw:CARD={card},DEV={device}"


class DirectPlayer(subprocess.Popen):
    def kill(self):
        # An interruption must also stop aplay and the reference stream.
        if self.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(self.pid, signal.SIGKILL)


def start_direct_player(device, reference, gain):
    return DirectPlayer([sys.executable, str(Path(__file__).resolve()), device, reference or "", str(gain)],
                        stdin=subprocess.PIPE, start_new_session=True)


def _pipe(stack, command):
    child = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE, bufsize=0))
    # Keep the hardware and echo reference within one small block of each other.
    fcntl.fcntl(child.stdin, fcntl.F_SETPIPE_SZ, 4096)
    return child


def _copy(source, speaker, reference, gain):
    missed = 0
    while block := source.read1(4096):
        if gain != 1.0:
            samples = array("h", block)
            block = array("h", (round(sample * gain) for sample in samples)).tobytes()
        speaker.write(block)
        if reference is not None:
            # An echo reference is best-effort. Never block the hardware
            # writer behind a stalled PulseAudio or PipeWire graph.
            try:
                if reference.write(block) != len(block):
                    missed += 1
            except BlockingIOError:
                missed += 1
            except BrokenPipeError:
                missed += 1
                reference = None
    if missed:
        print(f"Phosphor echo reference missed {missed} blocks", file=sys.stderr, flush=True)


def play(device, reference, gain):
    with ExitStack() as stack:
        speaker = _pipe(stack, [
            "aplay", "-D", device, "--buffer-time=200000", "--period-time=20000",
            "-t", "raw", "-f", "S16_LE", "-r", "24000", "-c", "1",
        ])
        echo = None
        if reference:
            echo = _pipe(stack, [
                "pacat", "--raw", "--playback", "--device", reference, "--rate=24000",
                "--format=s16le", "--channels=1", "--latency-msec=65", "--client-name=Phosphor echo reference",
            ])
            os.set_blocking(echo.stdin.fileno(), False)
        _copy(sys.stdin.buffer, speaker.stdin, echo.stdin if echo else None, gain)
        speaker.stdin.close()
        if echo:
            echo.stdin.close()
        status = speaker.wait()
        if echo:
            try:
                echo.wait(timeout=1)
            except subprocess.TimeoutExpired:
                echo.kill()
                echo.wait(timeout=2)
        return status


if __name__ == "__main__":
    raise SystemExit(play(sys.argv[1], sys.argv[2], float(sys.argv[3])))
