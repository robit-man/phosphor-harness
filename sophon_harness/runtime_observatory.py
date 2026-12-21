"""Bounded local telemetry for the desktop activity scope."""

import json
import hashlib
import os
from pathlib import Path
import subprocess
from threading import Lock
import time


CHANNELS = ("INPUT", "HEARD", "INFERENCE", "TOOLS", "TASKS", "SAID", "VOICE")
EVENT_CHANNEL = {
    "speech_detected": "INPUT", "draft_started": "INPUT", "draft_revised": "INPUT",
    "turn_committed": "INPUT", "input.committed": "INPUT", "voice_transcript": "HEARD",
    "voice_model_started": "INFERENCE", "voice_model_timing": "INFERENCE", "voice_model_request": "INFERENCE",
    "tool_call": "TOOLS", "tool_result": "TOOLS", "tool_dispatch": "TOOLS", "tool_dispatch_end": "TOOLS", "task_resumed": "TASKS",
    "interruption_disposition": "TASKS", "barge_in": "TASKS", "turn_failed": "TASKS",
    "turn_complete": "TASKS", "turn_ignored": "TASKS", "voice_reply_prepared": "SAID", "first_generated_pcm": "SAID",
    "first_non_silent_pcm": "SAID", "progress_voice": "SAID", "voice_speech_failed": "SAID",
    "voice_ready": "VOICE", "listening": "VOICE", "microphone_reconnecting": "VOICE",
    "audio_route_followed": "VOICE", "wireless_output_preparing": "VOICE",
    "wireless_output_prepare_failed": "VOICE", "client.playback_opened": "SAID",
    "client.playback_drained": "VOICE", "client.playback_aborted": "VOICE",
    "prism_unavailable": "VOICE", "echo_cancel_unavailable": "VOICE", "session.ready": "VOICE",
    "client.speech_detected": "INPUT", "input.staged": "INPUT", "input.rejected": "INPUT",
    "response.tool.call": "TOOLS", "tool.result": "TOOLS", "response.text.final": "SAID",
    "client.first_pcm_received": "SAID", "response.speech_error": "SAID",
    "response.cancel": "TASKS", "response.done": "TASKS",
}
# The adapter scope allocates more horizontal space to current traffic and
# progressively compresses older traffic. These are its normalized ruler stops.
TIME_MARKS = tuple((mark - 70) / 506 for mark in (70, 245, 366, 426, 576))
TIME_WINDOWS = {60: (60, 25, 6, 2, 0), 300: (300, 120, 30, 10, 0),
                600: (600, 240, 60, 20, 0), 900: (900, 360, 90, 30, 0)}


def time_position(age, window):
    age = min(window, max(0, age))
    for index, (older, newer) in enumerate(zip(TIME_WINDOWS[window], TIME_WINDOWS[window][1:])):
        if newer <= age <= older:
            left, right = TIME_MARKS[index:index + 2]
            return right + (left - right) * (age - newer) / (older - newer)
    return 1.0


def annotation_life(age):
    def smooth(value):
        value = max(0, min(1, value))
        return value * value * (3 - 2 * value)

    if age < 0 or age >= 12.2:
        return 0.0, 0.0
    birth = smooth(age / .65)
    expansion = 1 - smooth((age - 2.5) / 2.4)
    alpha = 1 - smooth((age - 10.1) / 2.1)
    return expansion * birth, alpha * birth


MAX_BYTES = 512 * 1024
_EVENT_LOCK = Lock()


def event_packet(fields, timestamp=None):
    event = fields.get("event")
    if event not in EVENT_CHANNEL:
        return None
    channel = EVENT_CHANNEL[event]
    if event in {"voice_model_started", "voice_model_timing"}:
        if fields.get("stage") in {"multimodal", "acoustic_evidence", "encode"}:
            channel = "HEARD"
        elif fields.get("stage") == "interruption_disposition":
            channel = "TASKS"
    packet = {"time": time.time() if timestamp is None else timestamp,
              "event": event, "channel": channel}
    for key in ("generation", "elapsed_s", "after_turn_commit_s", "prompt_tokens", "completion_tokens",
                "http_status", "prior_receipts", "completed_receipts", "retained_turns", "speaker_stream",
                "received_pcm_bytes", "submitted_pcm_bytes"):
        value = fields.get(key)
        if type(value) in (int, float, bool):
            packet[key] = value
    for key in ("stage", "action", "name", "status", "error_type", "error_code", "phase", "request_id", "call_id"):
        value = fields.get(key)
        if isinstance(value, str) and len(value) <= 90 and all(c.isalnum() or c in "_-." for c in value):
            packet[key] = value
    if isinstance(fields.get("names"), list):
        packet["names"] = [name for name in fields["names"][:12]
                           if isinstance(name, str) and len(name) <= 90 and name.isidentifier()]
    return packet


def publish_runtime_event(root, fields):
    if root is None or (packet := event_packet(fields)) is None:
        return
    path = root / "state/runtime-observatory.jsonl"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _EVENT_LOCK:
        if path.exists() and path.stat().st_size >= MAX_BYTES:
            path.replace(path.with_suffix(".previous"))
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as stream:
            stream.write(json.dumps(packet, separators=(",", ":")) + "\n")


def read_events(root, seconds=900):
    cutoff = time.time() - seconds
    events = []
    path = root / "state/runtime-observatory.jsonl"
    for source in (path.with_suffix(".previous"), path):
        try:
            with source.open() as stream:
                for line in stream:
                    try:
                        packet = json.loads(line)
                        if packet["time"] >= cutoff and packet["channel"] in CHANNELS:
                            events.append(packet)
                    except (ValueError, KeyError, TypeError):
                        continue
        except FileNotFoundError:
            pass
    if not events:
        # Existing installations may have only systemd journal events until the updated voice service loads.
        try:
            journal = subprocess.run(["journalctl", "--user", "--no-pager", "-u", "phosphor.service",
                                      "--since", f"{seconds} seconds ago", "-n", "400", "-o", "json"],
                                     capture_output=True, text=True, timeout=2, check=False)
            for line in journal.stdout.splitlines():
                try:
                    row = json.loads(line)
                    fields = json.loads(row["MESSAGE"])
                    packet = event_packet(fields, int(row["__REALTIME_TIMESTAMP"]) / 1_000_000)
                    if packet is not None:
                        events.append(packet)
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
        except (OSError, subprocess.SubprocessError):
            pass
    return sorted(events, key=lambda event: event["time"])[-1600:]


def prism_backend_events(root, seconds=900):
    """Read the managed native backend's observed audio, prefill and decode clocks."""
    path = root / "prism-managed-backend/model.log"
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - MAX_BYTES))
            lines = stream.read(MAX_BYTES).splitlines()
    except OSError:
        return []
    offset = time.time() - time.monotonic()
    cutoff = time.time() - seconds
    packets = []
    phases = {}

    def emit(event, row, stage, phase, timestamp, key, **extra):
        if not isinstance(timestamp, int):
            return
        wall = offset + timestamp / 1e9
        if wall < cutoff or wall > time.time() + 1:
            return
        fields = {"event": event, "stage": stage, "phase": phase, "generation": row.get("generation"),
                  "request_id": key, **extra}
        packet = event_packet(fields, wall)
        if packet is not None:
            packet["origin"] = "prism_backend"
            packets.append(packet)

    for line in lines:
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(row, dict) or row.get("type") not in {"trace.turn.timing", "trace.turn.decode"}:
            continue
        session = hashlib.sha256(str(row.get("session", "")).encode()).hexdigest()[:12]
        base = f"prism-{session}-{row.get('generation')}"
        if row["type"] == "trace.turn.decode":
            for name, begin_key, end_key in (("prefill", "prefill_started_ns", "first_token_ns"),
                                             ("decode", "first_token_ns", "decode_finished_ns")):
                begin, end = row.get(begin_key), row.get(end_key)
                if name == "prefill" and end is None:
                    end = row.get("decode_finished_ns")
                if isinstance(begin, int) and isinstance(end, int) and end >= begin:
                    key = f"{base}-{row.get('round', 0)}-{name}"
                    emit("voice_model_started", row, name, "start", begin, key)
                    emit("voice_model_timing", row, name, "end", end, key,
                         elapsed_s=round((end - begin) / 1e9, 3), prompt_tokens=row.get("prompt_tokens"),
                         completion_tokens=row.get("generated_tokens"))
            continue
        phase = row.get("phase")
        timestamp = row.get("monotonic_ns")
        if phase in {"encode_start", "model_start"}:
            name = "encode" if phase == "encode_start" else "native"
            key = f"{base}-{name}"
            phases[key] = timestamp
            emit("voice_model_started", row, name, "start", timestamp, key)
        elif phase in {"encode_end", "first_reply", "worker_done", "worker_error", "interrupted"}:
            for name in ("encode",) if phase == "encode_end" else ("native", "encode"):
                key = f"{base}-{name}"
                begin = phases.pop(key, None)
                if isinstance(begin, int) and isinstance(timestamp, int):
                    emit("voice_model_timing", row, name, "end", timestamp, key,
                         elapsed_s=round((timestamp - begin) / 1e9, 3))
        elif phase == "first_nonzero_pcm":
            emit("first_generated_pcm", row, "native_speech", "end", timestamp, f"{base}-pcm")
    return sorted(packets, key=lambda packet: packet["time"])


def event_intervals(events):
    """Pair observed starts and returns, leaving ongoing work open until its actual end."""
    intervals = []
    active = {}

    def begin(key, packet, channel=None):
        if key in active:
            end(key, packet)
        interval = {"packet": packet, "channel": channel or packet["channel"],
                    "start": packet["time"], "end": None}
        active[key] = interval
        intervals.append(interval)

    def end(key, packet):
        if (interval := active.pop(key, None)) is not None:
            interval["end"] = max(interval["start"], packet["time"])
            interval["packet"] = {**interval["packet"], **packet}
            return True
        return False

    for packet in events:
        event = packet["event"]
        generation = packet.get("generation")
        if event in {"speech_detected", "client.speech_detected"}:
            begin(("capture",), packet)
        elif event in {"turn_committed", "input.committed"}:
            end(("capture",), packet)
            begin(("task", generation), packet, "TASKS")
        elif event == "voice_model_started":
            begin(("model", packet.get("request_id")), packet)
        elif event == "voice_model_timing":
            if not end(("model", packet.get("request_id")), packet) and packet.get("elapsed_s", 0) > 0:
                intervals.append({"packet": packet, "channel": packet["channel"],
                                  "start": packet["time"] - packet["elapsed_s"], "end": packet["time"]})
        elif event in {"tool_dispatch", "response.tool.call"}:
            begin(("tool", packet.get("call_id", packet.get("name")), generation), packet)
        elif event in {"tool_dispatch_end", "tool.result"}:
            end(("tool", packet.get("call_id", packet.get("name")), generation), packet)
        elif event in {"first_non_silent_pcm", "client.playback_opened"}:
            begin(("playback", generation), packet, "SAID")
        elif event in {"client.playback_drained", "client.playback_aborted"}:
            end(("playback", generation), packet)
        elif event in {"turn_complete", "turn_ignored", "turn_failed", "barge_in", "response.done", "response.cancel"}:
            end(("task", generation), packet)
            if event != "response.done" or packet.get("status") != "ok":
                end(("playback", generation), packet)
        elif event == "listening":
            # A freshly opened microphone marks the end of any abandoned prior session.
            for key in list(active):
                end(key, packet)
    return intervals


def cpu_counters():
    try:
        fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
        values = [int(value) for value in fields]
        return sum(values), values[3] + values[4]
    except (OSError, ValueError, IndexError):
        return None


def memory_available():
    try:
        values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        return int(values["MemAvailable"].split()[0]) / 1024
    except (OSError, ValueError, KeyError):
        return None


def gpu_utilization():
    # Both NVIDIA discrete cards and Tegra expose device utilization without starting a CUDA workload.
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=2, check=False)
        values = [float(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
        if result.returncode == 0 and values:
            return max(values)
    except (OSError, subprocess.SubprocessError):
        pass
    for source in Path("/sys/class/devfreq").glob("*gpu*/device/load"):
        try:
            return min(100.0, float(source.read_text().strip()) / 10)
        except (OSError, ValueError):
            continue
    return None
