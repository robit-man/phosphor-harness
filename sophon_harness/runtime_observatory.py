"""Bounded local telemetry for the desktop activity scope."""

import json
import hashlib
import colorsys
import fcntl
import math
import re
import os
from pathlib import Path
import subprocess
from threading import Lock
import time


CHANNELS = ("INPUT", "HEARD", "INFERENCE", "TOOLS", "TASKS", "MEMORY", "IDENTITY", "SAID", "VOICE", "SYSTEM")
DEFAULT_HUE = 37
EVENT_CHANNEL = {
    "speech_detected": "INPUT", "draft_started": "INPUT", "draft_revised": "INPUT",
    "interruption_captured": "INPUT",
    "duplex_turn_assessment_started": "INFERENCE", "duplex_turn_assessed": "INFERENCE",
    "turn_committed": "INPUT", "input.committed": "INPUT", "voice_transcript": "HEARD", "voice_played": "SAID",
    "voice_model_started": "INFERENCE", "voice_model_timing": "INFERENCE", "voice_model_request": "INFERENCE",
    "tool_call": "TOOLS", "tool_result": "TOOLS", "tool_dispatch": "TOOLS", "tool_dispatch_end": "TOOLS", "task_resumed": "TASKS",
    "resource_inventory_started": "TOOLS", "resource_inventory_finished": "TOOLS",
    "interruption_disposition": "TASKS", "barge_in": "TASKS", "turn_failed": "TASKS",
    "turn_complete": "TASKS", "turn_ignored": "TASKS", "voice_reply_prepared": "SAID", "voice_generation_finished": "SAID", "first_generated_pcm": "SAID",
    "voice_progress_prepared": "SAID", "voice_progress_segment_done": "SAID",
    "speculative_speech_pcm": "VOICE",
    "first_non_silent_pcm": "SAID", "progress_voice": "SAID", "voice_speech_failed": "SAID",
    "voice_ready": "VOICE", "listening": "VOICE", "microphone_reconnecting": "VOICE",
    "audio_route_followed": "VOICE", "wireless_output_preparing": "VOICE",
    "wireless_output_prepare_failed": "VOICE", "client.playback_opened": "SAID",
    "client.playback_drained": "VOICE", "client.playback_aborted": "VOICE",
    "prism_unavailable": "VOICE", "echo_cancel_unavailable": "VOICE", "session.ready": "VOICE",
    "client.speech_detected": "INPUT", "input.staged": "INPUT", "input.rejected": "INPUT",
    "response.tool.call": "TOOLS", "tool.result": "TOOLS", "response.text.final": "SAID",
    "response.text.progress": "SAID", "response.speech.segment_done": "SAID",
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


MAX_BYTES = 2 * 1024 * 1024
DETAIL_EVENTS = {"voice_transcript", "voice_played", "memory_consolidation_finished"}
_EVENT_LOCK = Lock()


def scope_color(rgb, hue=DEFAULT_HUE):
    """Rotate the original phosphor palette, preserving saturation and lightness."""
    original, lightness, saturation = colorsys.rgb_to_hls(*rgb)
    return colorsys.hls_to_rgb((original + (hue - DEFAULT_HUE) / 360) % 1, lightness, saturation)


def event_packet(fields, timestamp=None):
    event = fields.get("event")
    if not isinstance(event, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", event):
        return None
    channel = EVENT_CHANNEL.get(event)
    if channel is None:
        prefix = event.replace(".", "_")
        if prefix.startswith(("identity_", "perception_")):
            channel = "IDENTITY"
        elif prefix.startswith(("memory_", "episodic_", "dreaming_", "personality_", "neural_")):
            channel = "MEMORY"
        elif prefix.startswith(("voice_model_", "conversation_assessment_", "conversation_acknowledgment_",
                                 "conversation_style_review_", "public_delivery_", "backend_decode_", "backend_model_")):
            channel = "INFERENCE"
        elif prefix.startswith(("tool_", "portal_tool_", "response_tool_", "backend_tool_")):
            channel = "TOOLS"
        elif prefix.startswith(("task_", "interruption_", "backend_task_")):
            channel = "TASKS"
        elif prefix.startswith(("speech_", "voice_reply_", "synthesis_", "backend_speech_")):
            channel = "SAID"
        elif prefix.startswith(("microphone_", "voice_", "audio_", "wireless_", "client_playback_", "reasoning_audio_")):
            channel = "VOICE"
        elif prefix.startswith(("input_", "client_speech_", "backend_input_")):
            channel = "INPUT"
        else:
            channel = "SYSTEM"
    if event in {"voice_model_started", "voice_model_timing"}:
        if fields.get("stage") in {"multimodal", "acoustic_evidence", "encode", "recognition"}:
            channel = "HEARD"
        elif fields.get("stage") == "interruption_disposition":
            channel = "TASKS"
    packet = {"time": time.time() if timestamp is None else timestamp,
              "event": event, "channel": channel}
    # Preserve measured scalar activity and bounded machine identifiers. Raw
    # spoken content, model reasoning, credentials and tool payloads stay in
    # their actual authorized stores; activity packets describe the work.
    counts = {"generation", "event_id", "episodes", "facts", "pending", "events", "entities", "vectors",
              "probability_finished", "probability_backchannel", "threshold", "active_facts", "cpu_embeddings", "external_power", "battery_percent", "speaker_stream", "encoding_active",
              "seq", "before_seq", "through_seq", "spectrum", "mean", "dry", "terse", "cruel", "sultry", "expressive", "restart",
              "prior_receipts", "completed_receipts", "retained_turns", "acoustic", "draft_review", "http_status", "thinking_enabled",
              "synthesis_rate", "segment_complete", "recent_slow_synthesis", "gpu_thermal_slowdown",
              "automatic_camera_captured"}
    for key, value in fields.items():
        if (key not in packet and type(value) in (int, float, bool)
                and isinstance(key, str) and len(key) <= 64 and key.isidentifier()
                and (key in counts or key.endswith(("_s", "_ms", "_count", "_bytes", "_tokens", "_percent", "_seconds")))
                and (not isinstance(value, float) or math.isfinite(value))):
            packet[key] = value
    for key in ("stage", "action", "name", "status", "error_type", "error_code", "phase", "request_id", "call_id",
                "activity_id", "decision", "reason", "unit", "version", "origin", "policy", "model",
                "cause", "failed_action", "retry_mode", "failure_id", "fact_id", "task_id", "stop_reason"):
        value = fields.get(key)
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
            packet[key] = value
    if isinstance(fields.get("names"), list):
        packet["names"] = [name for name in fields["names"][:32]
                           if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name)]
    if isinstance(fields.get("source_event_ids"), list):
        packet["source_event_ids"] = [value for value in fields["source_event_ids"][:8]
                                      if type(value) is int and value > 0]
    return packet


def publish_runtime_event(root, fields, *, detail=None):
    if root is None or (packet := event_packet(fields)) is None:
        return
    if packet["event"] in DETAIL_EVENTS and isinstance(detail, str):
        cleaned = " ".join("".join(c if c.isprintable() else " " for c in detail[:4096]).split())
        if cleaned:
            packet["detail"] = cleaned
    path = Path(root) / "state/runtime-observatory.jsonl"
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Voice, portal memory, desktop controls and the updater may write
        # concurrently. File locking also makes rotation safe across processes.
        with _EVENT_LOCK, os.fdopen(os.open(path.with_suffix(".lock"), os.O_WRONLY | os.O_CREAT, 0o600), "w") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if path.exists() and path.stat().st_size >= MAX_BYTES:
                path.replace(path.with_suffix(".previous"))
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as stream:
                os.fchmod(stream.fileno(), 0o600)
                stream.write(json.dumps(packet, separators=(",", ":")) + "\n")
    except OSError:
        # Observation must not interrupt actual inference, playback or storage.
        return


def read_events(root, seconds=900, *, include_journal=False, include_details=False):
    cutoff = time.time() - seconds
    events = []
    path = root / "state/runtime-observatory.jsonl"
    for source in (path.with_suffix(".previous"), path):
        try:
            with source.open() as stream:
                for line in stream:
                    try:
                        packet = json.loads(line)
                        if packet["channel"] in CHANNELS:
                            if not include_details:
                                packet.pop("detail", None)
                            events.append(packet)
                    except (ValueError, KeyError, TypeError):
                        continue
        except FileNotFoundError:
            pass
    if include_journal or not events:
        # Import actual structured events and unit transitions from all harness
        # services, including processes that predate the packet writer.
        def identity(packet):
            return tuple(packet.get(key) for key in ("event", "generation", "request_id", "call_id",
                                                     "activity_id", "name", "stage", "status", "unit"))
        observed = {}
        for packet in events:
            observed.setdefault(identity(packet), []).append(packet["time"])
        try:
            command = ["journalctl", "--user", "--no-pager"]
            for unit in ("phosphor.service", "phosphor-tray.service", "phosphor-update.service",
                         "phosphor-prism-backend.service", "phosphor-prism-portal.service"):
                command.extend(("-u", unit))
            command.extend(("--since", f"{seconds} seconds ago", "-n", "1200", "-o", "json"))
            journal = subprocess.run(command, capture_output=True, text=True, timeout=2, check=False)
            for line in journal.stdout.splitlines():
                try:
                    row = json.loads(line)
                    try:
                        fields = json.loads(row["MESSAGE"])
                    except (ValueError, TypeError):
                        if not row.get("JOB_TYPE") or not row.get("JOB_RESULT"):
                            continue
                        fields = {"event": "system_unit_job", "unit": row.get("USER_UNIT") or row.get("UNIT"),
                                  "action": row["JOB_TYPE"], "status": row["JOB_RESULT"]}
                    if not isinstance(fields, dict):
                        continue
                    packet = event_packet(fields, int(row["__REALTIME_TIMESTAMP"]) / 1_000_000)
                    if packet is not None and not any(abs(packet["time"] - stamp) < .25
                                                      for stamp in observed.get(identity(packet), ())):
                        events.append(packet)
                        observed.setdefault(identity(packet), []).append(packet["time"])
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
        except (OSError, subprocess.SubprocessError):
            pass
    events.sort(key=lambda event: event["time"])
    # Active intervals may begin before the selected time window. Retain their
    # actual start packet whenever they overlap it so the chart remains open.
    starts = {(item["channel"], item["start"]) for item in event_intervals(events)
              if item["start"] < cutoff and (item["end"] is None or item["end"] >= cutoff)}
    return [event for event in events if event["time"] >= cutoff or (event["channel"], event["time"]) in starts]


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
    recognition = None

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
        if not isinstance(row, dict):
            continue
        if row.get("type") == "trace.acoustic.reference":
            recognition = row
            continue
        if row.get("type") not in {"trace.turn.timing", "trace.turn.decode"}:
            continue
        session = hashlib.sha256(str(row.get("session", "")).encode()).hexdigest()[:12]
        base = f"prism-{session}-{row.get('generation')}"
        if row["type"] == "trace.turn.decode":
            if row.get("activity_event"):
                timestamp = row.get("monotonic_ns")
                if isinstance(timestamp, int):
                    packet = event_packet({**row, "event": row["activity_event"], "origin": "prism_backend"},
                                          offset + timestamp / 1e9)
                    if packet is not None and cutoff <= packet["time"] <= time.time() + 1:
                        packets.append(packet)
                continue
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
        if phase == "encode_end" and recognition is not None:
            duration = recognition.get("elapsed_s")
            if isinstance(duration, (int, float)) and isinstance(timestamp, int) and duration >= 0:
                key = f"{base}-recognition"
                emit("voice_model_started", row, "recognition", "start", timestamp - round(duration * 1e9), key)
                emit("voice_model_timing", row, "recognition", "end", timestamp, key,
                     elapsed_s=duration, status="ok" if recognition.get("available") else "unavailable")
            recognition = None
        if phase in {"encode_start", "model_start"}:
            name = "encode" if phase == "encode_start" else "native"
            key = f"{base}-{name}"
            phases[key] = timestamp
            emit("voice_model_started", row, name, "start", timestamp, key)
        elif phase in {"encode_end", "first_reply", "worker_done", "worker_error", "interrupted", "connection_closed"}:
            for name in ("encode",) if phase == "encode_end" else ("native", "encode"):
                key = f"{base}-{name}"
                begin = phases.pop(key, None)
                if isinstance(begin, int) and isinstance(timestamp, int):
                    emit("voice_model_timing", row, name, "end", timestamp, key,
                         elapsed_s=round((timestamp - begin) / 1e9, 3))
        elif phase == "first_nonzero_pcm":
            emit("first_generated_pcm", row, "native_speech", "end", timestamp, f"{base}-pcm")
        if phase not in {"encode_start", "encode_end", "model_start", "first_nonzero_pcm"} and isinstance(phase, str):
            lane = "input" if phase in {"staged", "committed"} else "speech" if phase == "first_public_text" else "task"
            emit(f"backend_{lane}_{phase}", row, phase, "observed", timestamp, f"{base}-{phase}")
    transcript = root / "prism-managed-backend/transcript/transcript.jsonl"
    try:
        with transcript.open("rb") as stream:
            stream.seek(max(0, transcript.stat().st_size - MAX_BYTES))
            lines = stream.read(MAX_BYTES).splitlines()
        traced = [packet["time"] for packet in packets if packet["event"] == "conversation_assessment_finished"]
        for line in lines:
            try:
                row = json.loads(line)
                if row.get("kind") != "conversation_assessment":
                    continue
                finished, elapsed = float(row["t"]), float(row["elapsed_s"])
                if finished < cutoff or any(abs(finished - stamp) < .4 for stamp in traced):
                    continue
                activity_id = f"assessment-{round(finished*1000000)}"
                common = {"activity_id": activity_id, "origin": "prism_backend",
                          "stage": "conversation_review" if row.get("draft_review") else "conversation_intent",
                          "acoustic": bool(row.get("acoustic"))}
                packets.append(event_packet({"event": "conversation_assessment_started", "phase": "start", **common},
                                            finished - elapsed))
                packets.append(event_packet({"event": "conversation_assessment_finished", "phase": "end", **common,
                                             "decision": row.get("decision") or "unresolved", "elapsed_s": elapsed}, finished))
            except (ValueError, TypeError, KeyError, UnicodeError):
                continue
    except OSError:
        pass
    return sorted(packets, key=lambda packet: packet["time"])


def prism_speech_events(root, seconds=900):
    """Retain each actual native synthesis segment and its measured PCM clock."""
    path = root / "prism-managed-backend/speech-trace.jsonl"
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - MAX_BYTES))
            rows = stream.read(MAX_BYTES).splitlines()
    except OSError:
        return []
    cutoff = time.time() - seconds
    offset = time.time() - time.monotonic()
    packets = []
    for line in rows:
        try:
            row = json.loads(line)
            finished = float(row["t"])
            stats = row.get("stats") or {}
            if finished < cutoff:
                continue
            activity_id = "synthesis-" + str(round(finished * 1_000_000))
            started = offset + float(stats["t0"]) if "t0" in stats else finished
            started = min(finished, max(cutoff, started))
            shared = {"activity_id": activity_id, "origin": "prism_backend",
                      "audio_seconds": stats.get("sec"), "first_pcm_s": stats.get("t_first_audio"),
                      "frame_count": stats.get("nf_mel1")}
            packets.append(event_packet({"event": "synthesis_started", "phase": "start", **shared}, started))
            packets.append(event_packet({"event": "synthesis_finished", "phase": "end", **shared,
                                         "status": "cancelled" if row.get("cancelled") else "ok",
                                         "elapsed_s": max(0, finished - started)}, finished))
        except (ValueError, TypeError, KeyError, UnicodeError):
            continue
    return packets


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
        if packet.get("activity_id") and packet.get("phase") in {"start", "end"}:
            key = ("activity", packet["channel"], packet["activity_id"])
            if packet["phase"] == "start":
                begin(key, packet)
            else:
                end(key, packet)
            continue
        if event in {"speech_detected", "client.speech_detected"}:
            begin(("capture",), packet)
        elif event in {"interruption_captured", "interruption_assessment_started"}:
            end(("capture",), packet)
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
        elif event in {"voice_reply_prepared", "response.text.final", "voice_progress_prepared", "response.text.progress"}:
            begin(("synthesis", generation), packet, "SAID")
        elif event in {"voice_progress_segment_done", "response.speech.segment_done"}:
            end(("synthesis", generation), packet)
        elif event in {"first_non_silent_pcm", "client.playback_opened"}:
            begin(("playback", generation), packet, "SAID")
        elif event in {"client.playback_drained", "client.playback_aborted"}:
            end(("playback", generation), packet)
        elif event == "voice_generation_finished":
            end(("synthesis", generation), packet)
        elif event in {"turn_complete", "turn_ignored", "turn_failed", "barge_in", "response.done", "response.cancel"}:
            end(("task", generation), packet)
            end(("synthesis", generation), packet)
            if event != "response.done" or packet.get("status") != "ok":
                end(("playback", generation), packet)
        elif event == "listening":
            # A freshly opened microphone marks the end of any abandoned prior session.
            for key in list(active):
                if key[0] != "activity":
                    end(key, packet)
    return intervals


def activity_context(root, seconds=600):
    """Compact observed state and recent completed work for the next conversation."""
    from .control import read_json

    now = time.time()
    events = read_events(root, seconds=seconds)
    try:
        phase = read_json(root / "state/voice-activity.json", {}).get("phase", "unavailable")
    except (OSError, ValueError, AttributeError):
        phase = "unavailable"
    intervals = event_intervals(events)
    fields = ("channel", "event", "stage", "name", "status", "decision", "reason", "face_count",
              "speaker_count", "episodes", "facts", "pending", "completion_tokens")

    def describe(interval):
        packet = interval["packet"]
        info = {key: packet[key] for key in fields if key in packet}
        end = interval["end"]
        info["started_seconds_ago"] = round(max(0, now - interval["start"]), 1)
        if end is not None:
            info["ended_seconds_ago"] = round(max(0, now - end), 1)
        return info

    completed = {}
    for interval in sorted((item for item in intervals if item["end"] is not None), key=lambda item: item["end"]):
        completed[interval["channel"]] = describe(interval)
    # Instantaneous receipts also describe real work, even if there was no
    # paired activity-start packet. Keep the latest outcome per channel.
    for packet in events:
        if packet.get("phase") == "start" or not (packet.get("status") or packet.get("phase") == "end"):
            continue
        channel = packet["channel"]
        age = round(max(0, now - packet["time"]), 1)
        if age < completed.get(channel, {}).get("ended_seconds_ago", float("inf")):
            completed[channel] = {**{key: packet[key] for key in fields if key in packet}, "ended_seconds_ago": age}
    open_intervals = sorted((item for item in intervals if item["end"] is None), key=lambda item: item["start"], reverse=True)
    return {"voice_phase": phase, "observation_window_seconds": seconds,
            "latest_completed_by_channel": list(completed.values()),
            "open_in_observed_trace": [describe(item) for item in open_intervals[:6]]}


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
