"""Run the native acoustic session over a continuously open local audio stream."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from hashlib import sha256
import os
from queue import Empty, SimpleQueue
import select
import signal
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

import httpx
import numpy as np
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_acoustic_session import (
    INPUT_FRAME_BYTES, AcousticTurnCancelled, AcousticTurnDone, AcousticTurnSession,
)
from training_suite.sophon_runtime import NativeSpeechFailure, NativeSpeechFrame, NativeSpeechSegmentDone, NativeToolResult
from training_suite.sophon_public_delivery import live_delivery_heard

from .episode_recording import EpisodeRecorder
from .alsa_duplex import duplex_card, reserve_card, restore_profile, profile_record
from .control import write_file
from .alsa_playback import direct_device, start_direct_player
from .ornith import InvalidAcousticEvidence, NoIntelligibleSpeech, OrnithBackplane
from .personality import prompt_suffix
from .preferences import read_preferences
from .pulse_audio import AudioRouteChanged, _inventory, echo_cancel, prefer_high_fidelity_output, restore_capture, select_devices
from .runtime_observatory import publish_runtime_event
from .speak_thinking import LiveReasoningSpeech, REASONING_GAIN_DB, REASONING_PITCH_SEMITONES, TOOL_NAME as THINKING_TOOL
from .terminal_input import PASSWORD_REQUEST, TERMINAL_HANDLE


PLAYBACK_BYTES_PER_SECOND = 48_000
PLAYBACK_LOW_WATER_SECONDS = 0.04
PLAYBACK_CADENCE_SAMPLE_SECONDS = 0.1
MAX_PLAYBACK_LEAD_BYTES = 60 * PLAYBACK_BYTES_PER_SECOND
MERGE_WINDOW_SECONDS = 2.0
PREROLL_FRAMES = 20
INTERRUPTION_TIMEOUT_SECONDS = 35


@contextmanager
def _stop_on_signal():
    def stop(_signal, _frame):
        raise SystemExit(0)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@dataclass
class _Speech:
    message: dict
    start: int
    end: int | None = None
    voiced: bool = False

    def heard(self, count):
        if self.end is None or self.end <= self.start or count <= self.start:
            return ""
        text = self.message["content"]
        if count >= self.end:
            return text
        cutoff = int(len(text) * (count - self.start) / (self.end - self.start))
        return text[:cutoff].rsplit(" ", 1)[0] if " " in text[:cutoff] else ""


@dataclass
class _Turn:
    number: int
    prefix: bytes = b""
    generation: int | None = None
    preparing: bool = False
    committed_at: float | None = None
    pcm: bytes = b""
    heard: str = ""
    media: object | None = None
    password: tuple | None = None
    launched_tools: bool = False
    messages: list = field(default_factory=list)
    speech: list = field(default_factory=list)
    prompts: set = field(default_factory=set)
    received: int = 0
    last_voiced_frame_end: int = 0
    submitted: int = 0
    playback_started: float | None = None
    playback_queued_until: float | None = None
    first_frame_at: float | None = None
    first_frame_end: int = 0
    synthesis_rate: float = 0.0
    synthesis_was_slow: bool = False
    buffering_pcm: bool = True
    segment_complete: bool = False
    first_generated_pcm: bool = False
    first_pcm: bool = False
    ended: bool = False
    failed: bool = False
    ignored: bool = False
    failure_type: str | None = None
    progress_cancelled: Event = field(default_factory=Event)
    reasoning_speech: LiveReasoningSpeech | None = None
    resource_future: Future | None = None

    def close_segment(self):
        if self.speech and self.speech[-1].end is None:
            segment = self.speech[-1]
            segment.end = self.received
            segment.voiced = self.last_voiced_frame_end > segment.start

    def history(self, interrupted=False, now=None):
        if not self.heard or self.password is not None or self.ignored:
            return []
        user = {"role": "user", "content": self.heard}
        if not interrupted:
            return [user, *self.messages]
        drained = 0 if self.playback_started is None else min(
            self.submitted, max(0, int((now - self.playback_started - 0.20) * PLAYBACK_BYTES_PER_SECOND)),
        )
        segments = {id(segment.message): segment.heard(drained) for segment in self.speech}
        results = {message["tool_call_id"] for message in self.messages if message["role"] == "tool"}
        retained = [{**user, "_phosphor_interrupted": self.failure_type or True}]
        allowed_results = set()
        for message in self.messages:
            if message["role"] == "tool":
                if message["tool_call_id"] in allowed_results:
                    retained.append(message)
                continue
            calls = message.get("tool_calls") or ()
            if calls and all(call["id"] in results for call in calls):
                retained.append({**message, "content": segments.get(id(message), "")})
                allowed_results.update(call["id"] for call in calls)
            elif spoken := segments.get(id(message)):
                retained.append({"role": "assistant", "content": spoken})
        return retained


@dataclass
class _Interruption:
    generation: int
    pcm: bytes
    cancelled: Event = field(default_factory=Event)
    results: SimpleQueue = field(default_factory=SimpleQueue)
    started: float = field(default_factory=time.monotonic)


class DuplexVoice:
    """Keep a single generation lane while input and speaker output remain independent."""

    def __init__(self, profile, runtime, embed, tools, boundary, player, password_reply, log, *,
                 history=None, recorder=None, progress_enabled=False, reasoning_player=None,
                 preferences_root=None):
        self.profile, self.runtime, self.embed, self.tools = profile, runtime, embed, tools
        self.boundary, self.start_player, self.password_reply, self.log = boundary, player, password_reply, log
        self.start_reasoning_player = reasoning_player or player
        self.history = history if history is not None else deque(maxlen=6)
        self.recorder = recorder
        self.preferences_root = preferences_root
        self.interrupt_replies = profile.get("interrupt_replies", True)
        self.turn = None
        self.pending_audio = bytearray()
        native_floor = os.environ.get("PHOSPHOR_TEST_MODEL_FLOOR") == "phosphor"
        default_buffer = 200 if native_floor else 900
        prebuffer_ms = profile.get("playback_prebuffer_ms", default_buffer)
        if type(prebuffer_ms) is not int or not 0 <= prebuffer_ms <= 2_000:
            raise ValueError("playback_prebuffer_ms must be an integer between 0 and 2000")
        self.prebuffer_bytes = prebuffer_ms * PLAYBACK_BYTES_PER_SECOND // 1_000
        unified_memory = os.environ.get("PHOSPHOR_UNIFIED_MEMORY") == "1"
        self.adaptive_playback = prebuffer_ms > 0
        self.conservative_refill = self.adaptive_playback and not unified_memory
        self.stream_native_speech = (self.adaptive_playback and unified_memory and native_floor
                                     and os.environ.get("PHOSPHOR_STREAMING_PLAYBACK") == "1")
        self.direct_playback = False
        self.hardware_reference = False
        reasoning_ms = profile.get("reasoning_prebuffer_ms", 1_200)
        if type(reasoning_ms) is not int or not 0 <= reasoning_ms <= 2_000:
            raise ValueError("reasoning_prebuffer_ms must be an integer between 0 and 2000")
        self.reasoning_prebuffer_bytes = reasoning_ms * PLAYBACK_BYTES_PER_SECOND // 1_000
        self.player = None
        self.progress_enabled = progress_enabled
        self.progress_player = None
        self.progress_audio = bytearray()
        self.progress_buffering = True
        self.progress_queued_until = None
        self.log_voice_diagnostics = profile.get("log_voice_diagnostics") is True
        self.prefix = b""
        self.speaking = False
        self.number = 0
        self.session = AcousticTurnSession(self._generate, lambda pcm, _cancel: pcm, max_output_events=8)
        self.input_frames = deque(maxlen=self.session.max_input_frames)
        self.preroll_frames = 30 if os.environ.get("PHOSPHOR_NATIVE_DUPLEX_TIMING") == "1" else PREROLL_FRAMES
        self.deferred_start = None
        self.interruption = None
        self.pending_interruption = None
        self.followup_pcm = None
        self.resource_future = None
        self.resource_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phosphor-resource-inventory")

    def close(self):
        self._clear_interruption()
        turn = self.turn
        try:
            if turn is not None and turn.committed_at is not None:
                # A route change or service stop can interrupt delivery after
                # actual tools have returned. Preserve the completed receipts
                # and only the portion of speech estimated to have played.
                self._retain(turn.history(interrupted=True, now=time.monotonic()))
        finally:
            try:
                self._stop_player()
            finally:
                self.turn = None
                try:
                    self.session.close()
                finally:
                    self.resource_executor.shutdown(wait=True, cancel_futures=True)

    def _generate(self, messages, *, media, cancelled, await_commit):
        turn = self.turn
        if turn is None or turn.number != messages[-1].get("voice_turn"):
            return
        turn.pcm = (turn.prefix + media)[-960_000:]
        model_audio = None
        last_transcript = None

        def await_addressed_commit():
            if not await_commit():
                return False
            while not cancelled.is_set() and self.turn is turn:
                if turn.first_pcm or turn.launched_tools or (self.deferred_start is None and self.interruption is None):
                    return True
                cancelled.wait(.02)
            return False

        def log_transcript(*, finished=False):
            nonlocal last_transcript
            if turn.committed_at is None or turn.password is not None or model_audio is None or cancelled.is_set():
                return
            heard = live_delivery_heard(model_audio)
            if heard != last_transcript and (heard or finished and last_transcript is None):
                last_transcript = heard
                fields = {"event": "voice_transcript", "generation": turn.generation, "character_count": len(heard)}
                if self.preferences_root is not None:
                    publish_runtime_event(self.preferences_root, fields, detail=heard)
                else:
                    self.log(**fields)

        def diagnostics(**fields):
            log_transcript()
            self.log(event="voice_model_request", generation=turn.generation,
                     committed=turn.committed_at is not None, **fields)

        def progress(text, rate):
            if turn.committed_at is None or not turn.launched_tools or cancelled.is_set() or turn.progress_cancelled.is_set():
                return
            if turn.reasoning_speech is None:
                turn.reasoning_speech = LiveReasoningSpeech(
                    self.runtime.speech, self.profile["language"], turn.progress_cancelled,
                )
            turn.reasoning_speech.feed(text, rate)

        options = {"progress": progress} if self.progress_enabled else {}
        if isinstance(self.runtime.backplane, OrnithBackplane):
            def timing(**fields):
                self.log(event="voice_model_started" if fields.get("phase") == "start" else "voice_model_timing",
                         generation=turn.generation, committed=turn.committed_at is not None, **fields)
            options["timing"] = timing
        if self.log_voice_diagnostics and turn.password is None:
            options["diagnostics"] = diagnostics
        with self.runtime.backplane.interruptible(cancelled, **options):
            if turn.password is not None:
                if await_commit() and not cancelled.is_set():
                    reply = self.password_reply(turn.pcm, turn.password)
                    for pcm in self.runtime.speech.frames(reply, self.profile["language"], cancelled=cancelled):
                        yield NativeSpeechFrame(pcm)
                return
            user = {"role": "user", "content": ""}
            model_audio = turn.media = self.embed(turn.pcm, cancelled)
            if self.hardware_reference:
                model_audio.hardware_reference = True
            try:
                native_options = {"activity_observer": lambda **fields: self.log(generation=turn.generation, **fields)}
                if turn.resource_future is not None:
                    native_options["resource_future"] = turn.resource_future
                if isinstance(self.runtime.backplane, OrnithBackplane):
                    native_options["tool_observer"] = lambda **fields: self.log(generation=turn.generation, **fields)
                for event in self.tools.run_committed_turn(
                    self.runtime, [*messages[:-1], user], media=model_audio, cancelled=cancelled,
                    await_commit=await_addressed_commit, max_new_tokens=self.profile["max_new_tokens"],
                    max_tool_rounds=self.runtime.backplane.tool_rounds, language=self.profile["language"], **native_options,
                ):
                    turn.heard = live_delivery_heard(model_audio)
                    if isinstance(event, NativeAssistantTurn):
                        if event.text:
                            turn.progress_cancelled.set()
                            speech = turn.reasoning_speech
                            if speech is not None and speech.thread.ident is not None:
                                speech.thread.join(timeout=0.10)
                            log_transcript()
                            ready = (round(time.monotonic() - turn.committed_at, 3)
                                     if turn.committed_at is not None else None)
                            details = {"character_count": len(event.text)}
                            if self.log_voice_diagnostics:
                                details["text"] = event.text[:4096]
                            self.log(event="voice_progress_prepared" if event.calls or event.disposition == "progress" else "voice_reply_prepared",
                                     generation=turn.generation, after_turn_commit_s=ready, **details)
                        if event.calls:
                            turn.launched_tools = True
                    yield event
            except NoIntelligibleSpeech:
                if await_commit() and not cancelled.is_set():
                    yield NativeAssistantTurn("", (), disposition="ignored")
            except InvalidAcousticEvidence as error:
                turn.failure_type = type(error).__name__
                raise
            finally:
                turn.heard = live_delivery_heard(model_audio)
                log_transcript(finished=True)

    def _conversation_messages(self):
        system = self.profile["system_prompt"]
        if self.preferences_root is not None and "default_system_message" in self.profile:
            system = read_preferences(self.preferences_root).get("system_prompt", self.profile["default_system_message"])
            self.runtime.backplane.live_system_message = system
        messages = [{"role": "system", "content": system + prompt_suffix(
            self.preferences_root, affect_available=os.environ.get("PHOSPHOR_AFFECT_AVAILABLE") == "1")}]
        for previous in self.history:
            messages.extend(previous)
        return messages

    def warm_native_prefix(self):
        if os.environ.get("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE") != "native":
            return
        from .tools import TURN_AUDIO_TOOL
        messages = [*self._conversation_messages(), {"role": "user", "content": ""}]
        def timing(**fields):
            self.log(event="voice_model_started" if fields.get("phase") == "start" else "voice_model_timing",
                     generation=0, committed=False, **fields)
        tools = (self.tools.voice_prefix_tools() if getattr(self.runtime.backplane, "live_delegation", False)
                 else [*self.tools.definitions, TURN_AUDIO_TOOL])
        self.runtime.warm_acoustic_prefix(messages, tools, timing=timing)

    def _draft(self, through=None, *, pcm=None, preparing=False):
        self.number += 1
        messages = self._conversation_messages()
        messages.append({"role": "user", "content": "", "voice_turn": self.number})
        turn = self.turn = _Turn(self.number, self.prefix, preparing=preparing, password=self.tools.password_request,
                                 resource_future=self.resource_future)
        if pcm is None:
            turn.generation = self.session.speech_stopped(messages, through_seq=through, preparing=preparing)
        else:
            turn.generation = self.session.speech_stopped_pcm(messages, pcm)
        self.log(event="preview_started" if preparing else "draft_started", generation=turn.generation, through_seq=through)

    def _commit_current(self):
        turn = self.turn
        turn.committed_at = time.monotonic()
        if turn.password is not None:
            self.tools.password_request = None
        self.session.commit(turn.generation)
        self.resource_future = None
        self.prefix = b""
        self.speaking = False
        self.log(event="turn_committed", generation=turn.generation)

    def _clear_interruption(self):
        if self.interruption is not None:
            self.interruption.cancelled.set()
        self.interruption = self.pending_interruption = None
        self.deferred_start = None
        self.followup_pcm = None

    def _begin_interruption(self, candidate):
        old = self.turn
        if old is None or old.generation != candidate.generation:
            return
        self.interruption = candidate
        classifier = self.runtime.backplane.classify_interruption_audio
        previous = old.heard or getattr(old.media, "reference_transcript", "") or getattr(old.media, "user_text", "") or ""
        task_active = old.launched_tools

        def decide():
            try:
                def timing(**fields):
                    self.log(event="voice_model_started" if fields.get("phase") == "start" else "voice_model_timing",
                             generation=candidate.generation, committed=True, **fields)
                native = isinstance(self.runtime.backplane, OrnithBackplane)
                options = {"timing": timing} if native else {}
                with self.runtime.backplane.interruptible(candidate.cancelled, **options):
                    extra = {"pending_media": old.media} if native else {}
                    decision = classifier(candidate.pcm, previous_request=previous,
                                          task_active=task_active, cancelled=candidate.cancelled,
                                          request_complete=bool(getattr(old.media, "request_complete", False)), **extra)
            except (ValueError, RuntimeError, OSError, httpx.HTTPError) as error:
                self.log(event="interruption_assessment_failed", generation=candidate.generation,
                         error_type=type(error).__name__)
                decision = "uncertain"
            candidate.results.put(decision)

        self.log(event="interruption_assessment_started", generation=candidate.generation,
                 received_pcm_bytes=len(candidate.pcm))
        Thread(target=decide, name="phosphor-interruption", daemon=True).start()

    def _capture_interruption(self, through):
        start = self.deferred_start
        self.deferred_start = None
        self.speaking = False
        pcm = b"".join(frame for seq, frame in self.input_frames if start <= seq <= through)
        if not pcm:
            return
        if self.turn is None:
            self._draft(pcm=pcm)
            self._commit_current()
            return
        candidate = _Interruption(self.turn.generation, pcm)
        self.log(event="interruption_captured", generation=candidate.generation, received_pcm_bytes=len(pcm))
        if self.interruption is None:
            self._begin_interruption(candidate)
        else:
            self.pending_interruption = candidate

    def _resolve_interruption(self):
        candidate = self.interruption
        if candidate is None:
            return
        try:
            decision = candidate.results.get_nowait()
        except Empty:
            if time.monotonic() - candidate.started < INTERRUPTION_TIMEOUT_SECONDS:
                return
            candidate.cancelled.set()
            decision = "uncertain"
        heard = None
        if isinstance(decision, tuple):
            decision, heard = decision
        self.interruption = None
        old = self.turn
        if old is None or old.generation != candidate.generation:
            self.pending_interruption = None
            return
        if decision == "continue" and (old.launched_tools or old.first_pcm):
            # A completed effect or an already audible answer cannot be erased.
            decision = "waiting"
        self.log(event="interruption_disposition", generation=candidate.generation,
                 decision=decision or "uncertain", elapsed_s=round(time.monotonic()-candidate.started, 3),
                 **({"transcript": heard} if self.log_voice_diagnostics and heard else {}))
        if decision in {"interrupt", "continue"}:
            self.session.speech_started()
            self._stop_player()
            pcm = candidate.pcm
            merge = decision == "continue" and not old.launched_tools and not old.first_pcm
            if merge:
                pcm = (old.pcm + pcm)[-960_000:]
            else:
                self._retain(old.history(interrupted=True, now=time.monotonic()))
            ongoing, pending = self.deferred_start, self.pending_interruption
            self._clear_interruption()
            self.turn = None
            self.prefix = b""
            self.log(event="barge_in", generation=old.generation, merged=merge, resumed=False)
            self._draft(pcm=pcm)
            self._commit_current()
            if ongoing is not None:
                self.deferred_start = ongoing
                self.speaking = True
            if pending is not None:
                self._begin_interruption(_Interruption(self.turn.generation, pending.pcm))
            return
        if decision == "check_in":
            # Preserve the current task. Process the addressed follow-up after
            # the current response rather than throwing away completed work.
            self.followup_pcm = candidate.pcm
        pending, self.pending_interruption = self.pending_interruption, None
        if pending is not None:
            if not old.first_pcm and not self.pending_audio:
                self._begin_interruption(pending)
            elif self.followup_pcm is None:
                self.followup_pcm = pending.pcm

    def _stop_player(self):
        self._stop_progress()
        self.pending_audio.clear()
        if self.player is None:
            return
        player, self.player = self.player, None
        if player.poll() is None:
            player.kill()
        player.stdin.close()
        player.wait(timeout=3)

    def _stop_progress(self):
        if self.turn is not None:
            self.turn.progress_cancelled.set()
        self.progress_audio.clear()
        self.progress_buffering = True
        self.progress_queued_until = None
        if self.progress_player is not None:
            player, self.progress_player = self.progress_player, None
            if player.poll() is None:
                player.kill()
            player.stdin.close()
            player.wait(timeout=3)
            if self.turn is not None:
                self.log(event="reasoning_audio_stopped", generation=self.turn.generation)

    def _play_progress(self, turn):
        if turn.progress_cancelled.is_set() or turn.ended:
            self._stop_progress()
            return
        cue = turn.reasoning_speech
        if cue is None or cue.thread.ident is None:
            return
        if not self.progress_audio:
            self.progress_audio.extend(cue.next_frame())
            if (not self.progress_audio and not self.progress_buffering and cue.thread.is_alive()
                    and self.progress_queued_until is not None
                    and self.progress_queued_until - time.monotonic() < PLAYBACK_LOW_WATER_SECONDS):
                self.progress_buffering = True
        if self.progress_buffering:
            while len(self.progress_audio) < self.reasoning_prebuffer_bytes:
                chunk = cue.next_frame()
                if not chunk:
                    break
                self.progress_audio.extend(chunk)
            if len(self.progress_audio) < self.reasoning_prebuffer_bytes and cue.thread.is_alive():
                return
        if not self.progress_audio:
            if not cue.thread.is_alive():
                if cue.failed:
                    self.log(event="progress_voice_unavailable", generation=turn.generation)
                if self.progress_player is not None and not self.progress_player.stdin.closed:
                    self.progress_player.stdin.close()
                if self.progress_player is None or self.progress_player.poll() is not None:
                    self._stop_progress()
            return
        if self.progress_player is None:
            try:
                self.progress_player = self.start_reasoning_player()
                os.set_blocking(self.progress_player.stdin.fileno(), False)
            except OSError:
                self._stop_progress()
                self.log(event="progress_voice_unavailable", generation=turn.generation)
                return
            self.log(event="progress_voice", generation=turn.generation, reasoning_tokens_per_second=round(cue.rate, 2),
                     speed=1.0, gain_db=REASONING_GAIN_DB, pitch_semitones=REASONING_PITCH_SEMITONES,
                     buffered_ms=len(self.progress_audio) * 1000 // PLAYBACK_BYTES_PER_SECOND,
                     after_talker_request_s=round(time.monotonic() - cue.started, 3))
        elif self.progress_buffering:
            self.log(event="reasoning_playback_rebuffered", generation=turn.generation,
                     buffered_ms=len(self.progress_audio) * 1000 // PLAYBACK_BYTES_PER_SECOND)
        self.progress_buffering = False
        try:
            written = os.write(self.progress_player.stdin.fileno(), self.progress_audio)
        except BlockingIOError:
            return
        except BrokenPipeError:
            self._stop_progress()
            return
        now = time.monotonic()
        self.progress_queued_until = max(now, self.progress_queued_until or now) + written / PLAYBACK_BYTES_PER_SECOND
        del self.progress_audio[:written]

    def _speech_started(self, resumed):
        self._clear_interruption()
        old = self.turn
        self.session.speech_started()
        self.turn = None
        self.speaking = True
        if old is None:
            return
        old.progress_cancelled.set()
        if old.committed_at is None:
            self.log(event="draft_revised", generation=old.generation)
            return
        now = time.monotonic()
        self._stop_player()
        merge = bool(old.password is None and old.pcm and not old.launched_tools
                     and now - old.committed_at < MERGE_WINDOW_SECONDS)
        if merge:
            self.prefix = old.pcm
        else:
            self._retain(old.history(interrupted=True, now=now))
        self.log(event="barge_in", generation=old.generation, merged=merge, resumed=resumed)

    def _retain(self, messages):
        if messages:
            if (len(messages) == 1 and messages[0].get("_phosphor_interrupted") and self.history
                    and len(self.history[-1]) == 1 and self.history[-1][0].get("_phosphor_interrupted")):
                self.history.pop()
            if hasattr(self.boundary, "record_playback"):
                for message in reversed(messages):
                    if message["role"] == "assistant" and message.get("content"):
                        self.boundary.record_playback(message["content"])
                        break
            self.history.append(messages)
            if self.recorder is not None and (len(messages) > 1 or not messages[0].get("_phosphor_interrupted")):
                self.recorder.record(messages)

    def feed(self, seq, pcm):
        if not self.interrupt_replies and self.turn is not None and self.turn.committed_at is not None:
            pcm = bytes(len(pcm))
        self.input_frames.append((seq, pcm))
        self.session.append_audio(seq, pcm, rolling=True)
        update_playback = getattr(self.boundary, "set_playback_active", None)
        if callable(update_playback):
            update_playback(self.turn is not None and self.turn.first_pcm and self.turn.password is None)
        was_paused = getattr(self.boundary, "interruption_pending", False)
        for event in self.boundary.feed(seq, pcm):
            if event.kind == "interruption_pending":
                self.speaking = True
                self.session.discard_before(max(0, seq + 1 - self.preroll_frames))
                self.log(event="interruption_pending", generation=self.turn.generation)
            elif event.kind == "backchannel":
                self.speaking = False
                self.session.discard_before(seq + 1)
                self.log(event="backchannel", generation=self.turn.generation)
            elif event.kind in {"speech_started", "speech_resumed"}:
                self.log(event="speech_detected")
                inventory = getattr(self.tools, "current_resources", None)
                if callable(inventory) and (event.kind == "speech_started" or self.resource_future is None):
                    # Start the read-only device inventory during speech, sharing
                    # its result across revisions of the same acoustic turn.
                    def prefetch_inventory():
                        started = time.monotonic()
                        activity_id = f"resources-{time.monotonic_ns()}"
                        self.log(event="resource_inventory_started", phase="start", activity_id=activity_id)
                        try:
                            return inventory()
                        finally:
                            self.log(event="resource_inventory_finished", phase="end", activity_id=activity_id,
                                     elapsed_s=round(time.monotonic() - started, 3))
                    self.resource_future = self.resource_executor.submit(prefetch_inventory)
                if self.deferred_start is not None:
                    continue
                old = self.turn
                if (old is not None and old.committed_at is not None and not old.first_pcm
                        and old.password is None and callable(getattr(self.runtime.backplane, "classify_interruption_audio", None))):
                    self.deferred_start = max(0, seq - self.preroll_frames + 1)
                    self.speaking = True
                    self.log(event="interruption_pending", generation=old.generation)
                else:
                    self._speech_started(event.kind == "speech_resumed")
                    if event.kind == "speech_started" and not was_paused:
                        self.session.discard_before(max(0, seq + 1 - self.preroll_frames))
            elif (event.kind == "preview" and self.turn is None and self.deferred_start is None
                  and self.tools.password_request is None and self.runtime.backplane.direct_acoustic_streaming):
                self._draft(event.through_seq, preparing=True)
            elif (event.kind == "draft" and self.deferred_start is None
                  and (self.turn is None or self.turn.preparing)):
                self._draft(event.through_seq)
            elif event.kind == "commit":
                if self.deferred_start is not None:
                    self._capture_interruption(event.through_seq)
                elif self.turn is not None and self.turn.committed_at is None:
                    self._commit_current()
        if not self.speaking or self.deferred_start is not None:
            self.session.discard_before(max(0, seq + 1 - self.preroll_frames))

    def _event(self, turn, event):
        if isinstance(event, NativeSpeechFrame):
            voiced = np.any(np.abs(np.frombuffer(event.pcm, dtype="<i2").astype(np.int32)) > 30)
            turn.received += len(event.pcm)
            if voiced:
                turn.last_voiced_frame_end = turn.received
            if voiced and not turn.first_generated_pcm:
                turn.first_generated_pcm = True
                receipt = {}
                if os.environ.get("PHOSPHOR_NATIVE_DUPLEX_TIMING") == "1":
                    receipt["pcm_sha256"] = sha256(event.pcm).hexdigest()
                    receipt["monotonic_ns"] = time.monotonic_ns()
                self.log(event="first_generated_pcm", generation=turn.generation,
                         after_turn_commit_s=round(time.monotonic() - turn.committed_at, 3), **receipt)
            self.pending_audio.extend(event.pcm)
            if self.adaptive_playback:
                now = time.monotonic()
                if turn.first_frame_at is None:
                    turn.first_frame_at = now
                    turn.first_frame_end = turn.received
                elif now - turn.first_frame_at > (PLAYBACK_CADENCE_SAMPLE_SECONDS if self.conservative_refill else 0):
                    # A burst already waiting in the queue cannot establish
                    # a sustained synthesis rate from one playback poll.
                    turn.synthesis_rate = ((turn.received - turn.first_frame_end)
                                           / PLAYBACK_BYTES_PER_SECOND / (now - turn.first_frame_at))
                    turn.synthesis_was_slow = turn.synthesis_rate < 1.0
            return
        if isinstance(event, NativeSpeechFailure):
            turn.failed = True
            turn.segment_complete = True
            turn.failure_type = event.error_type or "NativeSpeechFailure"
            self.log(event="voice_speech_failed", generation=turn.generation,
                     error_type=turn.failure_type, detail=event.message[:512],
                     received_pcm_bytes=turn.received, submitted_pcm_bytes=turn.submitted)
            return
        if not turn.failed:
            turn.close_segment()
        if isinstance(event, NativeSpeechSegmentDone):
            turn.segment_complete = True
            self.log(event="voice_progress_segment_done", generation=turn.generation,
                     received_pcm_bytes=turn.received)
        elif isinstance(event, NativeAssistantTurn):
            if event.disposition == "ignored":
                turn.ignored = True
                turn.progress_cancelled.set()
                return
            message = event.as_message()
            turn.messages.append(message)
            if event.text:
                start = turn.speech[-1].end if turn.speech else 0
                if start is None:
                    start = turn.received
                if turn.received == start:
                    turn.buffering_pcm = True
                    turn.segment_complete = False
                    turn.playback_queued_until = None
                    turn.first_frame_at = None
                    turn.synthesis_rate = 0.0
                # A native streamed prefix may have reached the player before
                # the final text event. Associate those bytes with the utterance.
                turn.speech.append(_Speech(message, start))
            if event.calls:
                self.log(event="tool_call", names=[call.name for call in event.calls], generation=turn.generation)
        elif isinstance(event, NativeToolResult):
            turn.segment_complete = True
            turn.messages.append(event.as_message())
            data = event.data if isinstance(event.data, dict) else {}
            detail = {}
            if event.call.name == "delegate" and event.status == "ok":
                detail.update(family=data.get("family"), selected_tools=data.get("available_tools", []))
            if event.status == "error" and isinstance(error := data.get("error"), str) and error.isascii() and error.isidentifier():
                detail["error_code"] = error
                if event.call.name == "computer":
                    for field in ("failure_id", "cause", "failed_action", "failed_step", "backend", "completed_actions", "retry_mode"):
                        if field in data:
                            detail[field] = data[field]
            if self.log_voice_diagnostics:
                action = event.call.arguments.get("action")
                if isinstance(action, str) and len(action) <= 48 and action.isascii() and action.isidentifier():
                    detail["action"] = action
                if type(data.get("matching_count")) is int:
                    detail["matching_count"] = data["matching_count"]
                if data.get("skill_effect_verified") is True:
                    detail["skill_effect_verified"] = True
                    if data.get("final_action") is True:
                        detail["final_action"] = True
                if isinstance(hops := data.get("verified_hops"), list):
                    detail["verified_hops"] = len(hops)
                if type(data.get("http_status")) is int:
                    detail["http_status"] = data["http_status"]
            self.log(event="tool_result", name=event.call.name, status=event.status, generation=turn.generation, **detail)
            if event.call.name == THINKING_TOOL and event.status == "ok" and isinstance(event.data, dict):
                self.progress_enabled = event.data.get("enabled") is True
                if not self.progress_enabled:
                    turn.progress_cancelled.set()
            if event.call.name == "terminal_session" and event.status == "ok" and isinstance(event.data, dict):
                handle = event.data.get("terminal_password_prompt")
                if isinstance(handle, str) and TERMINAL_HANDLE.fullmatch(handle):
                    turn.prompts.add(handle)
        elif isinstance(event, AcousticTurnDone):
            turn.ended = True
            turn.failed |= event.status != "ok"
            detail = {"error_code": event.error_code} if event.error_code else {}
            if event.status != "ok":
                turn.failure_type = event.error_code or "GenerationFailed"
                if self.log_voice_diagnostics and event.error:
                    detail["detail"] = event.error[:512]
            self.log(event="voice_generation_finished", generation=turn.generation, status=event.status,
                     received_pcm_bytes=turn.received, **detail)

    def _playback_ready(self, turn):
        if turn.ended or turn.segment_complete or not turn.buffering_pcm:
            return True
        if len(self.pending_audio) < self.prebuffer_bytes:
            return False
        if not self.adaptive_playback or len(self.pending_audio) >= MAX_PLAYBACK_LEAD_BYTES:
            return True
        if self.stream_native_speech or self.conservative_refill:
            # Once playback catches up to the producer, drain the rest of this segment
            # together so short arrivals cannot split it into more fragments.
            if self.conservative_refill and turn.playback_queued_until is not None:
                return False
            # A slow producer would drain the lead and leave a gap between
            # blocks. Recheck the rate on each arrival until the segment ends.
            if 0 < turn.synthesis_rate < 1.0:
                return False
            # A first packet cannot establish a rate. Keep slow cadence evidence
            # across segments until new frames show that synthesis has recovered.
            return (turn.synthesis_rate >= 1.0 or (self.stream_native_speech and turn.first_pcm)
                    or (len(self.pending_audio) >= 480 * PLAYBACK_BYTES_PER_SECOND // 1000
                        and not (self.conservative_refill and turn.synthesis_was_slow)))
        # A fixed startup buffer drains repeatedly when synthesis is slower
        # than playback. Keep collecting the original PCM until the producer
        # is ahead of real time or the segment is complete. A refill means
        # the initial rate was optimistic, so wait for the remaining segment.
        if turn.submitted >= turn.first_frame_end and turn.first_frame_at is not None:
            return False
        return turn.synthesis_rate >= 1.05 and len(self.pending_audio) >= 1.5 * PLAYBACK_BYTES_PER_SECOND

    def play(self):
        self._resolve_interruption()
        turn = self.turn
        if turn is None or turn.committed_at is None or getattr(self.boundary, "interruption_pending", False):
            return
        if self.direct_playback and self.player is not None and self.player.stdin.closed:
            if self.player.poll() is None:
                return
            if self.player.returncode:
                turn.failed = True
                turn.failure_type = "PlaybackPipeClosed"
            self.player = None
        pending_before_receive = bool(self.pending_audio)
        while not turn.ended and (not self.pending_audio or not self._playback_ready(turn)):
            output = self.session.receive(timeout=0)
            if output is None:
                break
            if output.generation != turn.generation or isinstance(output.event, AcousticTurnCancelled):
                continue
            self._event(turn, output.event)
        if (not turn.buffering_pcm and not turn.segment_complete and not turn.ended
                and turn.playback_queued_until is not None):
            lead = turn.playback_queued_until - time.monotonic()
            if self.conservative_refill:
                # Recover only after the estimated queue runs out, even if
                # another frame has arrived since the previous playback poll.
                refill = lead <= 0 and not pending_before_receive
            else:
                refill = lead < PLAYBACK_LOW_WATER_SECONDS and not self.pending_audio
            if refill:
                turn.buffering_pcm = True
                if self.conservative_refill:
                    turn.synthesis_was_slow = True
                self.log(event="voice_playback_refill_requested", generation=turn.generation)
        if (self.interruption is not None or self.deferred_start is not None) and self.pending_audio and not turn.first_pcm:
            return
        if self.pending_audio and self._playback_ready(turn):
            if turn.buffering_pcm:
                turn.buffering_pcm = False
                self.log(event="voice_playback_buffer", generation=turn.generation,
                         buffered_ms=len(self.pending_audio) * 1000 // PLAYBACK_BYTES_PER_SECOND,
                         target_ms=self.prebuffer_bytes * 1000 // PLAYBACK_BYTES_PER_SECOND,
                         synthesis_rate=round(turn.synthesis_rate, 3),
                         recent_slow_synthesis=turn.synthesis_was_slow,
                         segment_complete=turn.segment_complete or turn.ended)
            if self.player is None:
                self._stop_progress()
                self.player = self.start_player()
                os.set_blocking(self.player.stdin.fileno(), False)
                turn.playback_started = time.monotonic()
            try:
                written = os.write(self.player.stdin.fileno(), self.pending_audio)
            except BlockingIOError:
                return
            except BrokenPipeError:
                self._speech_started(False)
                self.speaking = False
                self.log(event="turn_failed", error_type="PlaybackPipeClosed")
                return
            if not turn.first_pcm and np.any(np.abs(np.frombuffer(
                self.pending_audio[:written & ~1], dtype="<i2",
            ).astype(np.int32)) > 30):
                turn.first_pcm = True
                self.log(event="first_non_silent_pcm", generation=turn.generation, speaker_stream=True,
                         after_turn_commit_s=round(time.monotonic() - turn.committed_at, 3))
            turn.submitted += written
            now = time.monotonic()
            turn.playback_queued_until = max(now, turn.playback_queued_until or now) + written / PLAYBACK_BYTES_PER_SECOND
            del self.pending_audio[:written]
        elif self.player is None and not turn.ignored:
            self._play_progress(turn)
        drain = turn.ended or (self.direct_playback and turn.segment_complete)
        if drain and self.player is not None and not self.pending_audio and not self.player.stdin.closed:
            self.player.stdin.close()
        if turn.ended and (self.player is None or self.player.poll() is not None):
            self._stop_progress()
            if not turn.failed and turn.ignored:
                self.log(event="turn_ignored", generation=turn.generation, retained_turns=len(self.history))
            elif not turn.failed and turn.first_pcm and (self.player is None or self.player.returncode == 0):
                self._retain(turn.history())
                if turn.password is None and self.preferences_root is not None:
                    for segment in turn.speech:
                        if segment.voiced and segment.end is not None and segment.end <= turn.submitted:
                            spoken = segment.heard(turn.submitted)
                            publish_runtime_event(self.preferences_root, {
                                "event": "voice_played", "generation": turn.generation, "character_count": len(spoken),
                            }, detail=spoken)
                if len(turn.prompts) == 1 and turn.messages and turn.messages[-1]["content"] == PASSWORD_REQUEST:
                    self.tools.password_request = next(iter(turn.prompts)), time.monotonic() + 75
                self.log(event="turn_complete", generation=turn.generation, retained_turns=len(self.history),
                         received_pcm_bytes=turn.received, submitted_pcm_bytes=turn.submitted)
            else:
                self._retain(turn.history(interrupted=True, now=time.monotonic()))
                self.log(event="turn_failed", generation=turn.generation, error_type=turn.failure_type or "DuplexTurnFailed",
                         received_pcm_bytes=turn.received, submitted_pcm_bytes=turn.submitted)
            self.player = None
            self.session.playback_finished(turn.generation)
            self.turn = None
            if self.interruption is not None:
                self.interruption.cancelled.set()
                if turn.ignored and self.followup_pcm is None:
                    self.followup_pcm = self.pending_interruption.pcm if self.pending_interruption else self.interruption.pcm
                self.interruption = self.pending_interruption = None
            if self.followup_pcm is not None and self.deferred_start is None:
                followup, self.followup_pcm = self.followup_pcm, None
                self._draft(pcm=followup)
                self._commit_current()


@contextmanager
def _live_validation_audio(enabled, log):
    if not enabled:
        yield None
        return
    with TemporaryDirectory(prefix="phosphor-voice-check-") as directory, socket.socket(
        socket.AF_UNIX, socket.SOCK_DGRAM,
    ) as receiver:
        endpoint = os.path.join(directory, "audio.sock")
        receiver.bind(endpoint)
        receiver.setblocking(False)
        log(event="voice_validation_ready", socket=endpoint, frame_bytes=INPUT_FRAME_BYTES)
        yield receiver


def _capture_stream(source, channels, channel, loop, verify_route, ready, replay, *, hardware_echo=None):
    command = ["parec", "--raw", "--device", source, "--format=s16le", "--rate=16000",
               f"--channels={channels}", "--latency-msec=35", "--client-name=Phosphor microphone",
               "--stream-name=Phosphor duplex input"]
    if hardware_echo is not None:
        # Keep the 20 ms read cadence. The kernel can hold input until a
        # temporary stall in inference or playback clears without losing it.
        command = ["arecord", "-D", source, "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "6",
                   "--buffer-time=1000000", "--period-time=20000"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as capture:
        try:
            size = INPUT_FRAME_BYTES * channels
            seq, pending = 0, bytearray()
            fixture = None
            fixture_index = 0
            last_voiced = -1
            fd = capture.stdout.fileno()
            last_capture = time.monotonic()
            check_at = last_capture + 0.25
            peak = 0
            while True:
                now = time.monotonic()
                if now >= check_at:
                    if hardware_echo is None:
                        verify_route(capture.pid)
                    else:
                        level = profile_record(loop.preferences_root).with_suffix(".level")
                        with suppress(OSError):
                            write_file(level, str(peak / 32768))
                        peak = 0
                    check_at = now + 0.35
                if select.select([fd], [], [], 0.015)[0]:
                    payload = os.read(fd, size - len(pending))
                    if not payload:
                        raise AudioRouteChanged("the microphone stream ended")
                    last_capture = time.monotonic()
                    pending.extend(payload)
                    if len(pending) == size:
                        if hardware_echo is not None:
                            pcm = hardware_echo.process(np.frombuffer(pending, dtype="<i2").reshape(-1, channels))
                            peak = max(peak, np.abs(np.frombuffer(pcm, dtype="<i2").astype(np.int32)).max())
                        else:
                            pcm = bytes(pending) if channels == 1 else np.frombuffer(
                                pending, dtype="<i2").reshape(-1, channels)[:, channel].tobytes()
                        pending.clear()
                        if replay is not None:
                            # Recorded-input qualification uses the actual capture
                            # clock and speaker route, with fixture silence between
                            # packets. Ambient microphone speech must not enter
                            # a frozen replay or contaminate its retained history.
                            pcm = bytes(INPUT_FRAME_BYTES)
                            if fixture is None:
                                with suppress(BlockingIOError):
                                    packet = replay.recv(131073)
                                    if len(packet) == INPUT_FRAME_BYTES:
                                        pcm = packet
                                    elif packet.startswith(b"PCMF") and 8 < len(packet) <= 131072:
                                        # An entire short recording can be clocked on the
                                        # capture stream, without inter-packet silence.
                                        frames, trailing = divmod(len(packet) - 8, INPUT_FRAME_BYTES)
                                        voiced = int.from_bytes(packet[4:8], "little")
                                        if not trailing and voiced < frames:
                                            fixture = memoryview(packet)[8:]
                                            fixture_index = 0
                                            last_voiced = voiced
                            if fixture is not None:
                                offset = fixture_index * INPUT_FRAME_BYTES
                                pcm = bytes(fixture[offset:offset + INPUT_FRAME_BYTES])
                                if fixture_index == last_voiced:
                                    loop.log(event="fixture_last_voice", seq=seq, capture_clock_s=time.monotonic())
                                fixture_index += 1
                                if fixture_index * INPUT_FRAME_BYTES == len(fixture):
                                    loop.log(event="fixture_end", seq=seq, frame_count=fixture_index)
                                    fixture = None
                        if seq == 0:
                            ready()
                        loop.feed(seq, pcm)
                        seq += 1
                elif now - last_capture >= 3:
                    raise AudioRouteChanged("the microphone stream stopped sending audio")
                loop.play()
        finally:
            # A full stdout pipe can trap arecord inside a blocking write
            # during shutdown. Release it before restoring the desktop card.
            capture.stdout.close()
            capture.terminate()
            try:
                capture.wait(timeout=4)
            except subprocess.TimeoutExpired:
                capture.kill()
                capture.wait(timeout=2)


def run_microphone(source, sink, channels, channel, vad, profile, runtime, embed, tools,
                   player, password_reply, log, ready, *, reasoning_player=None, with_aec=True,
                   preferences_root=None, prefer_default=False):
    from .learned_duplex import load_turn_policy, speech_boundaries

    turn_policy = load_turn_policy(log, backplane=runtime.backplane)
    history = deque(maxlen=6)
    waiting = False
    validation_audio = profile.get("live_validation_audio") is True
    validation_recording = validation_audio and profile.get("live_validation_record_memory") is True
    recording = (EpisodeRecorder(tools, log, recorded_validation=validation_recording)
                 if profile.get("episodic_memory", False) and (not validation_audio or validation_recording)
                 else nullcontext())
    with _stop_on_signal(), recording as recorder, _live_validation_audio(validation_audio, log) as replay:
        while True:
            try:
                if preferences_root is not None:
                    restore_profile(preferences_root, source=source, sink=sink)
                physical = prefer_high_fidelity_output(*select_devices(source, sink, prefer_default=prefer_default))
                direct = None
                if profile.get("direct_usb_playback") and physical[1].startswith("alsa_output.usb-"):
                    direct = direct_device(physical[1])
                card = None
                if direct and with_aec and preferences_root is not None:
                    card = duplex_card(*physical, channels, channel)
                capture_channels, capture_channel = (1, 0) if with_aec and not card else (channels, channel)
                with ExitStack() as routes:
                    hardware_echo = None
                    if card:
                        hardware_echo = routes.enter_context(reserve_card(preferences_root, card, *physical, direct))
                        microphone, speaker = direct, None
                        log(event="voice_input_selected", backend="alsa", echo_reference="hardware", channels=channels)
                    else:
                        microphone, speaker = routes.enter_context(echo_cancel(
                            *physical, with_aec, channel=channel, full_mix=not validation_audio, direct_output=bool(direct)))
                    if with_aec and not card:
                        reference = "phosphor" if direct or speaker != physical[1] else "speaker_mix"
                        log(event="echo_reference_ready", reference=reference)
                    if direct:
                        log(event="voice_output_selected", backend="alsa", sink=physical[1], device=direct)
                        def direct_player(gain=1.0):
                            volume = profile.get("playback_volume", 100)
                            return start_direct_player(direct, speaker if with_aec else None, gain * volume / 100)
                        reply_player = direct_player
                        progress_player = lambda: direct_player(10 ** (REASONING_GAIN_DB / 20))
                    else:
                        reply_player = lambda: player(speaker)
                        progress_player = lambda: (reasoning_player or player)(speaker)
                    vad.reset()
                    silence = profile.get("turn_silence_ms", 512)
                    detector = speech_boundaries(turn_policy, log, vad.stream_probabilities, silence, start_ms=128)
                    try:
                        progress_enabled = tools.thinking_status()
                    except (httpx.HTTPError, ValueError):
                        progress_enabled = False
                    loop = DuplexVoice(profile, runtime, embed, tools, detector, reply_player,
                                       password_reply, log, history=history, recorder=recorder,
                                       progress_enabled=progress_enabled,
                                       reasoning_player=progress_player,
                                       preferences_root=preferences_root)
                    loop.direct_playback = bool(direct)
                    loop.hardware_reference = hardware_echo is not None

                    def verify_route(pid):
                        sources = _inventory("sources")
                        if select_devices(source, sink, sources, prefer_default=prefer_default) != physical:
                            raise AudioRouteChanged("the selected audio device changed")
                        if restore_capture(pid, microphone, sources):
                            log(event="microphone_route_restored", source=microphone)

                    def listening():
                        nonlocal waiting
                        ready(*physical)
                        waiting = False

                    try:
                        loop.warm_native_prefix()
                        if loop.stream_native_speech:
                            # Exercise the selected voice and single-session graphs privately.
                            started = time.monotonic()
                            pcm_bytes = sum(len(frame) for frame in runtime.speech.frames(
                                "This is a voice and sound check.", profile["language"]))
                            log(event="voice_synthesis_warmup", received_pcm_bytes=pcm_bytes,
                                elapsed_s=round(time.monotonic() - started, 3))
                        _capture_stream(microphone, capture_channels, capture_channel, loop,
                                        verify_route, listening, replay, hardware_echo=hardware_echo)
                    finally:
                        loop.close()
            except AudioRouteChanged as error:
                if not waiting:
                    log(event="microphone_reconnecting", reason=str(error))
                    waiting = True
                time.sleep(0.5)
