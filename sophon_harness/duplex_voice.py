"""Run the native acoustic session over a continuously open local audio stream."""

from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import os
import select
import signal
import subprocess
from threading import Event
import time

import httpx
import numpy as np
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_acoustic_session import (
    INPUT_FRAME_BYTES, AcousticTurnCancelled, AcousticTurnDone, AcousticTurnSession,
)
from training_suite.sophon_runtime import NativeSpeechFailure, NativeSpeechFrame, NativeToolResult
from training_suite.sophon_vad import SophonVoiceBoundaries

from .episode_recording import EpisodeRecorder
from .pulse_audio import AudioRouteChanged, _inventory, echo_cancel, restore_capture, select_devices
from .speak_thinking import LiveReasoningSpeech, TOOL_NAME as THINKING_TOOL
from .terminal_input import PASSWORD_REQUEST, TERMINAL_HANDLE


PLAYBACK_BYTES_PER_SECOND = 48_000
MERGE_WINDOW_SECONDS = 2.0
PREROLL_FRAMES = 20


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
    committed_at: float | None = None
    pcm: bytes = b""
    heard: str = ""
    password: tuple | None = None
    launched_tools: bool = False
    messages: list = field(default_factory=list)
    speech: list = field(default_factory=list)
    prompts: set = field(default_factory=set)
    received: int = 0
    submitted: int = 0
    playback_started: float | None = None
    prebuffer_started: float | None = None
    first_generated_pcm: bool = False
    first_pcm: bool = False
    ended: bool = False
    failed: bool = False
    progress_cancelled: Event = field(default_factory=Event)
    reasoning_speech: LiveReasoningSpeech | None = None

    def close_segment(self):
        if self.speech and self.speech[-1].end is None:
            self.speech[-1].end = self.received

    def history(self, interrupted=False, now=None):
        if not self.heard or self.password is not None:
            return []
        user = {"role": "user", "content": self.heard}
        if not interrupted:
            return [user, *self.messages]
        drained = 0 if self.playback_started is None else min(
            self.submitted, max(0, int((now - self.playback_started - 0.20) * PLAYBACK_BYTES_PER_SECOND)),
        )
        segments = {id(segment.message): segment.heard(drained) for segment in self.speech}
        results = {message["tool_call_id"] for message in self.messages if message["role"] == "tool"}
        retained = [user]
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


class DuplexVoice:
    """Keep a single generation lane while input and speaker output remain independent."""

    def __init__(self, profile, runtime, embed, tools, boundary, player, password_reply, log, *,
                 history=None, recorder=None, progress_enabled=False):
        self.profile, self.runtime, self.embed, self.tools = profile, runtime, embed, tools
        self.boundary, self.start_player, self.password_reply, self.log = boundary, player, password_reply, log
        self.history = history if history is not None else deque(maxlen=6)
        self.recorder = recorder
        self.turn = None
        self.pending_audio = bytearray()
        prebuffer_ms = profile.get("playback_prebuffer_ms", 500)
        if type(prebuffer_ms) is not int or not 0 <= prebuffer_ms <= 1_000:
            raise ValueError("playback_prebuffer_ms must be an integer between 0 and 1000")
        self.prebuffer_bytes = prebuffer_ms * PLAYBACK_BYTES_PER_SECOND // 1_000
        self.player = None
        self.progress_enabled = progress_enabled
        self.progress_player = None
        self.progress_audio = bytearray()
        self.prefix = b""
        self.speaking = False
        self.number = 0
        self.session = AcousticTurnSession(self._generate, lambda pcm, _cancel: pcm, max_output_events=8)

    def close(self):
        try:
            self._stop_player()
        finally:
            self.session.close()

    def _generate(self, messages, *, media, cancelled, await_commit):
        turn = self.turn
        if turn is None or turn.number != messages[-1].get("voice_turn"):
            return
        turn.pcm = (turn.prefix + media)[-960_000:]
        def progress(text, rate):
            if turn.committed_at is None or cancelled.is_set() or turn.progress_cancelled.is_set():
                return
            if turn.reasoning_speech is None:
                turn.reasoning_speech = LiveReasoningSpeech(
                    self.runtime.speech, self.profile["language"], turn.progress_cancelled,
                )
            turn.reasoning_speech.feed(text, rate)

        options = {"progress": progress} if self.progress_enabled else {}
        with self.runtime.backplane.interruptible(cancelled, **options):
            if turn.password is not None:
                if await_commit() and not cancelled.is_set():
                    reply = self.password_reply(turn.pcm, turn.password)
                    for pcm in self.runtime.speech.frames(reply, self.profile["language"], cancelled=cancelled):
                        yield NativeSpeechFrame(pcm)
                return
            user = {"role": "user", "content": ""}
            model_audio = self.embed(turn.pcm, cancelled)
            try:
                for event in self.tools.run_committed_turn(
                    self.runtime, [*messages[:-1], user], media=model_audio, cancelled=cancelled,
                    await_commit=await_commit, max_new_tokens=self.profile["max_new_tokens"],
                    max_tool_rounds=self.runtime.backplane.tool_rounds, language=self.profile["language"],
                ):
                    turn.heard = model_audio.user_text or ""
                    if isinstance(event, NativeAssistantTurn):
                        if event.text:
                            turn.progress_cancelled.set()
                            speech = turn.reasoning_speech
                            if speech is not None and speech.thread.ident is not None:
                                speech.thread.join(timeout=0.10)
                        if event.calls:
                            turn.launched_tools = True
                    yield event
            finally:
                turn.heard = model_audio.user_text or ""

    def _draft(self, through):
        self.number += 1
        messages = [{"role": "system", "content": self.profile["system_prompt"]}]
        for previous in self.history:
            messages.extend(previous)
        messages.append({"role": "user", "content": "", "voice_turn": self.number})
        turn = self.turn = _Turn(self.number, self.prefix, password=self.tools.password_request)
        turn.generation = self.session.speech_stopped(messages, through_seq=through)
        self.log(event="draft_started", generation=turn.generation)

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
                self.progress_player = self.start_player()
                os.set_blocking(self.progress_player.stdin.fileno(), False)
            except OSError:
                self._stop_progress()
                self.log(event="progress_voice_unavailable", generation=turn.generation)
                return
            self.log(event="progress_voice", generation=turn.generation, reasoning_tokens_per_second=round(cue.rate, 2),
                     speed=round(cue.speed, 2), gain_db=-5,
                     first_frame_s=round(time.monotonic() - cue.started, 3))
        try:
            written = os.write(self.progress_player.stdin.fileno(), self.progress_audio)
        except BlockingIOError:
            return
        except BrokenPipeError:
            self._stop_progress()
            return
        del self.progress_audio[:written]

    def _speech_started(self, resumed):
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
            self.history.append(messages)
            if self.recorder is not None:
                self.recorder.record(messages)

    def feed(self, seq, pcm):
        self.session.append_audio(seq, pcm)
        for event in self.boundary.feed(seq, pcm):
            if event.kind in {"speech_started", "speech_resumed"}:
                self._speech_started(event.kind == "speech_resumed")
            elif event.kind == "draft" and self.turn is None:
                self._draft(event.through_seq)
            elif event.kind == "commit" and self.turn is not None and self.turn.committed_at is None:
                turn = self.turn
                turn.committed_at = time.monotonic()
                if turn.password is not None:
                    self.tools.password_request = None
                self.session.commit(turn.generation)
                self.prefix = b""
                self.speaking = False
                self.log(event="turn_committed", generation=turn.generation)
        if not self.speaking:
            self.session.discard_before(max(0, seq + 1 - PREROLL_FRAMES))

    def _event(self, turn, event):
        if isinstance(event, NativeSpeechFrame):
            if turn.prebuffer_started is None:
                turn.prebuffer_started = time.monotonic()
            if not turn.first_generated_pcm and np.any(np.abs(np.frombuffer(event.pcm, dtype="<i2").astype(np.int32)) > 30):
                turn.first_generated_pcm = True
                self.log(event="first_generated_pcm", generation=turn.generation,
                         after_turn_commit_s=round(time.monotonic() - turn.committed_at, 3))
            turn.received += len(event.pcm)
            self.pending_audio.extend(event.pcm)
            return
        if isinstance(event, NativeSpeechFailure):
            turn.failed = True
            return
        if not turn.failed:
            turn.close_segment()
        if isinstance(event, NativeAssistantTurn):
            message = event.as_message()
            turn.messages.append(message)
            if event.text:
                turn.speech.append(_Speech(message, turn.received))
            if event.calls:
                self.log(event="tool_call", names=[call.name for call in event.calls], generation=turn.generation)
        elif isinstance(event, NativeToolResult):
            turn.messages.append(event.as_message())
            self.log(event="tool_result", name=event.call.name, status=event.status, generation=turn.generation)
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

    def play(self):
        turn = self.turn
        if turn is None or turn.committed_at is None:
            return
        while not turn.ended and (not self.pending_audio or (
            self.player is None and len(self.pending_audio) < self.prebuffer_bytes
        )):
            output = self.session.receive(timeout=0)
            if output is None:
                break
            if output.generation != turn.generation or isinstance(output.event, AcousticTurnCancelled):
                continue
            self._event(turn, output.event)
        waited = turn.prebuffer_started is not None and time.monotonic() - turn.prebuffer_started >= 0.75
        if self.pending_audio and (self.player is not None or turn.ended or waited
                                   or len(self.pending_audio) >= self.prebuffer_bytes):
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
            del self.pending_audio[:written]
        elif self.player is None:
            self._play_progress(turn)
        if turn.ended and self.player is not None and not self.pending_audio and not self.player.stdin.closed:
            self.player.stdin.close()
        if turn.ended and (self.player is None or self.player.poll() is not None):
            self._stop_progress()
            if not turn.failed and turn.first_pcm and (self.player is None or self.player.returncode == 0):
                self._retain(turn.history())
                if len(turn.prompts) == 1 and turn.messages and turn.messages[-1]["content"] == PASSWORD_REQUEST:
                    self.tools.password_request = next(iter(turn.prompts)), time.monotonic() + 75
                self.log(event="turn_complete", generation=turn.generation, retained_turns=len(self.history))
            else:
                self._retain(turn.history(interrupted=True, now=time.monotonic()))
                self.log(event="turn_failed", generation=turn.generation, error_type="DuplexTurnFailed")
            self.player = None
            self.session.playback_finished(turn.generation)
            self.turn = None


def _capture_stream(source, channels, channel, loop, verify_route, ready):
    command = ["parec", "--raw", "--device", source, "--format=s16le", "--rate=16000",
               f"--channels={channels}", "--latency-msec=35", "--client-name=Phosphor microphone",
               "--stream-name=Phosphor duplex input"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as capture:
        try:
            size = INPUT_FRAME_BYTES * channels
            seq, pending = 0, bytearray()
            fd = capture.stdout.fileno()
            last_capture = time.monotonic()
            check_at = last_capture + 0.25
            while True:
                now = time.monotonic()
                if now >= check_at:
                    verify_route(capture.pid)
                    check_at = now + 0.35
                if select.select([fd], [], [], 0.015)[0]:
                    payload = os.read(fd, size - len(pending))
                    if not payload:
                        raise AudioRouteChanged("the microphone stream ended")
                    last_capture = time.monotonic()
                    pending.extend(payload)
                    if len(pending) == size:
                        pcm = bytes(pending) if channels == 1 else np.frombuffer(
                            pending, dtype="<i2").reshape(-1, channels)[:, channel].tobytes()
                        pending.clear()
                        if seq == 0:
                            ready()
                        loop.feed(seq, pcm)
                        seq += 1
                elif now - last_capture >= 3:
                    raise AudioRouteChanged("the microphone stream stopped sending audio")
                loop.play()
        finally:
            capture.terminate()
            capture.wait(timeout=4)


def run_microphone(source, sink, channels, channel, vad, profile, runtime, embed, tools,
                   player, password_reply, log, ready, *, with_aec=True):
    history = deque(maxlen=6)
    if with_aec:
        channels, channel = 1, 0
    waiting = False
    recording = EpisodeRecorder(tools, log) if profile.get("episodic_memory", False) else nullcontext()
    with _stop_on_signal(), recording as recorder:
        while True:
            try:
                physical = select_devices(source, sink)
                with echo_cancel(*physical, with_aec) as (microphone, speaker):
                    vad.reset()
                    detector = SophonVoiceBoundaries(vad.stream_probabilities, start_ms=128)
                    try:
                        progress_enabled = tools.thinking_status()
                    except (httpx.HTTPError, ValueError):
                        progress_enabled = False
                    loop = DuplexVoice(profile, runtime, embed, tools, detector, lambda: player(speaker),
                                       password_reply, log, history=history, recorder=recorder,
                                       progress_enabled=progress_enabled)

                    def verify_route(pid):
                        sources = _inventory("sources")
                        if select_devices(source, sink, sources) != physical:
                            raise AudioRouteChanged("the selected audio device changed")
                        if restore_capture(pid, microphone, sources):
                            log(event="microphone_route_restored", source=microphone)

                    def listening():
                        nonlocal waiting
                        ready(*physical)
                        waiting = False

                    try:
                        _capture_stream(microphone, channels, channel, loop, verify_route, listening)
                    finally:
                        loop.close()
            except AudioRouteChanged as error:
                if not waiting:
                    log(event="microphone_reconnecting", reason=str(error))
                    waiting = True
                time.sleep(0.5)
