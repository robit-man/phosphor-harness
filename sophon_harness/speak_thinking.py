"""Persist the optional reasoning voice and stream it through the resident Talker."""

from collections import deque
from contextlib import suppress
import json
import os
from queue import Empty, Full, Queue
from tempfile import NamedTemporaryFile
from threading import Thread
import time

TOOL_NAME = "speak-thinking"
SPEAK_THINKING_TOOL = {"type": "function", "function": {
    "name": TOOL_NAME,
    "description": "Control whether the device speaks its live reasoning aloud at an accelerated rate. "
                   "Use enabled true or false to change the persistent setting on the user's request. "
                   "Omit enabled to read the setting. Normal replies keep their regular voice and speed.",
    "parameters": {"type": "object", "properties": {"enabled": {"type": "boolean"}},
                   "additionalProperties": False},
}}

def read_setting(path):
    try:
        return json.loads(path.read_text()).get("enabled") is True
    except FileNotFoundError:
        return False


def write_setting(path, enabled):
    with NamedTemporaryFile(dir=path.parent, mode="w", prefix=".speak-thinking.", delete=False) as file:
        json.dump({"enabled": enabled}, file)
        file.write("\n")
    os.replace(file.name, path)


class ReasoningRate:
    """Smooth the time between reasoning outputs without retaining their text."""

    def __init__(self):
        self.samples = deque()

    def observe(self, count, now=None):
        stamp = time.monotonic() if now is None else now
        self.samples.append((stamp, count))
        while len(self.samples) > 1 and self.samples[0][0] < stamp - 1.25:
            self.samples.popleft()
        elapsed = stamp - self.samples[0][0]
        if elapsed < 0.35:
            return None
        return sum(count for _, count in list(self.samples)[1:]) / elapsed


class ProgressChatStream:
    """Send reasoning deltas to the opt-in player while assembling the regular chat result."""

    def __init__(self, on_reasoning):
        self.on_reasoning = on_reasoning
        self.rate = ReasoningRate()
        self.predicted = 0
        self.parts = []
        self.calls = {}
        self.finish_reason = None

    def feed(self, frame):
        choices = frame.get("choices") or ()
        if not choices:
            return
        choice = choices[0]
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning_content")
        rate = None
        predicted = (frame.get("timings") or {}).get("predicted_n")
        if type(predicted) is int and predicted > self.predicted:
            if isinstance(reasoning, str) and reasoning:
                rate = self.rate.observe(predicted - self.predicted)
            self.predicted = predicted
        if isinstance(reasoning, str) and reasoning:
            self.on_reasoning(reasoning, rate)
        if delta.get("content"):
            self.parts.append(delta["content"])
        for fragment in delta.get("tool_calls") or ():
            call = self.calls.setdefault(fragment["index"], {"type": "function", "function": {"name": "", "arguments": ""}})
            if fragment.get("id"):
                call["id"] = fragment["id"]
            for key, value in (fragment.get("function") or {}).items():
                if key in call["function"] and isinstance(value, str):
                    call["function"][key] += value
        if choice.get("finish_reason"):
            self.finish_reason = choice["finish_reason"]

    def response(self):
        message = {"role": "assistant", "content": "".join(self.parts) or None}
        if self.calls:
            message["tool_calls"] = [self.calls[index] for index in sorted(self.calls)]
        return {"choices": [{"finish_reason": self.finish_reason, "message": message}]}


def playback_speed(tokens_per_second):
    return min(2.1, max(1.12, 1 + tokens_per_second / 32))


class ProgressPCM:
    """Lower the cue bandwidth and raise pitch and tempo as frames arrive."""

    gain = 10 ** (-5 / 20)

    def __init__(self, speed):
        self.step = speed / 2  # Pair 24 kHz source samples, then resample to 24 kHz.
        self.position = 0.0
        self.carry = b""

    def convert(self, pcm):
        import numpy as np

        pcm = self.carry + pcm
        end = len(pcm) & ~3
        self.carry = pcm[end:]
        samples = np.frombuffer(pcm[:end], dtype="<i2").reshape(-1, 2).mean(axis=1)
        if not len(samples):
            return b""
        positions = np.arange(self.position, len(samples), self.step)
        self.position += len(positions) * self.step - len(samples)
        return (np.interp(positions, np.arange(len(samples)), samples) * self.gain).astype("<i2").tobytes()


class LiveReasoningSpeech:
    """Stream plain reasoning spans through a separate session on the same Talker."""

    def __init__(self, speech, language, cancelled):
        self.rate = 0.0
        self.cancelled = cancelled
        self.text = Queue(maxsize=8)
        self.audio = Queue(maxsize=12)
        self.pending_text = ""
        self.blocked_by_markup = False
        self.failed = False
        self.started = None
        self.thread = Thread(target=self._synthesize, args=(speech, language), daemon=True)

    @property
    def speed(self):
        return playback_speed(self.rate)

    def feed(self, fragment, rate):
        if self.cancelled.is_set() or self.blocked_by_markup:
            return
        if rate is not None:
            self.rate = rate
        if any(char in "[]<>{}`|" or not (char.isprintable() or char.isspace()) for char in fragment):
            self.blocked_by_markup = True
            self.pending_text = ""
            return
        self.pending_text += fragment
        if self.pending_text.rstrip().endswith((".", "!", "?", "。", "！", "？")):
            end = len(self.pending_text)
        elif len(self.pending_text) >= 24:
            end = max(self.pending_text.rfind(" "), self.pending_text.rfind("\n")) + 1
            if not end and len(self.pending_text) >= 48:
                end = len(self.pending_text)
        else:
            return
        if not end:
            return
        chunk, self.pending_text = self.pending_text[:end], self.pending_text[end:]
        if not chunk.strip():
            return
        try:
            self.text.put_nowait(chunk)
        except Full:
            self.cancelled.set()
            return
        if self.started is None:
            self.started = time.monotonic()
            self.thread.start()

    def _synthesize(self, speech, language):
        from training_suite.sophon_speech import SophonSpeechError

        language = language.lower().split("-")[0]
        converter = ProgressPCM(self.speed)
        try:
            with speech.connect() as socket:
                voice = speech.voice or f"brand_{language}"
                socket.send(json.dumps({"type": "start", "lang": language, "voice": voice}))
                ready = speech.voice is None
                try:
                    while not self.cancelled.is_set():
                        if ready:
                            with suppress(Empty):
                                while not self.cancelled.is_set():
                                    chunk = self.text.get_nowait()
                                    socket.send(json.dumps({"type": "text", "t": chunk}, ensure_ascii=False))
                        try:
                            frame = socket.recv(timeout=0.04)
                        except TimeoutError:
                            continue
                        if self.cancelled.is_set():
                            break
                        if isinstance(frame, str):
                            event = json.loads(frame)
                            if event == {"type": "voice.ready", "voice": voice, "language": language}:
                                ready = True
                            elif event.get("type") == "done":
                                break
                            else:
                                raise ValueError("unexpected reasoning speech event")
                        elif ready and frame and len(frame) % 2 == 0:
                            converter.step = self.speed / 2
                            self.audio.put_nowait(converter.convert(frame))
                finally:
                    with suppress(Exception):
                        socket.send('{"type":"cancel"}')
        except Full:
            self.cancelled.set()
        except (OSError, SophonSpeechError, ValueError):
            self.failed = not self.cancelled.is_set()

    def next_frame(self):
        try:
            return self.audio.get_nowait()
        except Empty:
            return b""
