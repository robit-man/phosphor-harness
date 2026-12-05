"""Persist the optional progress voice and render its local, low-volume cues."""

from collections import deque
from contextlib import closing
import json
import os
from queue import Empty, SimpleQueue
import re
from tempfile import NamedTemporaryFile
from threading import Thread
import time

TOOL_NAME = "speak-thinking"
SPEAK_THINKING_TOOL = {"type": "function", "function": {
    "name": TOOL_NAME,
    "description": "Turn the audible progress voice on or off, or read its durable setting.",
    "parameters": {"type": "object", "properties": {"enabled": {"type": "boolean"}},
                   "additionalProperties": False},
}}

_ENABLE = re.compile(
    r"(?:please )?(?:(?:let me|can i) hear (?:your thoughts|you think|your thinking|what you're thinking)|think out loud|"
    r"(?:speak|say) (?:your )?(?:thoughts|thinking)(?: out loud| aloud)?|"
    r"(?:turn on|enable) (?:the )?(?:speak[- ]thinking(?: tool)?|thinking voice|progress voice)|"
    r"turn (?:the )?(?:thinking voice|speak[- ]thinking) on)(?: please)?", re.I,
)
_DISABLE = re.compile(
    r"(?:please )?(?:stop (?:speaking|saying) (?:your )?(?:thoughts|thinking)|keep your (?:thoughts|thinking) quiet|"
    r"(?:turn off|disable|mute|stop) (?:the )?(?:speak[- ]thinking(?: tool)?|thinking voice|progress voice)|"
    r"turn (?:the )?(?:thinking voice|speak[- ]thinking) off)(?: please)?", re.I,
)


def requested_setting(text):
    if not isinstance(text, str):
        return None
    clean = " ".join(text.strip().replace("’", "'").rstrip(".!?").split())
    if _ENABLE.fullmatch(clean):
        return True
    if _DISABLE.fullmatch(clean):
        return False
    return None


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
    """Assemble public chat fields and count private reasoning tokens without storing them."""

    def __init__(self, on_rate):
        self.on_rate = on_rate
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
        predicted = (frame.get("timings") or {}).get("predicted_n")
        if type(predicted) is int and predicted > self.predicted:
            if delta.get("reasoning_content"):
                rate = self.rate.observe(predicted - self.predicted)
                if rate is not None:
                    self.on_rate(rate)
            self.predicted = predicted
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


class LiveProgressCue:
    """Receive a short cue from the same resident Talker as the spoken answer."""

    def __init__(self, speech, language, rate, cancelled):
        self.rate = rate
        self.speed = playback_speed(rate)
        self.cancelled = cancelled
        self.audio = SimpleQueue()
        self.failed = False
        self.started = time.monotonic()
        self.thread = Thread(target=self._synthesize, args=(speech, language), daemon=True)
        self.thread.start()

    def _synthesize(self, speech, language):
        from training_suite.sophon_speech import SophonSpeechError

        converter = ProgressPCM(self.speed)
        remaining = 72_000  # At most 1.5 seconds of original Talker audio per turn.
        text = {"zh": "请稍等。", "ja": "少々お待ちください。"}.get(language.lower().split("-")[0], "One moment.")
        try:
            with closing(speech.frames(text, language, cancelled=self.cancelled)) as frames:
                for pcm in frames:
                    if self.cancelled.is_set():
                        return
                    clip = pcm[:remaining]
                    remaining -= len(clip)
                    self.audio.put(converter.convert(clip))
                    if not remaining:
                        return
        except (OSError, SophonSpeechError, ValueError):
            self.failed = not self.cancelled.is_set()

    def next_frame(self):
        try:
            return self.audio.get_nowait()
        except Empty:
            return b""
