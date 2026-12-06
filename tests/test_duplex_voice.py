from contextlib import nullcontext
import subprocess
from threading import Event
import time
from types import SimpleNamespace
import unittest

try:
    from sophon_harness.duplex_voice import INTERRUPTED_TURN_CONTEXT, DuplexVoice
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime
    from training_suite.sophon_speech import SophonSpeechDeadlineExceeded
    from training_suite.sophon_vad import SpeechBoundary
except ModuleNotFoundError as error:
    if error.name != "training_suite":
        raise
    DuplexVoice = None


def frame(value):
    return bytes([value]) * INPUT_FRAME_BYTES


class _Backplane:
    tool_rounds = 2

    def __init__(self, with_tool):
        self.with_tool = with_tool
        self.inputs = []
        self.messages = []
        self.staged = Event()

    def interruptible(self, _cancelled):
        return nullcontext()

    def complete_turn(self, messages, *, media, tools, audio_index, max_new_tokens, cancelled):
        self.messages.append(messages)
        if self.with_tool and messages[-1]["role"] == "user":
            self.inputs.append(media.pcm)
            self.staged.set()
            return NativeAssistantTurn("", (NativeToolCall("clock", "clock", {}),))
        self.inputs.append(media.pcm)
        self.staged.set()
        return NativeAssistantTurn("An audible answer.", ())


class _Speech:
    def __init__(self):
        self.cancelled = Event()
        self.more = None

    def frames(self, text, language, *, cancelled):
        try:
            yield b"\x11\x11" * 960
            if self.more is not None and self.more.wait(1):
                yield b"\x11\x11" * 12_000
            cancelled.wait(2)
        finally:
            if cancelled.is_set():
                self.cancelled.set()


class _Tools:
    password_request = None

    def __init__(self):
        self.dispatches = []

    def run_committed_turn(self, runtime, messages, **options):
        schema = {"type": "function", "function": {"name": "clock", "parameters": {"type": "object"}}}

        def dispatch(call, _cancelled):
            self.dispatches.append(call.id)
            return NativeToolResult(call, "ok", {"hour": 12})

        yield from runtime.run_committed_turn(messages, tools=[schema], dispatch=dispatch, **options)


@unittest.skipIf(DuplexVoice is None, "requires the pinned Fine-Tuning Suite source")
class DuplexVoiceTests(unittest.TestCase):
    def make_loop(self, boundaries, *, with_tool, prebuffer_ms=0):
        backplane, speech, tools = _Backplane(with_tool), _Speech(), _Tools()
        runtime = NativeTurnRuntime(backplane, speech)
        events = []
        detector = SimpleNamespace(feed=lambda seq, _pcm: boundaries.get(seq, ()))
        loop = DuplexVoice(
            {"max_new_tokens": 64, "language": "en", "system_prompt": "Reply briefly.",
             "playback_prebuffer_ms": prebuffer_ms},
            runtime, lambda pcm, _cancelled: SimpleNamespace(pcm=pcm, user_text="Audible input."),
            tools, detector, lambda: subprocess.Popen(["cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL),
            password_reply=lambda *_: self.fail("unexpected password turn"), log=lambda **fields: events.append(fields),
        )
        self.addCleanup(loop.close)
        return loop, backplane, speech, tools, events

    def play_until(self, loop, predicate):
        deadline = time.monotonic() + 1.0
        while not predicate() and time.monotonic() < deadline:
            loop.play()
            time.sleep(0.005)
        self.assertTrue(predicate())

    def test_resuming_a_draft_keeps_audio_and_prevents_speculative_tool_execution(self):
        loop, backplane, speech, tools, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("draft", 1, 1)],
            2: [SpeechBoundary("speech_resumed", 2)],
            3: [SpeechBoundary("draft", 3, 3)],
            4: [SpeechBoundary("commit", 4, 3)],
            5: [SpeechBoundary("speech_started", 5)],
        }, with_tool=True)
        loop.feed(0, frame(1))
        loop.feed(1, frame(2))
        self.assertTrue(backplane.staged.wait(1))
        self.assertEqual(tools.dispatches, [])
        self.assertIsNone(loop.player)
        backplane.staged.clear()
        loop.feed(2, frame(3))
        loop.feed(3, frame(4))
        self.assertTrue(backplane.staged.wait(1))
        self.assertEqual(backplane.inputs[-1], frame(1) + frame(2) + frame(3) + frame(4))
        self.assertEqual(tools.dispatches, [])
        loop.feed(4, frame(0))
        self.play_until(loop, lambda: loop.player is not None)
        player = loop.player
        self.assertEqual(tools.dispatches, ["clock"])
        loop.feed(5, frame(5))
        self.assertIsNotNone(player.poll())
        self.assertTrue(speech.cancelled.wait(1))
        self.assertIn("draft_revised", [event["event"] for event in events])
        interruption = next(event for event in events if event["event"] == "barge_in")
        self.assertFalse(interruption["merged"])

    def test_early_barge_in_merges_audio_before_any_tool_dispatch(self):
        loop, backplane, _, _, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("draft", 1, 1), SpeechBoundary("commit", 1, 1)],
            2: [SpeechBoundary("speech_started", 2)],
            3: [SpeechBoundary("draft", 3, 3)],
        }, with_tool=False)
        loop.feed(0, frame(1))
        loop.feed(1, frame(2))
        self.play_until(loop, lambda: loop.player is not None)
        backplane.staged.clear()
        loop.feed(2, frame(3))
        loop.feed(3, frame(4))
        self.assertTrue(backplane.staged.wait(1))
        self.assertEqual(backplane.inputs[-1], frame(1) + frame(2) + frame(3) + frame(4))
        self.assertTrue(next(event for event in events if event["event"] == "barge_in")["merged"])
        self.assertNotIn(INTERRUPTED_TURN_CONTEXT, backplane.messages[-1][0]["content"])

    def test_interrupted_history_includes_tool_receipts_and_marks_the_next_revised_draft(self):
        loop, backplane, _, tools, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("draft", 1, 1), SpeechBoundary("commit", 1, 1)],
            2: [SpeechBoundary("speech_started", 2)],
            3: [SpeechBoundary("draft", 3, 3)],
            4: [SpeechBoundary("speech_resumed", 4)],
            5: [SpeechBoundary("draft", 5, 5)],
            6: [SpeechBoundary("commit", 6, 5)],
        }, with_tool=True)
        loop.feed(0, frame(1))
        loop.feed(1, frame(2))
        self.play_until(loop, lambda: loop.player is not None)
        self.assertEqual(tools.dispatches, ["clock"])
        backplane.staged.clear()
        loop.feed(2, frame(3))
        loop.feed(3, frame(4))
        self.assertTrue(backplane.staged.wait(1))
        backplane.staged.clear()
        loop.feed(4, frame(5))
        loop.feed(5, frame(6))
        self.assertTrue(backplane.staged.wait(1))
        self.assertEqual(tools.dispatches, ["clock"])
        revised = backplane.messages[-1]
        self.assertIn(INTERRUPTED_TURN_CONTEXT, revised[0]["content"])
        self.assertTrue(any(message["role"] == "tool" and message["tool_call_id"] == "clock"
                            for message in revised))
        self.assertEqual([event["follows_interruption"] for event in events if event["event"] == "draft_started"],
                         [False, True, True])
        loop.feed(6, frame(0))
        self.assertFalse(loop.follows_interruption)

    def test_playback_accumulates_short_chunks_before_starting(self):
        loop, _, speech, _, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0), SpeechBoundary("draft", 0, 0), SpeechBoundary("commit", 0, 0)],
        }, with_tool=False, prebuffer_ms=500)
        speech.more = Event()
        loop.feed(0, frame(1))
        self.play_until(loop, lambda: bool(loop.pending_audio))
        self.assertIsNone(loop.player)
        speech.more.set()
        self.play_until(loop, lambda: loop.player is not None)
        self.assertIn("first_non_silent_pcm", [event["event"] for event in events])

    def test_synthesis_failure_retains_generation_and_type_after_playback_starts(self):
        loop, _, speech, _, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0), SpeechBoundary("draft", 0, 0), SpeechBoundary("commit", 0, 0)],
        }, with_tool=False)

        def frames(*_, **_options):
            yield b"\x11\x11" * 960
            raise SophonSpeechDeadlineExceeded("The worker exceeded its deadline.")

        speech.frames = frames
        loop.feed(0, frame(1))
        self.play_until(loop, lambda: any(event["event"] == "turn_failed" for event in events))
        typed = next(event for event in events if event["event"] == "voice_synthesis_failed")
        terminal = next(event for event in events if event["event"] == "turn_failed")
        self.assertEqual(typed["error_type"], "SophonSpeechDeadlineExceeded")
        self.assertEqual(typed["pcm_bytes_received"], 1920)
        self.assertEqual(terminal["failure_stage"], "speech_synthesis")
        self.assertEqual(terminal["generation"], typed["generation"])
        self.assertEqual(terminal["speaker_exit_code"], 0)
