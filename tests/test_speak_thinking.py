import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from sophon_harness.speak_thinking import (
    LiveProgressCue, ProgressChatStream, ProgressPCM, SPEAK_THINKING_TOOL, playback_speed, read_setting,
    requested_setting, write_setting,
)


class ThinkingVoiceTests(unittest.TestCase):
    def test_toggle_phrases_include_the_request_and_leave_ordinary_questions_alone(self):
        for utterance, state in (
            ("Let me hear your thoughts.", True), ("Think out loud", True),
            ("Can I hear you think?", True), ("Enable speak-thinking", True),
            ("Turn the thinking voice off please.", False), ("Keep your thoughts quiet", False),
            ("What are your thoughts on context sizing?", None),
        ):
            with self.subTest(utterance=utterance):
                self.assertIs(requested_setting(utterance), state)

    def test_setting_survives_a_new_reader(self):
        with TemporaryDirectory() as root:
            file = Path(root) / "speak-thinking.json"
            self.assertFalse(read_setting(file))
            write_setting(file, True)
            self.assertTrue(read_setting(file))
            write_setting(file, False)
            self.assertEqual(json.loads(file.read_text()), {"enabled": False})

    def test_progress_rate_counts_only_reasoning_and_preserves_public_output(self):
        values = []
        stream = ProgressChatStream(values.append)
        with patch("sophon_harness.speak_thinking.time.monotonic", side_effect=[0.0, 0.1, 0.3, 0.45]):
            for tokens in range(1, 5):
                stream.feed({"timings": {"predicted_n": tokens}, "choices": [{"delta": {"reasoning_content": "private"}}]})
        stream.feed({"timings": {"predicted_n": 5}, "choices": [{"delta": {"content": "Public answer."},
                                                                  "finish_reason": "stop"}]})
        self.assertEqual(len(values), 1)
        self.assertAlmostEqual(values[0], 3 / 0.45)
        response = stream.response()
        self.assertEqual(response["choices"][0]["message"]["content"], "Public answer.")
        self.assertNotIn("private", str(response))

    def test_stream_reassembles_native_tool_call_fragments(self):
        stream = ProgressChatStream(lambda _rate: None)
        stream.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call-a", "function": {"name": "get_current_time", "arguments": "{"}},
        ]}}]})
        stream.feed({"choices": [{"finish_reason": "tool_calls", "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "}"}},
        ]}}]})
        choice = stream.response()["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"], [
            {"id": "call-a", "type": "function", "function": {"name": "get_current_time", "arguments": "{}"}},
        ])

    def test_pace_and_gain_affect_the_playback_samples(self):
        raw = np.array([10000, 10000, -10000, -10000] * 250, dtype="<i2").tobytes()
        slow = np.frombuffer(ProgressPCM(playback_speed(8)).convert(raw), dtype="<i2")
        fast = np.frombuffer(ProgressPCM(playback_speed(24)).convert(raw), dtype="<i2")
        self.assertLess(len(fast), len(slow))
        self.assertLess(max(abs(fast)), 6000)
        self.assertGreater(playback_speed(24), playback_speed(8))

    def test_live_cue_provides_first_frame_before_talker_finishes(self):
        reached = Event()
        release = Event()
        closed = Event()

        class Talker:
            def frames(self, text, language, *, cancelled):
                self.request = (text, language, cancelled)
                try:
                    yield b"\x00\x02" * 512
                    reached.set()
                    release.wait(timeout=2)
                finally:
                    closed.set()

        talker = Talker()
        cancelled = Event()
        cue = LiveProgressCue(talker, "en", 18, cancelled)
        try:
            self.assertTrue(reached.wait(timeout=2))
            self.assertTrue(cue.next_frame())
            self.assertFalse(closed.is_set())
            self.assertEqual(talker.request, ("One moment.", "en", cancelled))
        finally:
            cancelled.set()
            release.set()
            cue.thread.join(timeout=2)
        self.assertTrue(closed.is_set())

    def test_oral_toggle_routes_through_the_committed_native_tool(self):
        try:
            from sophon_harness.ornith import OrnithBackplane
            from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime
        except ModuleNotFoundError as error:
            if error.name != "training_suite":
                raise
            self.skipTest("requires pinned Fine-Tuning Suite source")

        def handler(_request):
            self.fail("the direct setting command should use the native tool")

        calls = []

        def dispatch(call, _cancelled):
            calls.append((call.name, call.arguments["enabled"]))
            return NativeToolResult(call, "ok", {"enabled": call.arguments["enabled"], "durable": True})

        with OrnithBackplane("http://127.0.0.1:18215", "ornith", transport=httpx.MockTransport(handler)) as model:
            for text in ("Let me hear your thoughts.", "Think out loud.", "Turn the thinking voice off."):
                events = list(NativeTurnRuntime(model).run_committed_turn(
                    [{"role": "user", "content": text}], tools=[SPEAK_THINKING_TOOL], dispatch=dispatch, speak=False,
                ))
                self.assertIn("progress voice", events[-1].text)
        self.assertEqual(calls, [("speak-thinking", True), ("speak-thinking", True), ("speak-thinking", False)])
