from contextlib import contextmanager
import json
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import httpx

from sophon_harness.speak_thinking import (
    LiveReasoningSpeech, ProgressChatStream, SPEAK_THINKING_TOOL, read_setting, write_setting,
)


class ThinkingVoiceTests(unittest.TestCase):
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
        stream = ProgressChatStream(lambda text, rate: values.append((text, rate)))
        with patch("sophon_harness.speak_thinking.time.monotonic", side_effect=[0.0, 0.1, 0.3, 0.45]):
            for tokens in range(1, 5):
                stream.feed({"timings": {"predicted_n": tokens}, "choices": [{"delta": {"reasoning_content": "private"}}]})
        stream.feed({"timings": {"predicted_n": 5}, "choices": [{"delta": {"content": "Public answer."},
                                                                  "finish_reason": "stop"}]})
        self.assertEqual([text for text, _ in values], ["private"] * 4)
        self.assertEqual([rate for _, rate in values[:3]], [None, None, None])
        self.assertAlmostEqual(values[-1][1], 3 / 0.45)
        stream.feed({"choices": [], "usage": {"prompt_tokens": 25, "completion_tokens": 5},
                     "timings": {"prompt_ms": 123.0}})
        response = stream.response()
        self.assertEqual(response["usage"]["completion_tokens"], 5)
        self.assertEqual(response["timings"]["prompt_ms"], 123.0)
        self.assertEqual(response["choices"][0]["message"]["content"], "Public answer.")
        self.assertNotIn("private", str(response))

    def test_stream_reassembles_native_tool_call_fragments(self):
        stream = ProgressChatStream(lambda *_: self.fail("a native tool event must never enter reasoning audio"))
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

    def test_live_reasoning_uses_talker_voice_and_cancels_the_session(self):
        received = Event()

        class Talker:
            voice = "cloned"

            def __init__(self):
                self.messages = []
                self.frames = Queue()

            @contextmanager
            def connect(self):
                yield self

            def send(self, data):
                event = json.loads(data)
                self.messages.append(event)
                if event["type"] == "start":
                    self.frames.put(json.dumps({"type": "voice.ready", "voice": "cloned", "language": "en"}))
                elif event["type"] == "text":
                    self.frames.put(b"\x00\x02" * 512)

            def recv(self, timeout):
                try:
                    frame = self.frames.get(timeout=timeout)
                except Empty as err:
                    received.set()
                    raise TimeoutError from err
                return frame

        talker = Talker()
        cancelled = Event()
        reasoning = LiveReasoningSpeech(talker, "en", cancelled)
        try:
            reasoning.feed("I should check the ", None)
            reasoning.feed("first result.", 18)
            reasoning.feed("<tool_call>", 18)
            reasoning.feed("Values inside the structured call.", 18)
            self.assertTrue(received.wait(timeout=2))
            self.assertEqual(reasoning.next_frame(), b"\x00\x02" * 512)
            self.assertTrue(reasoning.thread.is_alive())
        finally:
            cancelled.set()
            reasoning.thread.join(timeout=2)
        self.assertFalse(reasoning.thread.is_alive())
        self.assertEqual(talker.messages, [
            {"type": "start", "lang": "en", "voice": "cloned"},
            {"type": "text", "t": "I should check the first result."},
            {"type": "cancel"},
        ])

    def test_setting_dispatch_requires_a_call_from_the_model(self):
        try:
            from sophon_harness.ornith import OrnithBackplane
            from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime
        except ModuleNotFoundError as error:
            if error.name != "training_suite":
                raise
            self.skipTest("requires pinned Fine-Tuning Suite source")

        def completion(*, content=None, calls=None):
            return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls" if calls else "stop",
                "message": {"role": "assistant", "content": content, "tool_calls": calls}}]})

        responses = iter([
            completion(content="No setting changed."),
            completion(calls=[{"id": "generated-call", "type": "function",
                       "function": {"name": "speak-thinking", "arguments": '{"enabled":true}'}}]),
            completion(content="Spoken reasoning is on."),
        ])

        def handler(request):
            body = json.loads(request.content)
            self.assertEqual(body["tool_choice"], "auto")
            self.assertIn(SPEAK_THINKING_TOOL, body["tools"])
            return next(responses)

        calls = []

        def dispatch(call, _cancelled):
            calls.append((call.id, call.name, call.arguments["enabled"]))
            return NativeToolResult(call, "ok", {"enabled": call.arguments["enabled"], "durable": True})

        with OrnithBackplane("http://127.0.0.1:18215", "ornith", transport=httpx.MockTransport(handler)) as model:
            runtime = NativeTurnRuntime(model)
            for text, reply in (("Let me hear your thoughts.", "No setting changed."),
                                ("Read the reasoning aloud as it arrives.", "Spoken reasoning is on.")):
                events = list(runtime.run_committed_turn(
                    [{"role": "user", "content": text}], tools=[SPEAK_THINKING_TOOL], dispatch=dispatch, speak=False,
                ))
                self.assertEqual(events[-1].text, reply)
        self.assertEqual(calls, [("generated-call", "speak-thinking", True)])


def test_reasoning_playback_uses_normal_pitch_and_lower_gain(monkeypatch):
    from sophon_harness.speak_thinking import REASONING_GAIN_DB, REASONING_PITCH_SEMITONES, start_reasoning_player

    command = []
    monkeypatch.setattr("sophon_harness.speak_thinking.subprocess.Popen",
                        lambda arguments, **options: command.extend(arguments))
    start_reasoning_player("speaker")
    assert REASONING_PITCH_SEMITONES == 0
    assert REASONING_GAIN_DB == -12
    assert command[command.index("-ar") + 1] == "24000"
    assert command[command.index("-af") + 1] == "volume=-12dB"
