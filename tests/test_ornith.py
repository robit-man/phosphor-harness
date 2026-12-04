import base64
from io import BytesIO
import json
from threading import Event
import unittest
import wave

import httpx

try:
    from sophon_harness.ornith import AudioTurn, OrnithBackplane
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime
except ModuleNotFoundError as error:
    if error.name != "training_suite":
        raise
    OrnithBackplane = None


def completion(*, content=None, calls=None, finish="stop"):
    return httpx.Response(200, json={"choices": [{
        "finish_reason": finish,
        "message": {"role": "assistant", "content": content, "tool_calls": calls,
                    "reasoning_content": "Private reasoning"},
    }]})


@unittest.skipIf(OrnithBackplane is None, "requires the pinned Fine-Tuning Suite source")
class OrnithTests(unittest.TestCase):
    def test_transcript_is_reused_for_tool_reinjection_and_history(self):
        payloads = []
        responses = iter([
            completion(content="<speech_transcript>What time is it?</speech_transcript><audio_observation></audio_observation>"),
            completion(finish="tool_calls", calls=[{
                "id": "call_clock", "type": "function",
                "function": {"name": "get_current_time", "arguments": "{}"},
            }]),
            completion(content="It is noon."),
            completion(content="<speech_transcript>Repeat that time.</speech_transcript><audio_observation></audio_observation>"),
            completion(content="Noon."),
        ])

        def handler(request):
            payloads.append(json.loads(request.content))
            return next(responses)

        tools = [{"type": "function", "function": {
            "name": "get_current_time", "parameters": {"type": "object", "additionalProperties": False},
        }}]
        with OrnithBackplane("http://127.0.0.1:18215", "ornith", transport=httpx.MockTransport(handler)) as model:
            runtime = NativeTurnRuntime(model)
            user = {"role": "user", "content": ""}
            media = AudioTurn(b"\x01\x00" * 512)
            events = list(runtime.run_committed_turn(
                [user], media=media, tools=tools, speak=False,
                dispatch=lambda call, _: NativeToolResult(call, "ok", {"hour": 12}),
            ))
            self.assertEqual(events[-1].text, "It is noon.")
            self.assertEqual(media.pcm, b"")
            model.prior_audio = [(0, media)]
            events = list(runtime.run_committed_turn(
                [user, events[-1].as_message(), user], media=AudioTurn(b"\x02\x00" * 512), speak=False,
            ))
            self.assertEqual(events[-1].text, "Noon.")

        self.assertEqual(len(payloads), 5)
        audio = payloads[0]["messages"][1]["content"][0]
        with wave.open(BytesIO(base64.b64decode(audio["input_audio"]["data"]))) as recording:
            self.assertEqual((recording.getframerate(), recording.getsampwidth(), recording.getnframes()), (16000, 2, 512))
        self.assertEqual(payloads[2]["messages"][-1]["tool_call_id"], "call_clock")
        self.assertEqual(payloads[2]["messages"][-2]["tool_calls"][0]["function"]["arguments"], "{}")
        self.assertEqual(payloads[4]["messages"][0]["content"], "What time is it?")
        self.assertEqual(payloads[4]["messages"][-1]["content"], "Repeat that time.")
        self.assertNotIn("Private reasoning", json.dumps(payloads))

    def test_unintelligible_speech_cannot_dispatch(self):
        def handler(request):
            return completion(content="<speech_transcript></speech_transcript><audio_observation>Music</audio_observation>")

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            with self.assertRaisesRegex(ValueError, "no intelligible speech"):
                model.complete_turn([{"role": "user", "content": ""}], media=AudioTurn(b""),
                                    audio_index=0, max_new_tokens=64, cancelled=Event())

    def test_discovery_stays_available_and_duplicate_calls_finalize(self):
        payloads = []

        def tool_call(name, arguments, index):
            return completion(finish="tool_calls", calls=[{
                "id": f"call_{index}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }])

        responses = iter([
            completion(content="<speech_transcript>Search the documents.</speech_transcript><audio_observation></audio_observation>"),
            tool_call("tool_search", {"family": "documents"}, 1),
            tool_call("document_search", {"query": "calibration schedule"}, 2),
            tool_call("document_search", {"query": "calibration schedule"}, 3),
            completion(content="I found no matching documents."),
        ])

        def handler(request):
            payloads.append(json.loads(request.content))
            return next(responses)

        called = []

        def dispatch(call, _):
            called.append(call.name)
            data = {"matches": []}
            if call.name == "tool_search":
                data = {"allowlisted_only": True, "available_tools": ["document_search"]}
            return NativeToolResult(call, "ok", data)

        tools = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
                 for name in ("tool_search", "document_search")]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            events = list(NativeTurnRuntime(model).run_committed_turn(
                [{"role": "user", "content": ""}], media=AudioTurn(b"\x00\x00"),
                tools=tools, dispatch=dispatch, speak=False,
            ))
        self.assertEqual(events[-1].text, "I found no matching documents.")
        self.assertEqual(called, ["tool_search", "document_search"])
        self.assertNotIn("tools", payloads[-1])


if __name__ == "__main__":
    unittest.main()
