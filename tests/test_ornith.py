import base64
import asyncio
from io import BytesIO
import json
from threading import Event, Thread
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
    def test_live_opening_offers_compact_native_application_controls(self):
        from unittest.mock import PropertyMock, patch
        from sophon_harness.computer import COMPUTER_TOOL
        from sophon_harness.desktop_controls import DESKTOP_CONTROL_TOOL

        with OrnithBackplane("http://127.0.0.1", "ornith") as model, patch.object(
                OrnithBackplane, "live_delegation", new_callable=PropertyMock, return_value=True):
            menu = model._speculative_tools([DESKTOP_CONTROL_TOOL, COMPUTER_TOOL], [], 0)
        desktop = next(tool["function"] for tool in menu if tool["function"]["name"] == "desktop_controls")
        fields = desktop["parameters"]["properties"]
        self.assertEqual(set(fields), {"acknowledgment", "action", "application", "url", "window", "path", "mime_type"})
        self.assertEqual(set(fields["action"]["enum"]), {"application_status", "application_open", "window_status", "window_focus"})
        self.assertIn("acknowledgment", desktop["parameters"]["required"])
        computer = next(tool["function"] for tool in menu if tool["function"]["name"] == "computer")
        self.assertEqual(set(computer["parameters"]["properties"]["action"]["enum"]),
                         {"screenshot", "find_text", "open_file"})

    def test_live_audio_message_keeps_instructional_text_out_of_user_turn(self):
        from unittest.mock import PropertyMock, patch
        from sophon_harness.preferences import SPOKEN_REPLY_GUIDANCE

        with OrnithBackplane("http://127.0.0.1", "ornith") as model, patch.object(
                OrnithBackplane, "direct_acoustic_streaming", new_callable=PropertyMock, return_value=True):
            model.live_system_message = "You are Phosphor."
            prompt = model._speculative_prompt(
                [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": ""}],
                1, "native", bytes(1600),
            )
        self.assertIn(SPOKEN_REPLY_GUIDANCE, prompt[0]["content"])
        self.assertEqual([part["type"] for part in prompt[-1]["content"]], ["input_audio"])

    def test_live_desktop_continuation_observes_the_model_screenshot(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from PIL import Image
        from sophon_harness.computer import COMPUTER_TOOL
        from sophon_harness.desktop_controls import DESKTOP_CONTROL_TOOL
        from sophon_harness.ornith import _SCREEN_OBSERVATION

        with TemporaryDirectory() as directory, patch.dict("os.environ", {"PHOSPHOR_SCREENSHOT_DIR": directory}):
            shot = Path(directory) / "fixture.png"
            Image.new("RGB", (16, 16), "white").save(shot)
            history = [
                {"role": "system", "content": "Use tools for observed effects."},
                {"role": "user", "content": "Read the open application."},
                {"role": "tool", "name": "computer", "tool_call_id": "screen", "content": json.dumps({
                    "status": "ok", "data": {"screenshot": {"path": str(shot)}},
                })},
            ]
            media = AudioTurn(b"")
            media.user_text = "Read the open application."
            with OrnithBackplane("http://127.0.0.1", "ornith") as model, patch.object(
                    model, "_chat", return_value={"content": "I checked the window."}) as chat:
                model._continue_live_task(history, media, [DESKTOP_CONTROL_TOOL, COMPUTER_TOOL], 1, 128, Event())
            prompt = chat.call_args.args[0]
            self.assertIn("Read the open application.", [row.get("content") for row in prompt if row["role"] == "user"])
            screen = next(row for row in prompt if row.get(_SCREEN_OBSERVATION))
            self.assertEqual(screen["content"][1]["type"], "image_url")
            self.assertEqual({tool["function"]["name"] for tool in chat.call_args.kwargs["tools"]},
                             {"desktop_controls", "computer"})

    def test_reference_recognition_runs_during_native_acoustic_inference(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        started = Event()
        pcm = bytes(3200)

        def recognize(audio, cancelled):
            assert audio == pcm and not cancelled.is_set()
            started.set()
            return "The second room."

        def perceive(media):
            assert started.wait(2)
            media.user_text = "The second route."
            media.pcm = b""

        reference = SimpleNamespace(recognize=recognize, close=lambda: None)
        media = AudioTurn(pcm)
        with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference) as model:
            with patch.object(model, "_perceive", side_effect=perceive):
                model.prepare_conversation_media(media)
        self.assertEqual(media.admission_pcm, pcm)
        self.assertEqual(media.reference_transcript, "The second room.")
        self.assertEqual(media.recognition_review["interpretation"], "recognizers_disagree")

    def test_native_tool_budget_counts_acoustic_positions_not_transport_bytes(self):
        from sophon_harness.context_compaction import estimated_prompt_tokens, fit_tool_menu

        audio = BytesIO()
        with wave.open(audio, "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(bytes(16_000 * 2 * 12))
        messages = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {
            "data": base64.b64encode(audio.getvalue()).decode("ascii")}}]}]
        tools = [{"type": "function", "function": {"name": name, "description": "Available native function",
                  "parameters": {"type": "object", "properties": {}}}} for name in ("shell", "tool_search", "inspect")]
        self.assertLess(estimated_prompt_tokens(messages, tools), 1024)
        self.assertEqual(fit_tool_menu(messages, tools, 1024), tools)

    def test_speculative_acoustic_response_requires_independent_native_review(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from sophon_harness.conversation_recovery import intent_messages

        requests = []
        outputs = iter([{"decision": "reply", "speech": "Good evening to you.", "heard": "Good evening."},
                        {"decision": "accept_reply", "speech": ""}])

        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content=json.dumps(next(outputs)))

        reference = SimpleNamespace(recognize=lambda pcm, cancelled: "Good evening.", close=lambda: None)
        history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": ""}]
        media = AudioTurn(bytes(3200))
        cancelled = Event()
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "1"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler), reference=reference) as model:
                model.prepare_speculative_conversation_media(history, 1, media, cancelled)
                self.assertIsNone(media.admitted_public_reply)
                prompt, choices = intent_messages(history, 1, media.user_text, structured=True, task_speech=True)
                self.assertEqual(model.classify_conversation_audio(prompt, choices, media=media, cancelled=cancelled), "respond")
        self.assertEqual(len(requests), 2)
        self.assertTrue(media.speculative_reply_verified)
        self.assertEqual(media.admitted_public_reply, "Good evening to you.")
        self.assertEqual(requests[0]["response_format"]["json_schema"]["name"], "speculative_acoustic_response")
        self.assertEqual(requests[1]["response_format"]["json_schema"]["name"], "speculative_response_review")

    def test_compact_acoustic_admission_uses_actual_recognition_and_bounded_decision(self):
        from unittest.mock import patch
        from sophon_harness.conversation_recovery import intent_messages

        requests = []
        drafts = iter([{"decision": "addressed"}, {"decision": "respond"}, {"reply": "Good morning to you."}])
        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content=json.dumps(next(drafts)))

        history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": ""}]
        prompt, choices = intent_messages(history, 1, "Good morning.", structured=True, task_speech=True)
        pcm = bytes(3200)
        with patch.dict("os.environ", {"PHOSPHOR_FAST_ACOUSTIC_ADMISSION": "1"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
                result = model.classify_conversation_audio(prompt, choices, media=AudioTurn(pcm, user_text="Good morning.", admission_pcm=pcm, reference_transcript="Good morning."),
                                                           cancelled=Event())
        self.assertEqual(result, "respond")
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[0]["max_tokens"], 24)
        self.assertEqual(requests[2]["max_tokens"], 192)
        self.assertFalse(requests[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(json.loads(requests[0]["messages"][-1]["content"])["heard_words"], "Good morning.")

    def test_speculative_prefix_echo_requires_model_repair(self):
        from unittest.mock import patch
        from sophon_harness.conversation_recovery import intent_messages

        requests = []
        caller = "Where do the migrating birds go?"
        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content=json.dumps({"decision": "repair_reply", "speech": "They travel to warmer regions."}))

        pcm = bytes(3200)
        media = AudioTurn(pcm, user_text=caller, reference_transcript=caller, admission_pcm=pcm)
        media.speculative_response = {"decision": "reply", "speech": caller + " They travel to warmer regions."}
        history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": ""}]
        prompt, choices = intent_messages(history, 1, caller, structured=True, task_speech=True)
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": "direct"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
                self.assertEqual(model.classify_conversation_audio(prompt, choices, media=media, cancelled=Event()), "respond")
        verdicts = requests[0]["response_format"]["json_schema"]["schema"]["properties"]["decision"]["enum"]
        self.assertNotIn("accept_reply", verdicts)
        self.assertEqual(media.admitted_public_reply, "They travel to warmer regions.")

    def test_completed_task_review_retries_truncated_output_with_same_evidence(self):
        from unittest.mock import patch

        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return completion(content='{"decision":', finish="length")
            return completion(content=json.dumps({"decision": "repair", "speech": "The field reads north.", "reason": ""}))

        evidence = {"latest_room_speech": "Read the field", "current_task_receipts": [{"result": {"field": "north"}}],
                    "proposed_response": "The field reads south."}
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
                self.assertEqual(model.review_completed_task([{"role": "user", "content": json.dumps(evidence)}],
                                                            cancelled=Event()), ("repair", "The field reads north."))
        self.assertEqual([request["max_tokens"] for request in requests], [256, 512])
        self.assertEqual(requests[0]["messages"], requests[1]["messages"])

    def test_completed_task_feedback_reaches_the_next_live_tool_round_once(self):
        from unittest.mock import PropertyMock, patch
        from sophon_harness.desktop_controls import DESKTOP_CONTROL_TOOL

        request = "Show me the active window."
        reason = "The successful application lookup did not establish which window is active."
        receipt = {"status": "ok", "data": {"count": 1}}
        history = [
            {"role": "system", "content": "Use observed desktop state."},
            {"role": "user", "content": request},
            {"role": "tool", "name": "desktop_controls", "tool_call_id": "lookup",
             "content": json.dumps(receipt)},
        ]
        media = AudioTurn(b"", user_text=request)
        review = [{"role": "user", "content": json.dumps({
            "latest_room_speech": request, "current_task_receipts": [receipt],
            "proposed_response": "The application is active.",
        })}]
        replies = [
            {"content": json.dumps({"decision": "retry", "speech": "", "reason": reason})},
            {"content": "I'll check the window."},
            {"content": "I have the application lookup result."},
        ]
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native"}), patch.object(
                OrnithBackplane, "live_delegation", new_callable=PropertyMock, return_value=True):
            with OrnithBackplane("http://127.0.0.1", "ornith") as model, patch.object(
                    model, "_chat", side_effect=replies) as chat:
                self.assertEqual(model.review_completed_task(review, cancelled=Event()), "retry")
                for _ in range(2):
                    model.complete_turn(history, media=media, tools=[DESKTOP_CONTROL_TOOL], audio_index=1,
                                        max_new_tokens=128, cancelled=Event())

        first = chat.call_args_list[1].args[0]
        second = chat.call_args_list[2].args[0]
        self.assertIn(reason, first[0]["content"])
        self.assertNotIn(reason, second[0]["content"])
        self.assertIn({"role": "user", "content": request}, first)
        self.assertEqual(first[-1], history[-1])

    def test_parallel_native_admission_retains_disagreeing_draft_for_recovery(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        caller = "Check the currently available workspace."
        reference = SimpleNamespace(recognize=lambda pcm, cancelled: caller, close=lambda: None)
        requests = []

        def handler(request):
            payload = json.loads(request.content)
            requests.append(payload)
            if payload.get("response_format", {}).get("json_schema", {}).get("name") == "native_acoustic_admission":
                return completion(content=json.dumps({"decision": "task"}))
            return completion(content="Would you like me to check that?")

        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        tool = {"type": "function", "function": {"name": "shell", "description": "Run a command",
                "parameters": {"type": "object", "properties": {}}}}
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native",
                                      "PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": "stream-admission"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler), reference=reference) as model:
                media = AudioTurn(bytes(3200))
                self.assertIsNone(model.complete_direct_acoustic_turn(history, media, [tool], 1, 256, Event()))
        self.assertEqual(media.speculative_admission, "task")
        self.assertEqual(media.speculative_response["decision"], "reply")
        self.assertGreaterEqual(len(requests), 2)

    def test_parallel_admission_only_speaks_a_model_preface_with_a_valid_native_call(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        reference = SimpleNamespace(recognize=lambda *_: "Read the sensor.", close=lambda: None)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        tool = {"type": "function", "function": {"name": "shell", "description": "Read a sensor",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                               "required": ["command"], "additionalProperties": False}}}
        for arguments, expected in [({"command": "read_sensor"}, "I'll check the sensor."), ({}, "")]:
            with self.subTest(arguments=arguments):
                def generate(_prompt, **options):
                    if options.get("timing_stage") == "parallel_native_admission":
                        return {"content": json.dumps({"decision": "task", "preface": "I'll check the sensor."})}
                    return {"content": "", "tool_calls": [{"id": "one", "type": "function",
                              "function": {"name": "shell", "arguments": json.dumps(arguments)}}]}

                with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native",
                                              "PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": "stream-private"}):
                    with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference) as model:
                        with patch.object(model, "_chat", side_effect=generate):
                            turn = model.complete_direct_acoustic_turn(history, AudioTurn(bytes(3200)), [tool],
                                                                       1, 256, Event())
                assert turn.text == expected
                assert turn.calls[0].arguments == arguments

    def test_reference_recognition_runs_during_native_acoustic_inference(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        started = Event()
        pcm = bytes(3200)

        def recognize(audio, cancelled):
            assert audio == pcm and not cancelled.is_set()
            started.set()
            return "The second room."

        def perceive(media):
            assert started.wait(2)
            media.user_text = "The second route."
            media.pcm = b""

        reference = SimpleNamespace(recognize=recognize, close=lambda: None)
        media = AudioTurn(pcm)
        with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference) as model:
            with patch.object(model, "_perceive", side_effect=perceive):
                model.prepare_conversation_media(media)
        self.assertEqual(media.admission_pcm, pcm)
        self.assertEqual(media.reference_transcript, "The second room.")
        self.assertEqual(media.recognition_review["interpretation"], "recognizers_disagree")

    def test_native_private_prefix_prepares_before_independent_words(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        ready = Event()
        published, approvals = [], []

        def recognize(_pcm, _cancelled):
            assert ready.wait(2)
            return "What happens to leaves in autumn?"

        reference = SimpleNamespace(recognize=recognize, close=lambda: None)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        answer = "Leaves change color in the autumn."

        def prefix(text):
            published.append(text)
            assert not approvals
            ready.set()

        def generate(_prompt, *, content_callback, **_options):
            content_callback("Leaves change ")
            assert published == ["Leaves change"]
            # The final native reply and completed recognition can authorize
            # the existing private stream even if decoding finished first.
            return {"content": answer, "tool_calls": []}

        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native",
                                      "PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": "stream-private-direct"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference) as model:
                with patch.object(model, "_chat", side_effect=generate):
                    turn = model.complete_direct_acoustic_turn(history, AudioTurn(bytes(3200)), [], 1, 256, Event(),
                                                              on_speech_prefix=prefix,
                                                              on_speech_approved=lambda: approvals.append(True))
        self.assertEqual(turn.text, answer)
        self.assertEqual(approvals, [True])

    def test_native_speculation_preserves_invalid_action_for_committed_schema_recovery(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        reference = SimpleNamespace(recognize=lambda *_: "Inspect the available workspace.", close=lambda: None)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        tool = {"type": "function", "function": {"name": "shell", "description": "Run a command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                               "required": ["command"], "additionalProperties": False}}}
        invalid_call = {"id": "native-call", "type": "function", "function": {"name": "shell", "arguments": "{}"}}
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native",
                                      "PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": "stream-private-direct"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference) as model:
                with patch.object(model, "_chat", return_value={"content": "", "tool_calls": [invalid_call]}) as chat:
                    media = AudioTurn(bytes(3200))
                    turn = model.complete_direct_acoustic_turn(history, media, [tool], 1, 256, Event())
                    model.prepare_speculative_conversation_media(history, 1, media, Event(), tools=[tool])
        self.assertEqual(len(turn.calls), 1)
        self.assertEqual(turn.calls[0].arguments, {})
        self.assertEqual(chat.call_count, 1)

    def test_native_stream_with_independent_evidence_retains_audio_and_native_tools(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        requests = []
        caller = "Explain the color of the water."

        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content="Water absorbs some wavelengths more than others.")

        reference = SimpleNamespace(recognize=lambda pcm, cancelled: caller, close=lambda: None)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        tool = {"type": "function", "function": {"name": "shell", "description": "Run a command",
                "parameters": {"type": "object", "properties": {}}}}
        for mode in ("stream-evidence", "stream-private-evidence"):
            with self.subTest(mode=mode), patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native",
                                                                      "PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": mode}):
                with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler), reference=reference) as model:
                    self.assertTrue(model.direct_acoustic_streaming)
                    self.assertEqual(model.private_acoustic_prefix_approval, mode == "stream-private-evidence")
                    self.assertEqual(model.incremental_acoustic_speech, mode == "stream-private-evidence")
                    media = AudioTurn(bytes(3200))
                    model.prepare_speculative_conversation_media(history, 1, media, Event(), tools=[tool])
                content = requests[-1]["messages"][-1]["content"]
                self.assertEqual(content[0]["type"], "input_audio")
                self.assertIn(caller, content[-1]["text"])
                self.assertIn("shell", [item["function"]["name"] for item in requests[-1]["tools"]])
                self.assertEqual(media.speculative_response["decision"], "reply")

    def test_live_native_turn_checks_empty_evidence_on_desktop_audio(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from sophon_harness.ornith import NoIntelligibleSpeech

        reference = SimpleNamespace(recognize=lambda *_: None, close=lambda: None)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        pcm = bytes(3200)
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native",
                                      "PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": "stream-private-evidence"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference) as model:
                model.live_system_message = "Speak directly."
                with patch.object(model, "_recognize", side_effect=NoIntelligibleSpeech) as recognize:
                    with patch.object(model, "_chat") as chat:
                        turn = model.complete_direct_acoustic_turn(history, AudioTurn(pcm), [], 1, 256, Event())
                recognize.assert_called_once_with(pcm, retry_empty=True)
                self.assertEqual(chat.call_count, 1)
                self.assertEqual([part["type"] for part in chat.call_args.args[0][-1]["content"]], ["input_audio"])
        self.assertEqual(turn.disposition, "ignored")

    def test_unconfirmed_repeat_goes_to_conversation_review(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        spoken = "How are you holding up this morning?"
        reference = SimpleNamespace(recognize=lambda *_: spoken, close=lambda: None)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native",
                                      "PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": "stream-private-evidence"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference) as model:
                model.live_system_message = "Speak directly."
                media = AudioTurn(bytes(3200))
                call = {"id": "r", "type": "function", "function": {"name": "conversation_disposition",
                        "arguments": json.dumps({"action": "repeat", "text": spoken})}}
                with patch.object(model, "_chat", return_value={"content": "", "tool_calls": [call]}) as chat:
                    self.assertIsNone(model.complete_direct_acoustic_turn(history, media, [], 1, 256, Event()))
                self.assertEqual(chat.call_count, 2)
                prompt = chat.call_args_list[0].args[0]
                self.assertIn("In your reply, speak for yourself", prompt[0]["content"])
                self.assertEqual([part["type"] for part in prompt[-1]["content"]], ["input_audio"])
                self.assertEqual(chat.call_args_list[1].args[0][-1]["content"], spoken)
        self.assertEqual(media.reference_transcript, spoken)
        self.assertIsNone(media.speculative_response)

    def test_native_floor_cold_start_has_its_own_deadline_and_live_timeout_is_recoverable(self):
        from unittest.mock import patch
        from sophon_harness.learned_duplex import load_turn_policy

        deadlines = []

        def handler(request):
            deadlines.append(request.extensions["timeout"]["read"])
            if len(deadlines) == 4:
                raise httpx.ReadTimeout("slow projection", request=request)
            logits = [{"token": "A", "logprob": -0.1}]
            return httpx.Response(200, json={"choices": [
                {"logprobs": {"content": [{"top_logprobs": logits}]}}
            ]})

        settings = {"PHOSPHOR_TEST_MODEL_FLOOR": "phosphor", "PHOSPHOR_NATIVE_DUPLEX_TIMING": "1"}
        with patch.dict("os.environ", settings):
            with OrnithBackplane("http://127.0.0.1", "phosphor", transport=httpx.MockTransport(handler)) as model:
                policy = load_turn_policy(lambda **event: None, backplane=model)
                with self.assertRaisesRegex(RuntimeError, "ReadTimeout"):
                    policy(bytes(32000))
                self.assertAlmostEqual(sum(policy(bytes(32000)).values()), 1.0)

        self.assertEqual(deadlines, [90, 90, 90, 8, 8])

    def test_native_warmup_uses_same_system_and_tools_as_acoustic_turn(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content="A short reply.", finish="length" if len(requests) == 1 else "stop")

        reference = SimpleNamespace(recognize=lambda pcm, cancelled: "Say a short reply.", close=lambda: None)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        tool = {"type": "function", "function": {"name": "shell", "description": "Run a command",
                "parameters": {"type": "object", "properties": {}}}}
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler), reference=reference) as model:
                model.warm_speculative_prefix(history, [tool])
                model.prepare_speculative_conversation_media(history, 1, AudioTurn(bytes(3200)), Event(), tools=[tool])
        self.assertEqual(requests[0]["max_tokens"], 1)
        self.assertEqual(requests[0]["messages"][0], requests[1]["messages"][0])
        self.assertEqual(requests[0]["tools"], requests[1]["tools"])
        self.assertEqual(requests[0]["messages"][-1]["content"][0]["type"], "text")
        self.assertEqual(requests[1]["messages"][-1]["content"][0]["type"], "input_audio")

    def test_parallel_admission_reuses_static_prefix_and_waits_for_previous_recognition(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        previous, release = Event(), Event()
        cancelled = Event()
        requests = []

        def recognize(pcm, stop):
            if stop is cancelled:
                previous.set()
                self.assertTrue(release.wait(2))
                return None
            return "What is a glacier?"

        def handler(request):
            payload = json.loads(request.content)
            requests.append(payload)
            if payload["max_tokens"] == 1:
                return completion(content="A", finish="length")
            if "response_format" in payload:
                return completion(content='{"decision":"reply","preface":""}')
            release.set()
            return completion(content="A glacier is a moving mass of ice.")

        reference = SimpleNamespace(recognize=recognize, close=lambda: None)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        tool = {"type": "function", "function": {"name": "shell", "description": "Run a command",
                "parameters": {"type": "object", "properties": {}}}}
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native",
                                      "PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": "stream-private"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference,
                                 transport=httpx.MockTransport(handler)) as model:
                model.warm_speculative_prefix(history, [tool])
                model.recognition_worker.submit(recognize, bytes(3200), cancelled)
                self.assertTrue(previous.wait(2))
                cancelled.set()
                history.insert(1, {"role": "assistant", "content": "We were discussing ice."})
                turn = model.complete_direct_acoustic_turn(history, AudioTurn(bytes(3200)), [tool], 2, 256, Event())
        self.assertEqual(turn.text, "A glacier is a moving mass of ice.")
        warm, live = [r for r in requests if "response_format" in r]
        self.assertEqual(warm["response_format"], live["response_format"])
        self.assertEqual(warm["messages"][0], live["messages"][0])
        prefix = warm["messages"][1]["content"].split('"recent_dialogue"')[0]
        self.assertIn("shell", prefix)
        self.assertTrue(live["messages"][1]["content"].startswith(prefix))
        self.assertEqual(json.loads(live["messages"][1]["content"])["latest_speech"], "What is a glacier?")
        acoustic = next(r for r in requests if r["max_tokens"] > 1 and "tools" in r)
        content = acoustic["messages"][-1]["content"]
        self.assertEqual(content[0]["type"], "input_audio")
        self.assertIn("What is a glacier?", content[-1]["text"])

    def test_parallel_admission_with_inconsistent_speech_defers_to_review(self):
        from unittest.mock import patch

        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        with patch.dict("os.environ", {"PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE": "native",
                                      "PHOSPHOR_SPECULATIVE_REPLY_ADMISSION": "stream-private"}):
            with OrnithBackplane("http://127.0.0.1", "ornith") as model:
                with patch.object(model, "_chat", return_value={"content": '{"decision":"reply","preface":"I will check."}'}):
                    decision = model.classify_native_acoustic_admission(
                        "Look up the current status.", history, [], Event(), media=AudioTurn(bytes(3200)))
        self.assertIsNone(decision)

    def test_continuation_uses_independent_pending_words_before_decode_finishes(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        requests = []
        pending = Future()
        pending.set_result("How many pages are in")
        previous = AudioTurn(bytes(3200), reference_recognition=pending)
        reference = SimpleNamespace(recognize=lambda pcm, cancelled: "the blue notebook?", close=lambda: None)

        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content=json.dumps({"decision": "continue"}))

        with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference,
                             transport=httpx.MockTransport(handler)) as model:
            decision = model.classify_interruption_audio(bytes(3200), previous_request="", task_active=False,
                                                         cancelled=Event(), pending_media=previous)
        self.assertEqual(decision, ("continue", "the blue notebook?"))
        self.assertEqual(json.loads(requests[0]["messages"][-1]["content"])["pending_request"], "How many pages are in")
        self.assertIn("continue", requests[0]["response_format"]["json_schema"]["schema"]["properties"]["decision"]["enum"])

    def test_interruption_uses_independent_recognition_and_native_semantic_decision(self):
        from types import SimpleNamespace

        requests = []
        pcm = bytes(3200)
        reference = SimpleNamespace(recognize=lambda audio, cancelled: "Could you check the other item instead?",
                                    close=lambda: None)
        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content=json.dumps({"decision": "interrupt"}))

        with OrnithBackplane("http://127.0.0.1", "ornith", reference=reference,
                             transport=httpx.MockTransport(handler)) as model:
            decision, heard = model.classify_interruption_audio(pcm, previous_request="Check the first item.",
                                                                  task_active=True, cancelled=Event())
        self.assertEqual((decision, heard), ("interrupt", "Could you check the other item instead?"))
        self.assertEqual(len(requests), 1)
        evidence = json.loads(requests[0]["messages"][-1]["content"])
        self.assertEqual(evidence["new_utterance"], heard)
        self.assertEqual(evidence["pending_request"], "Check the first item.")

    def test_shell_result_leads_with_actual_error_and_keeps_full_output_reference(self):
        from sophon_harness.ornith import _shell_context

        receipt = {"status": "error", "data": {"command": "long command", "stdout": "A" * 1_500,
                    "cwd": "/tmp", "exit_code": 2, "stderr": "unknown option", "output_artifacts": {"stdout": "file"}}}
        data = json.loads(_shell_context(json.dumps(receipt)))["data"]
        self.assertEqual(list(data)[:4], ["cwd", "exit_code", "stderr", "stdout"])
        self.assertNotIn("command", data)
        self.assertEqual(data["stderr"], "unknown option")
        self.assertEqual(data["output_artifacts"], {"stdout": "file"})
        self.assertLess(len(data["stdout"]), 1_500)

    def test_inline_formatting_keeps_the_model_reported_path(self):
        from sophon_harness.ornith import _spoken_turn
        from training_suite.models.native_turn import NativeAssistantTurn

        turn = _spoken_turn(NativeAssistantTurn("Saved it at `/tmp/draft.txt`.", ()))
        self.assertEqual(turn.text, "Saved it at /tmp/draft.txt.")
        with self.assertRaises(ValueError):
            _spoken_turn(NativeAssistantTurn("```sh\nprintf draft\n```", ()))

    def test_initial_live_reply_uses_a_speech_budget_without_enabling_reasoning_audio(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content="The sunset was beautiful.")

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model._structured_generation([{"role": "user", "content": "Tell me a little story."}],
                                                [{"type": "function", "function": {
                                                    "name": "get_current_time", "parameters": {"type": "object"}
                                                }}], 160, Event(), live_voice=True)
        self.assertEqual(turn.text, "The sunset was beautiful.")
        self.assertFalse(requests[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(requests[0]["max_tokens"], 384)
        self.assertTrue(requests[0]["cache_prompt"])

    def test_invalid_spoken_draft_retries_with_the_native_tool_menu(self):
        requests = []
        responses = iter([
            completion(content="<unsupported>"),
            completion(finish="tool_calls", calls=[{"id": "read", "type": "function", "function": {
                "name": "shell", "arguments": '{"command":"uname -m"}',
            }}]),
        ])

        def handler(request):
            requests.append(json.loads(request.content))
            return next(responses)

        tools = [{"type": "function", "function": {"name": "shell", "parameters": {
            "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"],
        }}}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model._structured_generation([{"role": "user", "content": "What architecture is this machine?"}],
                                                tools, 160, Event(), live_voice=True)
        self.assertEqual(turn.calls[0].name, "shell")
        self.assertEqual([payload["tools"] for payload in requests], [tools, tools])
        self.assertEqual([payload["tool_choice"] for payload in requests], ["auto", "auto"])

    def test_malformed_public_affect_recovers_with_separate_typed_delivery(self):
        import os
        from unittest.mock import patch

        requests = []
        drafts = iter([completion(content="[affect=STYLE:GRADE]Hello."),
                       completion(content="[breath] [affect=unknown:strong]Hello."),
                       completion(content=json.dumps({"decision": "speak", "reply": "Good to see you.", "delivery": "joy:light"}))])
        def handler(request):
            requests.append(json.loads(request.content))
            return next(drafts)
        tools = [{"type": "function", "function": {"name": "shell", "parameters": {"type": "object"}}}]
        with patch.dict(os.environ, {"PHOSPHOR_AFFECT_AVAILABLE": "1"}):
            with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
                turn = model._structured_generation([{"role": "user", "content": "Hello there."}], tools,
                                                    160, Event(), live_voice=True)
        self.assertEqual(turn.text, "[affect=joy:light] Good to see you.")
        self.assertEqual(turn.calls, ())
        self.assertTrue(all(requests[i]["tools"] == tools for i in (0, 1)))
        self.assertEqual(requests[2]["response_format"]["json_schema"]["name"], "public_speech_repair")
        self.assertNotIn("tools", requests[2])

    def test_speech_format_recovery_can_request_the_native_tool_menu(self):
        requests = []
        drafts = iter([completion(content="[invented]Look."), completion(content="[other]Look."),
                       completion(content=json.dumps({"decision": "tools", "reply": "", "delivery": "none"})),
                       completion(finish="tool_calls", calls=[{"id": "read", "type": "function", "function": {
                           "name": "shell", "arguments": '{"command":"uname -m"}'}}])])
        def handler(request):
            requests.append(json.loads(request.content))
            return next(drafts)
        tools = [{"type": "function", "function": {"name": "shell", "parameters": {"type": "object",
                  "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model._structured_generation([{"role": "user", "content": "Check this machine architecture."}], tools,
                                                160, Event(), live_voice=True)
        self.assertEqual(turn.calls[0].arguments, {"command": "uname -m"})
        self.assertEqual(requests[3]["tools"], tools)

    def test_admitted_conversation_has_typed_speech_or_model_selected_native_tools(self):
        from sophon_harness.conversation_recovery import intent_messages

        tools = [{"type": "function", "function": {"name": "shell", "parameters": {"type": "object",
                  "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
        disposition = {"addressee_evidence": "", "addressee": "phosphor", "invitation": "invited",
                       "evidence_kind": "engaged", "intent": "conversation", "acknowledgment": ""}
        for decision in ("speak", "tools"):
            with self.subTest(decision=decision):
                requests = []
                drafts = iter([completion(content=json.dumps(disposition)),
                               completion(content=json.dumps({"decision": decision,
                                                             "reply": "Good to see you." if decision == "speak" else "",
                                                             "delivery": "none"})),
                               completion(finish="tool_calls", calls=[{"id": "read", "type": "function", "function": {
                                   "name": "shell", "arguments": '{"command":"uname -m"}'}}])])
                def handler(request):
                    requests.append(json.loads(request.content))
                    return next(drafts)
                history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": ""}]
                caller = "Good morning."
                prompt, choices = intent_messages(history, 1, caller, structured=True, task_speech=True)
                with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
                    assert model.classify_conversation(prompt, choices, cancelled=Event()) == "respond"
                    turn = model.complete_turn(history, media=AudioTurn(b"", user_text=caller), tools=tools,
                                               audio_index=1, max_new_tokens=160, cancelled=Event())
                assert requests[1]["response_format"]["json_schema"]["name"] == "public_speech"
                assert "tools" not in requests[1]
                if decision == "speak":
                    assert turn.text == "Good to see you." and not turn.calls
                    assert len(requests) == 2
                else:
                    assert turn.calls[0].name == "shell"
                    assert requests[2]["tools"] == tools

    def test_uncertain_room_addressee_retains_model_owned_silence_and_speech(self):
        from sophon_harness.conversation_recovery import CONTROL_TOOL, resolve_disposition, intent_messages
        disposition = {"addressee_evidence": "", "addressee": "uncertain", "invitation": "uncertain",
                       "evidence_kind": "uncertain", "intent": "conversation", "acknowledgment": ""}
        for decision in ("speak", "ignore"):
            with self.subTest(decision=decision):
                requests = []
                drafts = iter([completion(content=json.dumps(disposition)),
                               completion(content=json.dumps({"decision": decision,
                                                             "reply": "Good morning." if decision == "speak" else "",
                                                             "delivery": "none"}))])
                def handler(request):
                    requests.append(json.loads(request.content))
                    return next(drafts)
                history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": ""}]
                caller = "Hello there, how are you?"
                messages, choices = intent_messages(history, 1, caller, structured=True, task_speech=True)
                with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
                    assert model.classify_conversation(messages, choices, cancelled=Event()) == "uncertain"
                    turn = model.complete_turn(history, media=AudioTurn(b"", user_text=caller), tools=[CONTROL_TOOL],
                                               audio_index=1, max_new_tokens=160, cancelled=Event())
                assert requests[1]["response_format"]["json_schema"]["name"] == "public_speech"
                if decision == "ignore":
                    assert resolve_disposition(turn).disposition == "ignored"
                else:
                    assert turn.text == "Good morning."

    def test_recognition_whitespace_is_normalized_without_changing_verbatim_requests(self):
        from sophon_harness.ornith import _spoken_extensions
        assert _spoken_extensions("Good morning.&nbsp;") == "Good morning."
        assert _spoken_extensions("Write &nbsp; verbatim") == "Write &nbsp; verbatim"

    def test_recognition_conditioning_preserves_healthy_pcm_and_improves_quiet_input(self):
        import numpy as np
        from sophon_harness.ornith import _condition_recognition_pcm

        time = np.arange(16000) / 16000
        healthy = (8000 * np.sin(2 * np.pi * 230 * time)).astype("<i2").tobytes()
        quiet = (250 * np.sin(2 * np.pi * 230 * time) + 80).astype("<i2").tobytes()
        silent = bytes(len(quiet))
        assert _condition_recognition_pcm(healthy) == healthy
        assert _condition_recognition_pcm(silent) == silent
        conditioned = _condition_recognition_pcm(quiet)
        samples = np.frombuffer(conditioned, dtype="<i2")
        assert len(conditioned) == len(quiet)
        assert abs(samples.mean()) < 2
        assert 900 < np.max(np.abs(samples)) < 1200

    def test_acoustic_interpretation_keeps_original_and_explains_uncertainty(self):
        from sophon_harness.conversation_recovery import intent_messages

        media = AudioTurn(b"", user_text="Check the blorn status.", admission_pcm=bytes(640))
        decision = {"addressee_evidence": "", "addressee": "phosphor", "invitation": "invited",
                    "evidence_kind": "engaged", "intent": "conversation", "acknowledgment": "",
                    "original_phrase": "blorn", "likely_phrase": "", "interpretation": "uncertain"}
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content=json.dumps(decision))
        history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": media.user_text}]
        prompt, choices = intent_messages(history, 1, media.user_text, structured=True, task_speech=True)
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            assert model.classify_conversation_audio(prompt, choices, media=media, cancelled=Event()) == "respond"
        assert media.user_text == "Check the blorn status."
        assert media.recognition_review == {"original_phrase": "blorn", "likely_phrase": "", "interpretation": "uncertain", "interpreted_request": ""}
        assert any(part["type"] == "input_audio" for part in requests[0]["messages"][-1]["content"])
        review, _ = intent_messages(history, 1, media.user_text, draft="Which status did you mean?",
                                    structured=True, recognition_review=media.recognition_review)
        assert json.loads(review[-1]["content"])["acoustic_interpretation"] == media.recognition_review

    def test_model_selected_recognition_clarification_precedes_device_action(self):
        from sophon_harness.conversation_recovery import intent_messages

        text = "Check the glen connection."
        media = AudioTurn(b"", user_text=text, admission_pcm=bytes(640),
                          recognition_review={"independent_transcript": "Check the Glenn connection."})
        decisions = iter([
            {"addressee_evidence": "", "addressee": "phosphor", "invitation": "invited", "evidence_kind": "engaged",
             "intent": "task", "acknowledgment": "", "original_phrase": "glen", "likely_phrase": "Glenn",
             "interpretation": "uncertain", "interpreted_request": "Check a connection with an unclear name."},
            {"resolution": "clarify", "interpreted_request": "The connection name is unclear.",
             "clarifying_question": "Which connection do you mean by Glen?"},
        ])
        def handler(request):
            return completion(content=json.dumps(next(decisions)))
        history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": text}]
        prompt, choices = intent_messages(history, 1, text, structured=True, task_speech=True,
                                          recognition_review=media.recognition_review)
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            assert model.classify_conversation_audio(prompt, choices, media=media, cancelled=Event()) == "respond"
            turn = model.complete_turn(history, media=media, tools=[], audio_index=1,
                                       max_new_tokens=128, cancelled=Event())
        assert turn.text == "Which connection do you mean by Glen?"
        assert not turn.calls

    def test_typed_conversation_survives_draft_review_retry(self):
        text = "How are you today?"
        media = AudioTurn(b"", user_text=text)
        history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": text}]
        requests = []
        drafts = iter(["Feeling relaxed today.", "I'm enjoying a quiet moment."])
        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content=json.dumps({"decision": "speak", "reply": next(drafts), "delivery": "none"}))
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            model._admitted_conversation.set(text)
            first = model.complete_turn(history, media=media, tools=[], audio_index=1,
                                        max_new_tokens=128, cancelled=Event())
            second = model.complete_turn(history, media=media, tools=[], audio_index=1,
                                         max_new_tokens=128, cancelled=Event())
        assert first.text != second.text and first.text and second.text
        assert all(item["response_format"]["json_schema"]["name"] == "public_speech" for item in requests)

    def test_address_evidence_cannot_suppress_without_grounded_other_addressee(self):
        from sophon_harness.conversation_recovery import intent_messages

        media = AudioTurn(b"", user_text="What are you reading?", admission_pcm=bytes(640))
        prompt, _ = intent_messages([{"role": "user", "content": media.user_text}], 0, media.user_text)
        answer = {"decision": "elsewhere", "evidence_kind": "other_address", "quote": "Alex"}
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(
                lambda request: completion(content=json.dumps(answer)))) as model:
            assert model.classify_address_evidence(prompt, media=media, cancelled=Event()) == "ambiguous"

    def test_reviewer_can_choose_native_evidence_work_after_typed_draft(self):
        from sophon_harness.conversation_recovery import intent_messages
        text = "What is the current network status?"
        media = AudioTurn(b"", user_text=text, conversational=True)
        history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": text}]
        tools = [{"type": "function", "function": {"name": "get_system_snapshot", "parameters": {
                  "type": "object", "properties": {}, "additionalProperties": False}}}]
        review = {"addressee_evidence": "", "addressee": "phosphor", "invitation": "invited", "evidence_kind": "engaged",
                  "adequacy": "needs_revision", "revision_mode": "tools", "revision_reason": "Inspect the current measured device state."}
        requests = []
        drafts = iter([completion(content=json.dumps(review)),
            completion(finish="tool_calls", calls=[{"id": "snapshot", "type": "function", "function": {
                "name": "get_system_snapshot", "arguments": "{}"}}])])
        def handler(request):
            requests.append(json.loads(request.content))
            return next(drafts)
        prompt, choices = intent_messages(history, 1, text, {"speech": "Everything is probably fine."},
                                          structured=True, available_tools=("get_system_snapshot",))
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            assert model.classify_conversation(prompt, choices, cancelled=Event()) == "retry"
            turn = model.complete_turn(history, media=media, tools=tools, audio_index=1, max_new_tokens=128, cancelled=Event())
        assert turn.calls[0].name == "get_system_snapshot"
        assert requests[1]["tools"] == tools
        assert "Inspect the current measured device state." in requests[1]["messages"][0]["content"]
        assert requests[0]["chat_template_kwargs"]["enable_thinking"] is False
        assert requests[0]["max_tokens"] == 384
        assert requests[0]["response_format"]["json_schema"]["schema"]["properties"]["revision_reason"]["maxLength"] == 160

    def test_reviewer_can_emit_a_specific_clarification_from_conflicting_evidence(self):
        from sophon_harness.conversation_recovery import intent_messages
        text = "Check the reading in the study."
        history = [{"role":"system","content":"Speak naturally."},{"role":"user","content":text}]
        question = "Which reading did you mean, the temperature or the meter?"
        review = {"addressee_evidence":"","addressee":"phosphor","invitation":"invited","evidence_kind":"engaged",
                  "adequacy":"needs_revision","revision_mode":"clarification","revision_reason":"More than one reading is available.",
                  "clarifying_question":question}
        prompt, choices = intent_messages(history,1,text,{"speech":"I found two readings."},structured=True)
        with OrnithBackplane("http://127.0.0.1","ornith",transport=httpx.MockTransport(
                lambda _request: completion(content=json.dumps(review)))) as model:
            assert model.classify_conversation(prompt,choices,cancelled=Event()) == ("clarify",question)

    def test_learned_readout_is_retained_across_conversational_retries(self):
        text = "What is the station limit?"
        readouts = []
        def learned(query):
            readouts.append(query)
            return [{"subject": "station", "predicate": "limit", "value": "73 pascals", "status": "verified"}]
        media = AudioTurn(b"", user_text=text, conversational=True, learned_lookup=learned)
        history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": text}]
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content=json.dumps({"decision": "speak", "reply": "It is 73 pascals.", "delivery": "none"}))
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            for _ in range(2):
                model.complete_turn(history, media=media, tools=[], audio_index=1, max_new_tokens=128, cancelled=Event())
        assert readouts == [text]
        assert all("73 pascals" in item["messages"][0]["content"] for item in requests)

    def test_copied_caller_prefix_is_recognized_as_a_draft_error(self):
        from sophon_harness.conversation_recovery import prefixed_caller_reply

        self.assertTrue(prefixed_caller_reply("[clear] What a beautiful day today. Yes indeed, it is pleasant.",
                                              "What a beautiful day today."))
        self.assertFalse(prefixed_caller_reply("It is lovely outside.", "What a beautiful day today."))

    def test_accumulated_reply_uses_model_native_retry_without_cached_prompt(self):
        requests = []
        drafts = iter(["[clear]It is on the shelf. What color is the notebook?", "The notebook is blue."])

        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content=next(drafts))

        messages = [{"role": "system", "content": "Speak naturally."},
                    {"role": "user", "content": "Where is the notebook?"},
                    {"role": "assistant", "content": "It is on the shelf."},
                    {"role": "user", "content": "What color is the notebook?"}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model._structured_generation(messages, [], 160, Event(), live_voice=True)
        self.assertEqual(turn.text, "The notebook is blue.")
        self.assertTrue(requests[0]["cache_prompt"])
        self.assertFalse(requests[1]["cache_prompt"])
        self.assertEqual(requests[1]["messages"][1:], messages[1:])

    def test_normal_reply_and_independent_quote_are_not_accumulation(self):
        from sophon_harness.conversation_recovery import accumulated_reply, copied_caller_reply

        prior = "It is on the shelf."
        caller = "What color is the notebook?"
        self.assertFalse(accumulated_reply(prior, caller, prior))
        self.assertFalse(accumulated_reply(caller, caller, prior))
        self.assertFalse(accumulated_reply("The notebook is blue.", caller, prior))
        self.assertTrue(copied_caller_reply(caller, caller))
        self.assertFalse(copied_caller_reply("The notebook is blue.", caller))

    def test_copy_review_normalizes_written_products_without_losing_an_answer(self):
        from sophon_harness.conversation_recovery import copied_caller_reply

        question = "Could you calculate 6,115 multiplied by 243?"
        self.assertTrue(copied_caller_reply(
            "Six thousand one hundred fifteen times two hundred forty-three.", question))
        self.assertFalse(copied_caller_reply(
            "Six thousand one hundred fifteen times two hundred forty-three is 1,485,945.", question))

    def test_short_copied_draft_with_an_added_word_is_not_an_answer(self):
        from sophon_harness.conversation_recovery import copied_caller_reply

        request = "Could you check the front door?"
        self.assertTrue(copied_caller_reply("Check the front door now.", request))
        self.assertFalse(copied_caller_reply("I'll check the front door.", request))
        self.assertFalse(copied_caller_reply("Is the door unlocked?", request))

    def test_interrupted_history_is_labeled_for_model_and_source_text_is_unchanged(self):
        from sophon_harness.duplex_voice import _Turn

        history = _Turn(1, heard="Please describe the scenery.").history(interrupted=True, now=1.0)
        self.assertEqual(history[0]["content"], "Please describe the scenery.")
        self.assertTrue(history[0]["_phosphor_interrupted"])
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content="Of course. What would you like to discuss?")

        messages = [*history, {"role": "user", "content": "Let's change topics."}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            model.complete_turn(messages, max_new_tokens=64, cancelled=Event())
        prior = next(message for message in requests[0]["messages"] if message["role"] == "user")
        self.assertIn("interrupted or failed", prior["content"])
        self.assertNotIn("_phosphor_interrupted", prior)
        self.assertEqual(history[0]["content"], "Please describe the scenery.")

    def test_timeout_reports_the_failure_without_request_content(self):
        def handler(request):
            raise httpx.ReadTimeout("Private request details", request=request)

        timings = []
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            with model.interruptible(Event(), timing=lambda **fields: timings.append(fields)):
                with self.assertRaisesRegex(RuntimeError, "ReadTimeout"):
                    model._chat([{"role": "user", "content": "Private input"}], max_tokens=32)
        self.assertEqual(timings[-1]["status"], "error")
        self.assertEqual(timings[-1]["error_type"], "ReadTimeout")
        self.assertNotIn("Private", str(timings))

    def test_request_timing_records_stage_and_counts_without_message_content(self):
        timings = []

        def handler(_request):
            body = completion(content="A private response.").json()
            body["usage"] = {"prompt_tokens": 18, "completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 2}}
            body["timings"] = {"prompt_n": 9, "cache_n": 9, "prompt_ms": 17.0, "predicted_ms": 42.0}
            return httpx.Response(200, json=body)

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            with model.interruptible(Event(), timing=lambda **fields: timings.append(fields)):
                model._chat([{"role": "user", "content": "A private request."}], max_tokens=32,
                            chat_template_kwargs={"enable_thinking": True}, reasoning_budget_tokens=16)
        self.assertEqual(len(timings), 2)
        self.assertEqual([row["phase"] for row in timings], ["start", "end"])
        self.assertEqual(timings[0]["request_id"], timings[1]["request_id"])
        self.assertEqual(timings[1]["stage"], "native")
        self.assertEqual(timings[1]["http_status"], 200)
        self.assertEqual(timings[1]["prompt_tokens"], 18)
        self.assertEqual(timings[1]["completion_tokens"], 5)
        self.assertTrue(timings[0]["thinking_enabled"])
        self.assertEqual(timings[0]["reasoning_budget_tokens"], 16)
        self.assertEqual(timings[0]["max_completion_tokens"], 32)
        self.assertEqual(timings[1]["reasoning_tokens"], 2)
        self.assertEqual(timings[1]["prefill_tokens"], 9)
        self.assertEqual(timings[1]["cached_tokens"], 9)
        self.assertEqual(timings[1]["prefill_ms"], 17.0)
        self.assertEqual(timings[1]["decode_ms"], 42.0)
        self.assertGreaterEqual(timings[1]["elapsed_s"], 0)
        self.assertNotIn("private", json.dumps(timings))

    def test_small_native_slot_reuses_tool_prefix_across_drafts(self):
        from sophon_harness.conversation_recovery import CONTROL_TOOL

        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content="Available evidence.")

        tools = [CONTROL_TOOL, *[
            {"type": "function", "function": {"name": name, "description": "x" * length,
                "parameters": {"type": "object", "properties": {}}}}
            for name, length in (("shell", 120), ("tool_search", 100), ("extended", 6000))
        ]]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            model.context_window = 4096
            model.tool_schema_budget = 2048
            for stage, limit, history in (
                ("native_acoustic_prefix_warmup", 1, []),
                ("speculative_native_turn", 768, [{"role": "assistant", "content": "Previous answer."}]),
            ):
                messages = [{"role": "system", "content": "Answer naturally."}, *history,
                            {"role": "user", "content": "What is available?"}]
                model._chat(messages, max_tokens=limit, tools=tools, timing_stage=stage)
        self.assertEqual(requests[0]["tools"], requests[1]["tools"])
        self.assertEqual(requests[0]["messages"][0], requests[1]["messages"][0])
        self.assertEqual({t["function"]["name"] for t in requests[1]["tools"]},
                         {"conversation_disposition", "shell", "tool_search"})

    def test_constrained_native_menu_caps_schema_prefill_with_discovery(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return completion(content="Available evidence.")

        def definition(name, length):
            return {"type": "function", "function": {"name": name, "description": "x" * length,
                    "parameters": {"type": "object", "properties": {}}}}

        tools = [definition(name, 100) for name in ("shell", "tool_search", "conversation_disposition", "conversation_update", "selected")]
        tools += [definition(f"optional_{index}", 2400) for index in range(10)]
        messages = [{"role": "user", "content": "Inspect the device."},
                    {"role": "tool", "name": "tool_search", "content": json.dumps({"data": {"available_tools": ["selected"]}})}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            model.context_window = 32768
            model.tool_schema_budget = 1800
            model._chat(messages, max_tokens=64, tools=tools)
        supplied = requests[-1]["tools"]
        names = {tool["function"]["name"] for tool in supplied}
        self.assertTrue({"shell", "tool_search", "selected", "conversation_update"} <= names)
        self.assertLess(len(supplied), len(tools))
        self.assertTrue(all(tool in tools for tool in supplied))
        self.assertIn("tool_search to discover", json.dumps(requests[-1]["messages"]))

    def test_review_receipts_preserve_native_action_and_verified_output(self):
        from sophon_harness.conversation_recovery import intent_messages

        command = "wc -l /tmp/inspection.txt"
        history = [{"role": "system", "content": "Keep evidence."},
                   {"role": "user", "content": "Count the lines in the inspection document."},
                   {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "type": "function",
                       "function": {"name": "shell", "arguments": json.dumps({"command": command})}}]},
                   {"role": "tool", "tool_call_id": "call-1", "name": "shell", "content": json.dumps({
                       "status": "ok", "data": {"metadata": "x" * 2600, "exit_code": 0, "stdout": "24 /tmp/inspection.txt\n"}})}]
        prompt, _ = intent_messages(history, 1, history[1]["content"], draft={"speech": "It has 24 lines."}, structured=True)
        receipt = json.loads(prompt[-1]["content"])["current_task_receipts"][0]
        self.assertEqual(receipt["id"], "call-1")
        self.assertEqual(receipt["call"]["command"], command)
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(receipt["result"]["stdout"], "24 /tmp/inspection.txt\n")
        self.assertEqual(receipt["result"]["exit_code"], 0)

    def test_completion_audit_can_request_remaining_native_work(self):
        from sophon_harness.desktop_controls import DESKTOP_CONTROL_TOOL
        from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall

        calls = [NativeToolCall("skip", "desktop_controls", {"action": "media_next"}),
                 NativeToolCall("pause", "desktop_controls", {"action": "media_pause"})]
        messages = [{"role": "user", "content": "Advance a track, pause, and report the final state."}]
        for call in calls:
            messages.extend([NativeAssistantTurn("", (call,)).as_message(),
                             NativeToolResult(call, "ok", {"effect_verified": True}).as_message()])
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return completion(content="Done.")
            return completion(finish="tool_calls", calls=[{"id": "state", "type": "function", "function": {
                "name": "desktop_controls", "arguments": '{"action":"media_status"}',
            }}])

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn(messages, tools=[DESKTOP_CONTROL_TOOL], max_new_tokens=160, cancelled=Event())
        self.assertIn("audit every requested outcome", requests[1]["messages"][0]["content"])
        self.assertEqual(turn.calls[0].arguments, {"action": "media_status"})

    def test_repeated_desktop_action_resumes_from_observed_effects(self):
        from sophon_harness.desktop_controls import DESKTOP_CONTROL_TOOL
        from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall

        change = NativeToolCall("changed", "desktop_controls", {"action": "media_next"})
        messages = [
            {"role": "user", "content": "Advance one track and pause it."},
            NativeAssistantTurn("", (change,)).as_message(),
            NativeToolResult(change, "ok", {"player": "Music", "title": "Next track", "effect_verified": True}).as_message(),
        ]
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            action = "media_next" if len(requests) < 3 else "media_pause"
            return completion(finish="tool_calls", calls=[{"id": "resumed", "type": "function", "function": {
                "name": "desktop_controls", "arguments": json.dumps({"action": action}),
            }}])

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn(messages, tools=[DESKTOP_CONTROL_TOOL], max_new_tokens=160, cancelled=Event())
        self.assertEqual(turn.calls[0].arguments, {"action": "media_pause"})
        self.assertIn('"title": "Next track"', requests[-1]["messages"][-1]["content"])
        self.assertIn('"blocked_repeats"', requests[-1]["messages"][-1]["content"])
        self.assertFalse(any("tool_calls" in message for message in requests[-1]["messages"]))

    def test_repeated_file_mutation_can_recover_without_executing_the_copy_again(self):
        from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall

        arguments = {"action": "copy", "path": "draft.txt", "destination": "review.txt"}
        call = NativeToolCall("copied", "workspace_file", arguments)
        messages = [
            {"role": "user", "content": "Copy the draft and verify the resulting file."},
            NativeAssistantTurn("", (call,)).as_message(),
            NativeToolResult(call, "ok", {"path": "review.txt", "effect_verified": True}).as_message(),
        ]
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            selected = arguments if len(requests) == 1 else {"action": "read", "path": "review.txt"}
            return completion(finish="tool_calls", calls=[{"id": "file", "type": "function", "function": {
                "name": "workspace_file", "arguments": json.dumps(selected),
            }}])

        tools = [{"type": "function", "function": {"name": "workspace_file", "parameters": {"type": "object"}}}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn(messages, tools=tools, max_new_tokens=160, cancelled=Event())
        self.assertEqual(turn.calls[0].arguments, {"action": "read", "path": "review.txt"})
        self.assertIn('"blocked_repeats"', requests[-1]["messages"][-1]["content"])

    def test_compacting_prior_turn_keeps_verified_artifact_reference(self):
        from sophon_harness.ornith import _compact_completed_turns
        from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall

        call = NativeToolCall("write", "workspace_file", {"action": "write", "path": "draft.md"})
        messages = [
            {"role": "system", "content": "Keep evidence."},
            {"role": "user", "content": "Make the draft."},
            NativeAssistantTurn("", (call,)).as_message(),
            NativeToolResult(call, "ok", {"path": "/tmp/draft.md", "filesystem_change_verified": True,
                                         "content": "bulk" * 500}).as_message(),
            {"role": "assistant", "content": "The draft is ready."},
            {"role": "user", "content": "Now open it."},
        ]
        reduced = _compact_completed_turns(messages)
        self.assertIn('"/tmp/draft.md"', reduced[0]["content"])
        self.assertIn('"filesystem_change_verified": true', reduced[0]["content"])
        self.assertNotIn("bulk", reduced[0]["content"])
        self.assertEqual(reduced[-1], messages[-1])

    def test_desktop_retry_is_available_after_another_input(self):
        from sophon_harness.ornith import _desktop_input_since
        from training_suite.models.native_turn import NativeToolCall

        first = NativeToolCall("earlier", "computer", {"action": "key", "text": "End"})
        observe = NativeToolCall("observe", "computer", {"action": "screenshot"})
        move = NativeToolCall("moved", "computer", {"action": "key", "text": "Up"})
        messages = [NativeToolResult(first, "ok", {"action": "key"}).as_message(),
                    NativeToolResult(observe, "ok", {"action": "screenshot"}).as_message()]
        self.assertFalse(_desktop_input_since(messages, first.id))
        messages.append(NativeToolResult(move, "ok", {"action": "key"}).as_message())
        self.assertTrue(_desktop_input_since(messages, first.id))

    def test_playback_status_can_be_read_again_after_opening_a_desktop_item(self):
        from sophon_harness.desktop_controls import DESKTOP_CONTROL_TOOL
        from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall

        status = NativeToolCall("before", "desktop_controls", {"action": "media_status"})
        launched = NativeToolCall("launch", "desktop_controls", {"action": "media_open_link", "url": "https://catalog.example/item/abc"})
        messages = [
            {"role": "user", "content": "Open the requested item, then check playback."},
            NativeAssistantTurn("", (status,)).as_message(),
            NativeToolResult(status, "ok", {"players": []}).as_message(),
            NativeAssistantTurn("", (launched,)).as_message(),
            NativeToolResult(launched, "ok", {"action": "media_open_link", "launch_requested": True}).as_message(),
        ]
        result = completion(finish="tool_calls", calls=[{"id": "after", "type": "function", "function": {
            "name": "desktop_controls", "arguments": '{"action":"media_status"}',
        }}])
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(lambda _: result)) as model:
            turn = model.complete_turn(messages, tools=[DESKTOP_CONTROL_TOOL], max_new_tokens=160, cancelled=Event())
        self.assertEqual(turn.calls[0].arguments, status.arguments)

    def test_complete_native_serialization_is_decoded_without_rewriting_arguments(self):
        from sophon_harness.computer import COMPUTER_TOOL

        reply = ("I can select the control.\n<tool_call>\n<function=computer>\n<parameter=action>\nleft_click\n"
                 "</parameter>\n<parameter=x>\n86\n</parameter>\n<parameter=y>\n216\n</parameter>\n"
                 "</function>\n</tool_call>")
        turn = OrnithBackplane._decode({"content": reply}, [COMPUTER_TOOL])
        self.assertEqual(turn.text, "I can select the control.")
        self.assertEqual(turn.calls[0].arguments, {"action": "left_click", "x": 86, "y": 216})
        with self.assertRaisesRegex(ValueError, "available tool"):
            OrnithBackplane._decode({"content": reply}, [])

    def test_visual_locator_converts_a_normalized_point_to_focused_window_pixels(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        payload = completion(content='{"found":true,"x":750,"y":100,"observation":"A gear icon."}')
        with TemporaryDirectory() as directory, OrnithBackplane(
            "http://127.0.0.1", "ornith", transport=httpx.MockTransport(lambda _: payload),
        ) as model:
            frame = Path(directory) / "window.png"
            frame.write_bytes(b"\x89PNG\r\n\x1a\n")
            result = model.locate_screen_control({"focus_preview": {"path": str(frame), "window": "0x22", "width": 800,
                                                                    "height": 600}}, "Locate the settings icon.")
        self.assertEqual(result["estimated_click"], {"action": "left_click", "x": 600, "y": 60, "space": "window",
                                                       "window": "0x22"})

    def test_verified_browser_result_recovers_from_repeated_navigation(self):
        from sophon_harness.learned_skills import FOLLOW_LINK, FOLLOW_LINK_SCHEMA
        from training_suite.models.native_turn import NativeToolCall

        click = NativeToolCall("already-verified", FOLLOW_LINK, {"label": "Plan"})
        receipt = NativeToolResult(click, "ok", {
            "title": "Garden Plan", "url": "http://example.test/plan", "skill_effect_verified": True,
        })
        calls = []

        def handler(request):
            payload = json.loads(request.content)
            calls.append(payload)
            if len(calls) == 1:
                return completion(calls=[{
                    "id": "unnecessary-repeat", "type": "function",
                    "function": {"name": FOLLOW_LINK, "arguments": '{"label":"Plan"}'},
                }], finish="tool_calls")
            return completion(content='{"reply":"The page title is Garden Plan."}')

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn([
                {"role": "user", "content": "Follow Plan and say the title."},
                {"role": "assistant", "content": "", "tool_calls": [click.as_message_call()]},
                receipt.as_message(),
            ], tools=[FOLLOW_LINK_SCHEMA], max_new_tokens=100, cancelled=Event())
        self.assertEqual(turn.text, "The page title is Garden Plan.")
        self.assertEqual(turn.calls, ())
        self.assertNotIn("tools", calls[1])
        self.assertEqual(calls[1]["response_format"]["json_schema"]["name"], "spoken_tool_result")

    def test_final_browser_action_keeps_other_requested_tools_available(self):
        from sophon_harness.learned_skills import FOLLOW_LINK, FOLLOW_LINK_SCHEMA
        from training_suite.models.native_turn import NativeToolCall

        click = NativeToolCall("verified-final", FOLLOW_LINK, {"label": "Plan", "final_action": True})
        receipt = NativeToolResult(click, "ok", {
            "title": "Garden Plan", "skill_effect_verified": True, "final_action": True,
        })
        clock = {"type": "function", "function": {"name": "get_current_time", "parameters": {"type": "object"}}}

        def handler(request):
            payload = json.loads(request.content)
            self.assertIn(clock, payload["tools"])
            self.assertIn("Complete any other actions", payload["messages"][0]["content"])
            return completion(calls=[{
                "id": "clock-check", "type": "function",
                "function": {"name": "get_current_time", "arguments": "{}"},
            }], finish="tool_calls")

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn([
                {"role": "user", "content": "Follow Plan and read its title, then check the device clock."},
                {"role": "assistant", "content": "", "tool_calls": [click.as_message_call()]},
                receipt.as_message(),
            ], tools=[FOLLOW_LINK_SCHEMA, clock], max_new_tokens=100, cancelled=Event())
        self.assertEqual([call.name for call in turn.calls], ["get_current_time"])

    def test_current_date_is_spoken_from_the_clock_receipt(self):
        schema = {"type": "function", "function": {"name": "get_current_time", "parameters": {"type": "object"}}}
        calls = []

        def dispatch(call, _cancelled):
            calls.append(call.name)
            return NativeToolResult(call, "ok", {"date": "2026-12-05", "time": "2026-12-05T10:44:44-08:00"})

        def handler(_request):
            self.fail("the device date should come from the clock receipt")

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            events = list(NativeTurnRuntime(model).run_committed_turn([
                {"role": "user", "content": "What's today's date?"},
            ], tools=[schema], dispatch=dispatch, speak=False))
        self.assertEqual(calls, ["get_current_time"])
        self.assertEqual(events[-1].text, "Today is Saturday, December 5, 2026.")

    def test_interruption_cancels_a_backplane_http_request(self):
        from sophon_harness.ornith import OrnithTurnInterrupted

        started, cancelled, socket_closed = Event(), Event(), Event()
        failures = []

        async def handler(_request):
            started.set()
            try:
                await asyncio.sleep(2)
                return completion(content="The prior answer.")
            finally:
                socket_closed.set()

        def generate():
            try:
                with model.interruptible(cancelled):
                    model._chat([{"role": "user", "content": "An interrupted question."}], max_tokens=32)
            except OrnithTurnInterrupted as error:
                failures.append(error)

        with OrnithBackplane("http://127.0.0.1:18215", "ornith", transport=httpx.MockTransport(handler)) as model:
            thread = Thread(target=generate)
            thread.start()
            self.assertTrue(started.wait(1))
            cancelled.set()
            thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertTrue(socket_closed.is_set())
        self.assertEqual(len(failures), 1)

    def test_dictated_lines_distinguish_editorial_capitalization_from_explicit_case(self):
        from sophon_harness.ornith import _dictated_lines

        self.assertEqual(_dictated_lines("Write a text file with exactly three lines. START, Start, finish. "
                                         "End each line with a newline."), "start\nstart\nfinish\n")
        self.assertEqual(_dictated_lines("Create a text file containing three newline-terminated lines. "
                                         "The first two say OPEN. The third says CLOSED."), "open\nopen\nclosed\n")
        self.assertIsNone(_dictated_lines("Write a case-sensitive text file with three lines. A, B, C. "
                                          "End each line with a newline."))

    def test_spoken_checksum_extension_keeps_the_algorithm_and_explicit_spelling(self):
        from sophon_harness.ornith import _spoken_extensions

        self.assertEqual(_spoken_extensions("Use SHA-256 and save report dot SHA-256."),
                         "Use SHA-256 and save report dot sha256.")
        self.assertEqual(_spoken_extensions("Use the uppercase extension report.SHA-256."),
                         "Use the uppercase extension report.SHA-256.")

    def test_configured_transcriber_receives_audio_and_failure_is_visible(self):
        from sophon_harness.ornith import InvalidAcousticEvidence

        responses = iter((httpx.Response(200, json={"text": "Open status dot TXT."}), httpx.Response(503)))
        requests = []

        def handler(request):
            requests.append(str(request.url))
            self.assertIn(b"RIFF", request.content)
            return next(responses)

        endpoint = "http://127.0.0.1:18216/v1/audio/transcriptions"
        with OrnithBackplane("http://127.0.0.1:18215", "ornith", transcription_url=endpoint,
                             transport=httpx.MockTransport(handler)) as model:
            turn = AudioTurn(b"\x00" * 32)
            model._perceive(turn)
            self.assertEqual(turn.user_text, "Open status dot TXT.")
            self.assertEqual(turn.pcm, b"")
            with self.assertRaises(InvalidAcousticEvidence):
                model._perceive(AudioTurn(b"\x00" * 32))
        self.assertEqual(requests, [endpoint, endpoint])

    def test_first_file_replace_preserves_requested_text_and_count(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            args = {"action": "replace", "old_text": "draft\ndraft", "new_text": "final\nfinal"}
            if len(requests) == 2:
                args = {"action": "replace", "old_text": "draft", "new_text": "final", "expected_occurrences": 2}
            return completion(finish="tool_calls", calls=[{"id": "update", "type": "function", "function": {
                "name": "workspace_file", "arguments": json.dumps(args),
            }}])

        tool = {"type": "function", "function": {"name": "workspace_file", "parameters": {"type": "object"}}}
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn([{"role": "user", "content": "Use workspace file to replace draft with final "
                                        "with an expected count of two."}], tools=[tool],
                                       max_new_tokens=100, cancelled=Event())
        self.assertEqual(turn.calls[0].arguments["old_text"], "draft")
        self.assertEqual(turn.calls[0].arguments["expected_occurrences"], 2)
        self.assertIn("expected_occurrences 2", requests[0]["messages"][0]["content"])
        shape = requests[0]["tools"][0]["function"]["parameters"]["properties"]
        self.assertEqual(shape["old_text"], {"const": "draft"})
        self.assertIn("rejected before execution", requests[1]["messages"][0]["content"])

    def test_retry_uses_reported_count_after_reading_the_same_file(self):
        path = "memo.txt"
        initial = {"action": "replace", "path": path, "old_text": "draft", "new_text": "final",
                   "expected_occurrences": 1}
        corrected = {**initial, "expected_occurrences": 3}
        requests = []
        replies = iter((("guard", initial), ("observe", {"action": "read", "path": path}),
                        ("retry", corrected), (None, None)))

        def handler(request):
            requests.append(json.loads(request.content))
            identifier, arguments = next(replies)
            if identifier is None:
                return completion(content="Updated all three matches.")
            return completion(finish="tool_calls", calls=[{"id": identifier, "type": "function", "function": {
                "name": "workspace_file", "arguments": json.dumps(arguments),
            }}])

        def dispatch(call, _):
            if call.id == "guard":
                return NativeToolResult(call, "error", {"error": "ToolInputError", "retry_mode": "correct_arguments",
                                                       "message": "old_text occurrence mismatch: expected 1, found 3"})
            return NativeToolResult(call, "ok", {"action": call.arguments["action"], "path": path})

        tool = {"type": "function", "function": {"name": "workspace_file", "parameters": {"type": "object"}}}
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            response = list(NativeTurnRuntime(model).run_committed_turn([
                {"role": "user", "content": "Use workspace file to replace draft with final. Start with a count of "
                 "one and retry with the observed count after reading the file if the guard fails."},
            ], tools=[tool], dispatch=dispatch, speak=False, max_tool_rounds=8))
        self.assertEqual(response[-1].text, "Updated all three matches.")
        self.assertEqual(requests[2]["tool_choice"], "required")
        shape = requests[2]["tools"][0]["function"]["parameters"]["properties"]
        self.assertEqual(shape["path"], {"const": path})
        self.assertEqual(shape["expected_occurrences"], {"const": 3})
        self.assertEqual(requests[3]["tool_choice"], "auto")

    def test_compiled_pattern_is_written_verbatim_through_the_workspace_tool(self):
        from training_suite.models.native_turn import NativeToolCall

        pattern = r'\A"(?:[^"\\]|\\["\\])*"\Z'
        compile_call = NativeToolCall("compile", "regex_infer_fields", {})
        compiled = NativeToolResult(compile_call, "ok", {"pattern": pattern, "example_matched": True})

        def handler(request):
            tool = json.loads(request.content)["tools"][0]["function"]
            self.assertEqual(tool["name"], "regex_save")
            self.assertEqual(list(tool["parameters"]["properties"]), ["path"])
            return completion(finish="tool_calls", calls=[{
                "id": "save", "type": "function",
                "function": {"name": "regex_save", "arguments": '{"path":"rule.txt"}'},
            }])

        tool = {"type": "function", "function": {"name": "workspace_file", "parameters": {"type": "object"}}}
        messages = [{"role": "user", "content": "Use workspace_file to write the repaired regex to rule.txt."},
                    {"role": "assistant", "tool_calls": [compile_call.as_message_call()]}, compiled.as_message()]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn(messages, tools=[tool], max_new_tokens=100, cancelled=Event())

        self.assertEqual(turn.calls, (NativeToolCall("save", "workspace_file", {
            "action": "write", "path": "rule.txt", "content": pattern + "\n",
        }),))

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
        self.assertEqual([message["content"] for message in payloads[4]["messages"] if message["role"] == "user"],
                         ["What time is it?", "Repeat that time."])
        self.assertEqual(payloads[4]["messages"][-1]["content"], "Repeat that time.")
        self.assertNotIn("Private reasoning", json.dumps(payloads))

    def test_unintelligible_speech_cannot_dispatch(self):
        def handler(request):
            return completion(content="<speech_transcript></speech_transcript><audio_observation>Music</audio_observation>")

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            with self.assertRaisesRegex(ValueError, "no intelligible speech"):
                model.complete_turn([{"role": "user", "content": ""}], media=AudioTurn(b""),
                                    audio_index=0, max_new_tokens=64, cancelled=Event())

    def test_passive_audio_does_not_become_part_of_the_spoken_request(self):
        payloads = []
        replies = iter([
            completion(content="<speech_transcript>How are you?</speech_transcript>"
                               "<audio_observation>A fan and a door shutting.</audio_observation>"),
            completion(content="I'm ready to help."),
        ])

        def handler(request):
            payloads.append(json.loads(request.content))
            return next(replies)

        audio = AudioTurn(b"\x01\x00" * 128)
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            result = model.complete_turn([{"role": "user", "content": ""}], media=audio,
                                         audio_index=0, max_new_tokens=64, cancelled=Event())
        self.assertEqual(result.text, "I'm ready to help.")
        self.assertEqual(audio.audio_observation, "A fan and a door shutting.")
        chat = payloads[-1]["messages"]
        self.assertEqual(chat[-1]["content"], "How are you?")
        self.assertNotIn(audio.audio_observation, json.dumps(chat))
        self.assertNotIn("media perception encoder", json.dumps(chat))

    def test_malformed_transcription_is_retried_without_exposing_a_tool_catalog(self):
        requests = []
        responses = iter([
            completion(content="I can help with that."),
            completion(content='{"speech_transcript":"List the networks.","audio_observation":""}'),
        ])

        def handler(request):
            requests.append(json.loads(request.content))
            return next(responses)

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            evidence = model._recognize(b"\x01\x00")
        self.assertEqual(evidence["speech_transcript"], "List the networks.")
        self.assertEqual(requests[1]["response_format"]["type"], "json_schema")
        self.assertTrue(all("tools" not in request and not request["cache_prompt"] for request in requests))

    def test_transcript_that_copies_perception_instructions_is_recognized_again(self):
        import re
        from training_suite.training.audio_bridge_training import MEDIA_INSTRUCTION

        leaked = re.sub(r"<[^>]+>", " ", MEDIA_INSTRUCTION)
        replies = iter([
            completion(content=f"<speech_transcript>Do you hear the rain? {leaked}</speech_transcript>"
                               "<audio_observation></audio_observation>"),
            completion(content='{"speech_transcript":"Do you hear the rain?","audio_observation":""}'),
        ])
        with OrnithBackplane("http://127.0.0.1", "ornith",
                             transport=httpx.MockTransport(lambda request: next(replies))) as model:
            evidence = model._recognize(b"\x01\x00")
        self.assertEqual(evidence["speech_transcript"], "Do you hear the rain?")

    def test_empty_transcript_can_recover_with_acoustic_only_retry(self):
        requests = []
        responses = iter([
            completion(content="<speech_transcript></speech_transcript><audio_observation>Noise</audio_observation>"),
            completion(content='{"speech_transcript":"What is open?","audio_observation":""}'),
        ])

        def handler(request):
            requests.append(json.loads(request.content))
            return next(responses)

        turn = AudioTurn(b"\x01\x00" * 512)
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            model._perceive(turn)
        self.assertEqual(turn.user_text, "What is open?")
        self.assertEqual(len(requests), 2)
        self.assertTrue(all("tools" not in request and not request["cache_prompt"] for request in requests))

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

    def test_invalid_arguments_are_repaired_before_any_dispatch(self):
        payloads = []
        events = iter([
            completion(finish="tool_calls", calls=[{"id": "bad", "type": "function", "function": {
                "name": "safe_math_eval", "arguments": '{"expression":7}',
            }}]),
            completion(finish="tool_calls", calls=[{"id": "good", "type": "function", "function": {
                "name": "safe_math_eval", "arguments": '{"expression":"3+4"}',
            }}]),
            completion(content="It is seven."),
        ])

        def handler(request):
            payloads.append(json.loads(request.content))
            return next(events)

        calls = []

        def dispatch(call, _):
            calls.append(call)
            return NativeToolResult(call, "ok", {"value": 7})

        tools = [{"type": "function", "function": {"name": "safe_math_eval", "parameters": {
            "type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"],
        }}}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            result = list(NativeTurnRuntime(model).run_committed_turn(
                [{"role": "user", "content": ""}], media=AudioTurn(b"", "Add three and four."),
                speak=False, tools=tools, dispatch=dispatch,
            ))
        self.assertEqual([call.id for call in calls], ["good"])
        self.assertEqual(result[-1].text, "It is seven.")
        self.assertIn("rejected before execution", payloads[1]["messages"][0]["content"])

    def test_truncated_tool_request_gets_a_larger_retry_before_dispatch(self):
        budgets = []
        responses = iter([
            completion(finish="length"),
            completion(finish="tool_calls", calls=[{"id": "complete", "type": "function", "function": {
                "name": "get_current_time", "arguments": "{}",
            }}]),
        ])

        def handler(request):
            budgets.append(json.loads(request.content)["max_tokens"])
            return next(responses)

        tools = [{"type": "function", "function": {
            "name": "get_current_time", "parameters": {"type": "object", "additionalProperties": False},
        }}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model._structured_generation([{"role": "user", "content": "What time is it?"}],
                                                tools, 160, Event())
        self.assertEqual(budgets, [256, 512])
        self.assertEqual([call.id for call in turn.calls], ["complete"])

    def test_followup_after_token_limit_preserves_a_native_tool_retry(self):
        from sophon_harness.computer import COMPUTER_TOOL
        from sophon_harness.ornith import _SCREEN_OBSERVATION

        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return completion(finish="length")
            return completion(finish="tool_calls", calls=[{
                "id": "recovered", "type": "function", "function": {
                    "name": "computer", "arguments": '{"action":"key","text":"Tab"}',
                },
            }])

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            messages = [
                {"role": "user", "content": "Move focus to the next control."},
                {"role": "tool", "name": "computer", "content": json.dumps({"data": {"screenshot": {
                    "visible_text": ["23,45: First control"],
                }}})},
                {"role": "user", _SCREEN_OBSERVATION: True, "content": [{"type": "image_url"}]},
            ]
            turn = model._structured_generation(messages, [COMPUTER_TOOL], 160, Event(), following_receipt=True)
        self.assertEqual([r["max_tokens"] for r in requests], [384, 768])
        self.assertEqual([r["chat_template_kwargs"]["enable_thinking"] for r in requests], [True, False])
        self.assertEqual([r["tool_choice"] for r in requests], ["auto", "auto"])
        self.assertEqual(requests[0]["messages"][-1]["content"], [{"type": "image_url"}])
        self.assertEqual(requests[1]["messages"][-1]["content"], messages[1]["content"])
        self.assertEqual(turn.calls[0].arguments, {"action": "key", "text": "Tab"})

    def test_explicit_calculator_request_keeps_native_args_and_excludes_other_schemas(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return completion(finish="tool_calls", calls=[{"id": "user_selected", "type": "function", "function": {
                "name": "safe_math_eval", "arguments": '{"expression":"13 * 17"}',
            }}])

        tools = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
                 for name in ("safe_math_eval", "get_current_time")]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn([{"role": "user", "content": "Use the calculator to multiply 13 by 17."}],
                                       tools=tools, max_new_tokens=160, cancelled=Event())
        self.assertEqual(requests[0]["tool_choice"], "required")
        self.assertEqual([schema["function"]["name"] for schema in requests[0]["tools"]], ["safe_math_eval"])
        self.assertEqual(turn.calls[0].arguments, {"expression": "13 * 17"})

    def test_native_image_survives_tool_continuation(self):
        payloads = []
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,cGl4ZWxz"}}
        events = iter([
            completion(content='{"observation":"A red sign fills the center of the image.","tool_required":true}'),
            completion(finish="tool_calls", calls=[{"id": "clock", "type": "function", "function": {
                "name": "get_current_time", "arguments": "{}",
            }}]),
            completion(content="The red sign means I should check the clock. It is noon."),
        ])

        def handler(request):
            payloads.append(json.loads(request.content))
            return next(events)

        tools = [{"type": "function", "function": {
            "name": "get_current_time", "parameters": {"type": "object"},
        }}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            list(NativeTurnRuntime(model).run_committed_turn(
                [{"role": "user", "content": ""}], media=AudioTurn(b"", "Check the clock if the sign is red.", image),
                speak=False, tools=tools, dispatch=lambda call, _: NativeToolResult(call, "ok", {"hour": 12}),
            ))
        self.assertEqual(payloads[0]["messages"][1]["content"][0], image)
        self.assertNotIn("tools", payloads[0])
        self.assertEqual(payloads[1]["tool_choice"], "required")
        self.assertTrue(all(any(
            message["role"] == "user" and "A red sign fills" in message["content"]
            for message in payload["messages"]
        ) for payload in payloads[1:]))

    def test_transient_read_can_repeat_once_and_then_reports_failure(self):
        responses = []
        for identifier in ("first", "second", "third"):
            responses.append(completion(finish="tool_calls", calls=[{
                "id": identifier, "type": "function",
                "function": {"name": "get_current_time", "arguments": "{}"},
            }]))
        responses.append(completion(content="The clock is temporarily unavailable."))
        sequence = iter(responses)

        def handler(_request):
            return next(sequence)

        calls = []

        def dispatch(call, _):
            calls.append(call.id)
            return NativeToolResult(call, "error", {"retry_mode": "repeat_read_once"})

        tools = [{"type": "function", "function": {
            "name": "get_current_time", "parameters": {"type": "object"},
        }}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            result = list(NativeTurnRuntime(model).run_committed_turn(
                [{"role": "user", "content": "What time is it?"}], tools=tools, dispatch=dispatch, speak=False,
            ))
        self.assertEqual(calls, ["first", "second"])
        self.assertEqual(result[-1].text, "The clock is temporarily unavailable.")

    def test_failed_verifier_can_run_after_each_verified_edit(self):
        verification = {"command": "python3 check_pattern.py", "intent": "verify"}
        write = {"action": "write", "path": "rule.txt", "content": "fixed"}
        planned = iter((
            ("shell", "first", verification), ("workspace_file", "repair", write),
            ("shell", "rerun", verification),
            ("workspace_file", "repair_again", {**write, "content": "fixed again"}),
            ("shell", "rerun_again", verification), ("shell", "duplicate", verification),
        ))
        dispatched = []

        def handler(request):
            payload = json.loads(request.content)
            if "tools" not in payload:
                return completion(content="The check passed after the repair.")
            name, identifier, arguments = next(planned)
            schemas = {schema["function"]["name"]: schema["function"]["parameters"] for schema in payload["tools"]}
            if identifier in {"rerun", "rerun_again"}:
                self.assertEqual(set(schemas), {"shell"})
                self.assertEqual(payload["tool_choice"], "required")
                self.assertEqual(schemas["shell"]["properties"], {key: {"const": value}
                                                                for key, value in verification.items()})
            else:
                self.assertEqual(set(schemas), {"shell", "workspace_file"})
            return completion(finish="tool_calls", calls=[{"id": identifier, "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments),
            }}])

        def dispatch(call, _):
            dispatched.append(call.id)
            if call.id in {"first", "rerun"}:
                return NativeToolResult(call, "error", {"intent": "verify", "error": "shell_exit_nonzero",
                                                       "retry_mode": "correct_arguments", "exit_code": 2})
            if call.id in {"repair", "repair_again"}:
                return NativeToolResult(call, "ok", {"task_progress": True})
            return NativeToolResult(call, "ok", {"exit_code": 0})

        tools = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
                 for name in ("shell", "workspace_file", "terminal_session")]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            result = list(NativeTurnRuntime(model).run_committed_turn(
                [{"role": "user", "content": "Use the shell to verify. If it fails, use workspace_file to "
                 "repair the pattern, then use the shell to rerun the check."}],
                tools=tools, dispatch=dispatch, speak=False, max_tool_rounds=6,
            ))
        self.assertEqual(dispatched, ["first", "repair", "rerun", "repair_again", "rerun_again"])
        self.assertEqual(result[-1].text, "The check passed after the repair.")

    def test_explicit_shell_stdin_field_stays_required(self):
        arguments = {"command": "sort", "stdin": "z\na\n"}

        def handler(request):
            payload = json.loads(request.content)
            schema = payload["tools"][0]["function"]["parameters"]
            self.assertEqual(schema["required"], ["command", "stdin"])
            self.assertEqual(payload["tool_choice"], "required")
            proposed = {**arguments, "command": "printf 'z\\na\\n' | sort"}
            return completion(finish="tool_calls", calls=[{
                "id": "sort", "type": "function",
                "function": {"name": "shell", "arguments": json.dumps(proposed)},
            }])

        tool = {"type": "function", "function": {"name": "shell", "parameters": {
            "type": "object", "required": ["command"],
            "properties": {"command": {"type": "string"}, "stdin": {"type": "string"}},
        }}}
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn([
                {"role": "user", "content": "Use the shell to sort z and a. Supply the lines in the stdin field."},
            ], tools=[tool], max_new_tokens=100, cancelled=Event())
        self.assertEqual(turn.calls[0].arguments, arguments)

    def test_script_inspects_the_named_source_before_writing(self):
        def handler(request):
            payload = json.loads(request.content)
            properties = payload["tools"][0]["function"]["parameters"]["properties"]
            self.assertEqual(properties["action"], {"const": "read"})
            self.assertEqual(properties["path"], {"const": "telemetry.json"})
            return completion(finish="tool_calls", calls=[{
                "id": "read", "type": "function", "function": {
                    "name": "workspace_file", "arguments": '{"action":"read","path":"telemetry.json"}',
                },
            }])

        tool = {"type": "function", "function": {"name": "workspace_file", "parameters": {"type": "object"}}}
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn([{"role": "user", "content": "Use workspace_file to create summarize.py "
                                        "to read telemetry.json and generate a summary."}],
                                       tools=[tool], max_new_tokens=100, cancelled=Event())
        self.assertEqual(turn.calls[0].arguments, {"action": "read", "path": "telemetry.json"})

    def test_observed_script_source_does_not_force_another_file_read(self):
        from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall

        previous = NativeToolCall("write", "workspace_file", {
            "action": "write", "path": "telemetry.json", "content": '{"samples":[7]}',
        })
        receipt = NativeToolResult(previous, "ok", {"action": "write", "task_progress": True})

        def handler(request):
            payload = json.loads(request.content)
            self.assertEqual(payload["tool_choice"], "auto")
            return completion(content="I can use the observed source format.")

        tool = {"type": "function", "function": {"name": "workspace_file", "parameters": {"type": "object"}}}
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            model.complete_turn([
                {"role": "user", "content": "Write the telemetry file."},
                NativeAssistantTurn("", (previous,)).as_message(), receipt.as_message(),
                {"role": "user", "content": "Use workspace_file to create summarize.py to read telemetry.json."},
            ], tools=[tool], max_new_tokens=100, cancelled=Event())

    def test_context_recovery_retains_current_turn_receipts(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content)["messages"])
            if len(requests) < 3:
                return httpx.Response(400, json={"error": {
                    "message": "request (9032 tokens) exceeds the available context size (8192 tokens)",
                }})
            return completion(content="The current check passed.")

        system = {"role": "system", "content": "Verify all results."}
        old_user = {"role": "user", "content": "Check the old report."}
        old_call = {"role": "assistant", "content": "", "tool_calls": [{"id": "old"}]}
        old_receipt = {"role": "tool", "tool_call_id": "old", "content": "Old bulky output."}
        old_answer = {"role": "assistant", "content": "The old report passed."}
        current = [{"role": "user", "content": "Check the current report."},
                   {"role": "assistant", "content": "", "tool_calls": [{"id": "current"}]},
                   {"role": "tool", "tool_call_id": "current", "content": "Current verification passed."}]
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            result = model._chat([system, old_user, old_call, old_receipt, old_answer, *current], max_tokens=160)
        self.assertEqual(requests[1], [system, old_user, old_answer, *current])
        self.assertEqual(requests[2], [system, *current])
        self.assertEqual(result["content"], "The current check passed.")


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(OrnithBackplane is None, "requires the pinned Fine-Tuning Suite source")
class OrnithScreenshotTests(unittest.TestCase):
    def test_repeated_desktop_action_can_recover_with_another_native_tool_round(self):
        from sophon_harness.computer import COMPUTER_TOOL
        from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall

        previous = NativeToolCall("first-click", "computer", {"action": "left_click", "x": 4, "y": 8})
        replies = iter([
            {"action": "left_click", "x": 4, "y": 8},
            {"action": "find_text", "text": "Advanced settings"},
        ])
        sent = []

        def handler(request):
            sent.append(json.loads(request.content))
            return completion(finish="tool_calls", calls=[{"id": f"action-{len(sent)}", "type": "function",
                "function": {"name": "computer", "arguments": json.dumps(next(replies))}}])

        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            turn = model.complete_turn([
                {"role": "user", "content": "Open the advanced settings and check the current mode."},
                NativeAssistantTurn("", (previous,)).as_message(),
                NativeToolResult(previous, "ok", {"ok": True, "action": "left_click"}).as_message(),
            ], tools=[COMPUTER_TOOL], max_new_tokens=160, cancelled=Event())
        self.assertEqual([request["tool_choice"] for request in sent], ["auto", "auto"])
        self.assertIn("duplicates an earlier action", sent[1]["messages"][0]["content"])
        self.assertEqual(turn.calls[0].arguments, {"action": "find_text", "text": "Advanced settings"})

    def test_context_recovery_keeps_the_request_and_current_screen_receipts(self):
        from sophon_harness.ornith import _SCREEN_OBSERVATION

        sent = []

        def handler(request):
            sent.append(json.loads(request.content)["messages"])
            if len(sent) <= 2:
                return httpx.Response(400, json={"error": {
                    "message": "request (9502 tokens) exceeds the available context size (8192 tokens)",
                }})
            return completion(content="The new panel is open.")

        user = {"role": "user", "content": "Open the new panel and verify its title."}
        call = {"role": "assistant", "content": "", "tool_calls": [{"id": "inspect"}]}
        screen = {"role": "user", _SCREEN_OBSERVATION: True, "content": [
            {"type": "text", "text": "Screen after your last computer action:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]}
        receipt = {"role": "tool", "name": "computer", "tool_call_id": "inspect", "content": json.dumps({
            "status": "ok", "data": {"action": "screenshot", "screenshot": {
                "width": 900, "height": 600, "visible_text": ["0,0: New panel", "x" * 1600],
            }},
        })}
        with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
            answer = model._chat([{"role": "user", "content": "Previous unrelated question."},
                                  user, call, receipt, screen], max_tokens=160)
        self.assertEqual(sent[1][:3], [user, call, receipt])
        self.assertEqual(sent[2][:2], [user, call])
        self.assertEqual(sent[2][-1]["content"], screen["content"])
        self.assertNotIn(_SCREEN_OBSERVATION, sent[2][-1])
        compact_screen = json.loads(sent[2][2]["content"])["data"]["screenshot"]
        self.assertEqual(compact_screen["width"], 900)
        self.assertEqual(compact_screen["visible_text"][0], "0,0: New panel")
        self.assertEqual(answer["content"], "The new panel is open.")

    def test_newest_computer_screenshot_reaches_the_model_as_an_image(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest import mock

        from PIL import Image
        from sophon_harness.computer import COMPUTER_TOOL
        from training_suite.models.native_turn import NativeToolCall

        sent = []

        def handler(request):
            sent.append(json.loads(request.content))
            return completion(content="Page three is open.")

        with TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"PHOSPHOR_SCREENSHOT_DIR": directory}):
            first, second = Path(directory, "first.png"), Path(directory, "second.png")
            Image.new("RGB", (4, 3)).save(first)
            Image.new("RGB", (4, 3), "white").save(second)
            expected = second.read_bytes()
            look = NativeToolCall("look", "computer", {"action": "screenshot"})
            click = NativeToolCall("click", "computer", {"action": "left_click", "x": 2, "y": 1})
            messages = [
                {"role": "user", "content": "Open page three."},
                {"role": "assistant", "content": "", "tool_calls": [look.as_message_call()]},
                NativeToolResult(look, "ok", {"ok": True, "screenshot": {"path": str(first)}}).as_message(),
                {"role": "assistant", "content": "", "tool_calls": [click.as_message_call()]},
                NativeToolResult(click, "ok", {"ok": True, "screenshot": {"path": str(second)}}).as_message(),
            ]
            with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
                model.complete_turn(messages, tools=[COMPUTER_TOOL], max_new_tokens=100, cancelled=Event())
        rendered = sent[0]["messages"]
        self.assertEqual(sent[0]["tool_choice"], "auto")
        self.assertTrue(sent[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertGreater(sent[0]["max_tokens"], 100)
        images = [(index, part) for index, message in enumerate(rendered) if isinstance(message.get("content"), list)
                  for part in message["content"] if part.get("type") == "image_url"]
        self.assertEqual(len(images), 1)
        index, part = images[0]
        self.assertEqual(rendered[index - 1]["role"], "tool")
        self.assertEqual(rendered[index - 1]["tool_call_id"], "click")
        self.assertEqual(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]), expected)


def test_native_intent_uses_addressee_independently_of_the_speech_act():
    import json
    from threading import Event

    backplane = OrnithBackplane.__new__(OrnithBackplane)
    from contextvars import ContextVar
    backplane._admitted_conversation = ContextVar("test_admitted_conversation", default=None)
    responses = iter([
        {"addressee_evidence": "Alex", "addressee": "elsewhere", "invitation": "no_invitation", "evidence_kind": "other_address", "intent": "requested_words"},
        {"addressee_evidence": "Unambiguous request to the participant.", "addressee": "phosphor", "invitation": "invited", "evidence_kind": "engaged",
         "intent": "requested_words"},
        {"addressee_evidence": "Question without enough address evidence.", "addressee": "uncertain", "invitation": "uncertain", "evidence_kind": "uncertain",
         "intent": "conversation"},
        {"addressee_evidence": "Alex", "addressee": "elsewhere", "invitation": "no_invitation", "evidence_kind": "other_address",
         "adequacy": "fulfills_request"},
        {"addressee_evidence": "No evidence of new address.", "addressee": "uncertain",
         "invitation": "uncertain", "evidence_kind": "uncertain", "adequacy": "fulfills_request"},
        {"addressee_evidence": "Directly asks Phosphor to inspect.", "addressee": "phosphor",
         "invitation": "invited", "evidence_kind": "engaged", "adequacy": "fulfills_request"},
    ])

    def chat(messages, **options):
        assert "tools" not in options
        review = "adequacy" in options["response_format"]["json_schema"]["schema"]["properties"]
        assert options["chat_template_kwargs"]["enable_thinking"] is not review
        return {"content": json.dumps(next(responses))}

    backplane._chat = chat
    messages = [{"role": "system", "content": "Assess conversational intent."},
                {"role": "user", "content": json.dumps({"latest_room_speech": "Alex, please read the note."})}]
    choices = ("ignore", "repeat", "respond", "uncertain")
    assert backplane.classify_conversation(messages, choices, cancelled=Event()) == "ignore"
    assert backplane.classify_conversation(messages, choices, cancelled=Event()) == "repeat"
    assert backplane.classify_conversation(messages, choices, cancelled=Event()) == "uncertain"
    assert backplane.classify_conversation(messages, ("ignore", "accept", "retry"), cancelled=Event()) == "ignore"
    assert backplane.classify_conversation(messages, ("ignore", "accept", "retry"), cancelled=Event(),
                                            room_context=True, action_review=True) == "retry"
    assert backplane.classify_conversation(messages, ("ignore", "accept", "retry"), cancelled=Event(),
                                            room_context=True, action_review=True) == "accept"
