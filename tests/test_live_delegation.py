"""Exercise native speech, commit, delegation and receipt chaining together."""

import json
from threading import Event
from types import SimpleNamespace

import httpx
import pytest

from sophon_harness import preferences
from sophon_harness.ornith import AudioTurn, OrnithBackplane
from sophon_harness.tools import PortalTools
from training_suite.sophon_runtime import NativeTurnRuntime


def test_system_message_tracks_installed_profile_and_resets(tmp_path, monkeypatch):
    profile = tmp_path / "custom profile.json"
    profile.write_text(json.dumps({"system_prompt": "Give concise answers."}))
    (tmp_path / "service.env").write_text(f'profile="{profile}"\n')
    default = preferences.installed_system_message(tmp_path)
    assert default == preferences.voice_profile(tmp_path, json.loads(profile.read_text()), native=True)["system_prompt"]
    calls = []
    monkeypatch.setattr(preferences, "systemctl", lambda *args: calls.append(args))
    preferences.save_preferences(tmp_path, {"volume": 50, "system_prompt": "Use plain language.\nSpeak calmly."})
    assert preferences.voice_profile(tmp_path, {}, native=False)["system_prompt"] == "Use plain language.\nSpeak calmly."
    with pytest.raises(ValueError):
        preferences.save_preferences(tmp_path, {"system_prompt": " "})
    preferences.save_preferences(tmp_path, {"system_prompt": None})
    assert preferences.read_preferences(tmp_path) == {"volume": 50}
    assert calls == [("try-restart", "phosphor.service")] * 2


def schema(name):
    return {"type": "function", "function": {"name": name, "description": name,
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}


def response(text, name=None, arguments=None):
    message = {"role": "assistant", "content": text}
    if name:
        message["tool_calls"] = [{"id": name, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments or {})}}]
    return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls" if name else "stop",
                                                "message": message}]})


@pytest.mark.parametrize("commit", [False, True])
def test_delegated_tool_dispatch_and_delivery(tmp_path, monkeypatch, commit):
    from scripts import context_size

    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE", "native")
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_REPLY_ADMISSION", "stream-private-direct")
    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "phosphor")
    monkeypatch.setenv("PHOSPHOR_TOOL_SCHEMA_BUDGET", "2048")
    monkeypatch.setenv("PHOSPHOR_CONTEXT_TOKENS", "4096")
    monkeypatch.setattr(context_size, "memory_sample", lambda *_: SimpleNamespace(
        available=8192 * context_size.MIB, swap_free=2048 * context_size.MIB,
    ))
    token = tmp_path / "portal.token"
    token.write_text("t" * 40)
    token.chmod(0o600)
    definitions = [schema(name) for name in ("shell", "tool_search", "get_system_snapshot", "web_fetch")]
    calls, supplied, spoken, reviewed = [], [], [], []
    approved = Event()
    routed = Event()

    def portal(request):
        if request.url.path == "/api/tools":
            return httpx.Response(200, json={"tools": definitions})
        if request.url.path == "/api/harness/resources":
            return httpx.Response(200, json={"resources": {}, "families": {
                "system": ["get_system_snapshot"], "web": ["web_fetch"], "other": ["missing"]}})
        assert approved.is_set()
        calls.append(request.url.path)
        return httpx.Response(200, json={"result": {"uptime": "two hours"}})

    def model(request):
        body = json.loads(request.content)
        review = body.get("response_format", {}).get("json_schema", {})
        if review.get("name") == "live_recognized_address":
            return response('{"decision":"addressed","evidence_kind":"","quote":""}')
        if review.get("name") == "live_public_delivery":
            if "addressed" in review["schema"]["properties"]["decision"]["enum"]:
                return response('{"decision":"addressed"}')
            reviewed.append(json.loads(body["messages"][-1]["content"]))
            return response('{"decision":"speak"}')
        supplied.append([row["function"]["name"] for row in body.get("tools", [])])
        if len(supplied) == 1:
            delegate = next(t["function"] for t in body["tools"] if t["function"]["name"] == "delegate")
            assert "other" not in delegate["parameters"]["properties"]["family"]["enum"]
            call = {"index": 0, "id": "delegate", "function": {"name": "delegate",
                    "arguments": json.dumps({"task": "Check system uptime.", "family": "system", "acknowledgment": "I'll check."})}}
            chunk = {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
            return httpx.Response(200, text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n")
        if len(supplied) == 2:
            assert approved.is_set()
            assert "get_system_snapshot" in supplied[-1] and "web_fetch" not in supplied[-1]
            return response("", "get_system_snapshot")
        assert "two hours" in json.dumps(body["messages"])
        return response("It has been running for two hours.")

    class Speech:
        def frames(self, text, language, *, cancelled):
            if not spoken:
                assert routed.wait(2)
            spoken.append(text)
            yield bytes(960)

        def continuing_frames(self, _text, final_text, language, *, cancelled):
            while not final_text.done():
                if cancelled.wait(.01):
                    return
            yield from self.frames(final_text.result(), language, cancelled=cancelled)

    def release():
        if commit:
            approved.set()
        return commit

    reference = SimpleNamespace(recognize=lambda *_: "How long has the computer been running?", close=lambda: None)
    with PortalTools("http://127.0.0.1:18214", token, transport=httpx.MockTransport(portal)) as tools:
        with OrnithBackplane("http://127.0.0.1:18215", "phosphor", transport=httpx.MockTransport(model),
                             reference=reference) as backplane:
            backplane.live_system_message = preferences.LIVE_SYSTEM_MESSAGE
            monkeypatch.setattr(backplane, "review_completed_task", lambda *args, **kwargs: "accept_verified")
            runtime = NativeTurnRuntime(backplane, Speech())
            def observe(**event):
                if event["event"] == "tool_dispatch_end" and event["name"] == "delegate":
                    routed.set()
            list(tools.run_committed_turn(runtime, [{"role": "system", "content": backplane.live_system_message},
                                                    {"role": "user", "content": ""}],
                                          media=AudioTurn(bytes(3200)), cancelled=Event(), await_commit=release,
                                          tool_observer=observe))
    assert "delegate" in supplied[0] and "web_fetch" not in supplied[0]
    assert len(supplied) == (3 if commit else 1)
    assert calls == (["/api/tools/get_system_snapshot/call"] if commit else [])
    assert spoken == (["I'll check.", "It has been running for two hours."] if commit else [])
    assert reviewed[0]["proposed_speech"] == "I'll check."
    assert len(reviewed) == (3 if commit else 1)


def test_recognized_route_reflects_available_host_and_swap_capacity(monkeypatch):
    from scripts import context_size

    monkeypatch.setenv("PHOSPHOR_CONTEXT_TOKENS", "4096")
    samples = iter([(8192, 2048), (8192, 0), (2200, 2048)])

    def sample(*_args):
        available, swap_free = next(samples)
        return SimpleNamespace(available=available * context_size.MIB, swap_free=swap_free * context_size.MIB)

    monkeypatch.setattr(context_size, "memory_sample", sample)
    with OrnithBackplane("http://127.0.0.1", "phosphor", reference=SimpleNamespace(close=lambda: None)) as backplane:
        media = AudioTurn(bytes(3200))
        assert not backplane.prefer_recognized_live_turn(media)
        assert backplane.prefer_recognized_live_turn(media)
        backplane.context_window = None
        assert backplane.prefer_recognized_live_turn(media)
        media.image = {"type": "image_url"}
        assert not backplane.prefer_recognized_live_turn(media)


def test_empty_reference_checks_native_audio_before_speech(monkeypatch):
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE", "native")
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_REPLY_ADMISSION", "stream-private-evidence")
    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "phosphor")
    reference = SimpleNamespace(recognize=lambda *_: "", close=lambda: None)
    requests = []

    def model(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return response("That sounds lovely.")
        return response("<speech_transcript>We visited the coast.</speech_transcript>"
                        "<audio_observation>Clear speech.</audio_observation>")

    with OrnithBackplane("http://127.0.0.1", "phosphor", reference=reference,
                         transport=httpx.MockTransport(model)) as backplane:
        backplane.live_system_message = "Keep the conversation informal."
        media = AudioTurn(bytes(3200))
        history = [{"role": "system", "content": backplane.live_system_message}, {"role": "user", "content": ""}]
        turn = backplane.complete_direct_acoustic_turn(history, media, [], 1, 160, Event())
    assert turn.text == "That sounds lovely."
    assert len(requests) == 2
    assert backplane.live_system_message in requests[0]["messages"][0]["content"]
    assert [part["type"] for part in requests[0]["messages"][-1]["content"]] == ["input_audio"]
    assert media.reference_transcript == "We visited the coast."


def test_opening_only_prepares_complete_spoken_text():
    def prefix(raw):
        return OrnithBackplane._opening_prefix({"function": {"name": "shell", "arguments": raw}})

    assert prefix('{"acknowledgment":"Checking now') == ""
    assert prefix('{"acknowledgment":"Checking now.","command":"') == "Checking now. "
    assert prefix('{"command":"read private payload"}') == ""
    assert prefix('{"acknowledgment":123}') == ""


@pytest.mark.parametrize("tool", [True, False])
def test_live_first_sentence_can_stream_while_tool_openings_wait_for_validation(monkeypatch, tool):
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE", "native")
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_REPLY_ADMISSION", "stream-private-evidence")
    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "phosphor")
    draft_started = Event()

    def recognize(*_):
        assert draft_started.wait(timeout=2)
        return "What is the weather like?"

    reference = SimpleNamespace(recognize=recognize, close=lambda: None)
    approved, prepared = [], []
    first = "The clouds have been gathering all morning."
    answer = first + " It may rain later."

    def generate(prompt, *, content_callback, **options):
        assert [part["type"] for part in prompt[-1]["content"]] == ["input_audio"]
        if tool:
            content_callback("I'll check the local forecast.", tool_opening=True)
            assert not approved
            draft_started.set()
            return response("", "web_search", {"acknowledgment": "I'll check the local forecast."}).json()["choices"][0]["message"]
        content_callback(first + " ")
        assert not approved
        draft_started.set()
        return {"content": answer, "tool_calls": []}

    with OrnithBackplane("http://127.0.0.1", "phosphor", reference=reference) as model:
        model.live_system_message = "Speak directly."
        monkeypatch.setattr(model, "_chat", generate)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        turn = model.complete_direct_acoustic_turn(history, AudioTurn(bytes(3200)), [schema("web_search")],
                                                   1, 160, Event(), on_speech_prefix=prepared.append,
                                                   on_speech_approved=lambda: approved.append(True))
    if tool:
        assert turn.calls[0].name == "web_search" and not approved
    else:
        assert turn.text == answer and prepared == [first] and approved == [True]


def test_live_public_reviews_have_separate_bounded_uncached_requests(monkeypatch):
    from training_suite.sophon_public_delivery import public_address_prompt

    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "phosphor")
    requests = []

    def review(request):
        payload = json.loads(request.content)
        requests.append((payload["id_slot"], payload["cache_prompt"], request.extensions["timeout"]))
        return response('{"decision":"quiet","evidence_kind":"narration","quote":"Room speech"}')

    with OrnithBackplane("http://127.0.0.1", "phosphor", transport=httpx.MockTransport(review)) as model:
        messages = public_address_prompt([], 0, "Room speech")
        decision = model.review_live_address(messages, media=AudioTurn(bytes(3200)), heard="Room speech",
                                             cancelled=Event())
        audio_decision = model.review_live_address(messages, media=AudioTurn(bytes(3200)), heard="",
                                                   cancelled=Event())
        cancelled = Event()
        cancelled.set()
        assert model.review_live_address(messages, media=AudioTurn(bytes(3200)), heard="",
                                         cancelled=cancelled) is None
    assert decision == audio_decision == "quiet"
    assert [(slot, cached, timeout["connect"], timeout["read"]) for slot, cached, timeout in requests] == [
        (1, False, 5, 15), (1, False, 5, 25),
    ]


@pytest.mark.parametrize(("heard", "verdict", "kind", "quote", "expected"), [
    ("Could you set a reminder?", "addressed", "", "", "addressed"),
    ("Are you still with me?", "conversation", "", "", "conversation"),
    ("Morgan, could you reopen the window?", "elsewhere", "other_address", "Morgan, could you", "elsewhere"),
    ("Could you reopen the window?", "elsewhere", "other_address", "Morgan, could you", "conversation"),
    ("I wonder what time it is.", "quiet", "self_talk", "I wonder what time it is", "quiet"),
    ("Did you get my last question?", "quiet", "", "", "conversation"),
    ("How do I reset it?", "quiet", "narration", "I went to the store", "conversation"),
    ("Would you read this aloud? First, check the label.", "repeat", "", "", "repeat"),
    ("Is anyone there?", None, "", "", None),
])
def test_recognized_address_is_decided_once_from_the_recognized_words(monkeypatch, heard, verdict, kind, quote, expected):
    from training_suite.sophon_public_delivery import public_address_prompt

    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "phosphor")
    requests = []
    room_speech = ["I can put it away later."]
    media = AudioTurn(bytes(3200))
    last_addressed = "Can you describe your status?"

    def review(request):
        payload = json.loads(request.content)
        requests.append(payload)
        evidence = json.loads(payload["messages"][-1]["content"])
        assert evidence["latest_speech"] == heard
        assert evidence["recent_unaddressed_room_speech"] == room_speech
        assert evidence["recent_addressed_input"] == last_addressed
        assert request.extensions["timeout"]["read"] == 15
        assert payload["id_slot"] == 1 and not payload["cache_prompt"]
        assert payload["max_tokens"] <= 72
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        assert "reasoning_budget_tokens" not in payload
        if verdict is None:
            raise httpx.ReadTimeout("address review timed out", request=request)
        return response(json.dumps({"decision": verdict, "evidence_kind": kind, "quote": quote}))

    with OrnithBackplane("http://127.0.0.1", "phosphor", transport=httpx.MockTransport(review)) as model:
        prompt = public_address_prompt([], 0, heard, room_speech, last_addressed=last_addressed)
        assert model.review_live_address(prompt, media=media, heard=heard, cancelled=Event()) == expected
    assert media.live_address_decision == expected
    assert len(requests) == 1


def test_empty_reference_and_quiet_audio_review_skip_redecoding(monkeypatch):
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE", "native")
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_REPLY_ADMISSION", "stream-private-evidence")
    reference = SimpleNamespace(recognize=lambda *_: "", close=lambda: None)
    media = AudioTurn(bytes(3200), live_address_decision="quiet")

    with OrnithBackplane("http://127.0.0.1", "phosphor", reference=reference) as model:
        model.live_system_message = "Speak directly."
        monkeypatch.setattr(model, "_chat", lambda *_args, **_options: {"content": "A private draft."})
        monkeypatch.setattr(model, "_recognize", lambda *_args, **_options: pytest.fail("Redecoded quiet audio"))
        prompt = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        turn = model.complete_direct_acoustic_turn(prompt, media, [], 1, 160, Event())
    assert turn.disposition == "ignored"


def test_native_preview_prepares_speech_without_starting_independent_recognition(monkeypatch):
    from training_suite.sophon_runtime import ACOUSTIC_PREVIEW

    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE", "native")
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_REPLY_ADMISSION", "stream-private-evidence")
    first = "That sounds like a good afternoon."
    prepared = []

    def recognize(*_):
        pytest.fail("Only the final acoustic span starts independent recognition")

    def generate(_prompt, *, content_callback, **_options):
        content_callback(first + " ")
        return {"content": first, "tool_calls": []}

    reference = SimpleNamespace(recognize=recognize, close=lambda: None)
    preview = ACOUSTIC_PREVIEW.set((object(), True))
    try:
        with OrnithBackplane("http://127.0.0.1", "phosphor", reference=reference) as model:
            model.live_system_message = "Speak directly."
            monkeypatch.setattr(model, "_chat", generate)
            history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
            media = AudioTurn(bytes(3200))
            turn = model.complete_direct_acoustic_turn(
                history, media, [], 1, 160, Event(), on_speech_prefix=prepared.append,
                on_speech_approved=lambda: pytest.fail("A preview must not approve public speech"),
            )
    finally:
        ACOUSTIC_PREVIEW.reset(preview)
    assert turn is None and media.reference_recognition is None
    assert prepared == [first]


@pytest.mark.parametrize("heard", ["", "Tell me about the river."])
def test_hardware_echo_needs_acoustic_evidence_after_empty_recognition(monkeypatch, heard):
    from sophon_harness.ornith import NoIntelligibleSpeech

    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE", "native")
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_REPLY_ADMISSION", "stream-private-evidence")
    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "phosphor")
    reference = SimpleNamespace(recognize=lambda *_: "", close=lambda: None)
    requests = []

    def model(request):
        requests.append(json.loads(request.content))
        return response("It flows toward the coast.")

    with OrnithBackplane("http://127.0.0.1", "phosphor", reference=reference,
                         transport=httpx.MockTransport(model)) as backplane:
        backplane.live_system_message = "Speak directly."
        media = AudioTurn(bytes(3200), hardware_reference=True)
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]

        def recognize(pcm, *, retry_empty):
            assert pcm == media.pcm and retry_empty
            if not heard:
                raise NoIntelligibleSpeech()
            return {"speech_transcript": heard}

        monkeypatch.setattr(backplane, "_recognize", recognize)
        turn = backplane.complete_direct_acoustic_turn(history, media, [], 1, 160, Event())
    if heard:
        assert len(requests) == 1
        assert media.user_text == heard and turn.text == "It flows toward the coast."
    else:
        assert len(requests) == 1 and turn.disposition == "ignored" and not turn.calls and not turn.text


def test_unusable_native_proposal_retries_with_the_same_tools_and_recognition(monkeypatch):
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE", "native")
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_REPLY_ADMISSION", "stream-private-evidence")
    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "phosphor")
    heard = "What is the local time?"
    reference = SimpleNamespace(recognize=lambda *_: heard, close=lambda: None)
    requests = []

    def model(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return response("", "unavailable_tool")
        return response("", "get_current_time", {"acknowledgment": "I'll check the local clock."})

    with OrnithBackplane("http://127.0.0.1", "phosphor", reference=reference,
                         transport=httpx.MockTransport(model)) as backplane:
        backplane.live_system_message = "Speak directly."
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        media = AudioTurn(bytes(3200))
        turn = backplane.complete_direct_acoustic_turn(history, media, [schema("get_current_time")], 1, 160, Event())
    assert len(requests) == 2
    assert requests[0]["tools"] == requests[1]["tools"]
    assert requests[1]["messages"][-1]["content"] == heard
    assert turn.text == "I'll check the local clock."
    assert turn.calls[0].name == "get_current_time" and turn.calls[0].arguments == {}


def test_admitted_recovery_uses_the_single_recognized_turn_and_normal_tools(monkeypatch):
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE", "native")
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_REPLY_ADMISSION", "stream-private-evidence")
    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "phosphor")
    heard = "Is the local clock available?"
    requests = []
    timeouts = []

    def model(request):
        requests.append(json.loads(request.content))
        timeouts.append(request.extensions["timeout"])
        return response("I will check the clock.", "get_current_time")

    with OrnithBackplane("http://127.0.0.1", "phosphor", transport=httpx.MockTransport(model)) as backplane:
        backplane.live_system_message = "Speak directly."
        history = [{"role": "system", "content": "Speak directly."}, {"role": "user", "content": ""}]
        turn = backplane.complete_admitted_live_text(history, heard, [schema("get_current_time")], 1, 160, Event())
    assert len(requests) == 1
    assert requests[0]["messages"][-1] == {"role": "user", "content": heard}
    assert [item["function"]["name"] for item in requests[0]["tools"]] == ["get_current_time"]
    assert not requests[0]["cache_prompt"]
    assert timeouts[0]["connect"] == 5 and timeouts[0]["read"] == 30
    assert turn.calls[0].name == "get_current_time"


def test_recovery_keeps_compact_talker_without_graph_capture(monkeypatch):
    from sophon_harness import talker

    loaded = []
    class Core:
        pass

    monkeypatch.setattr(talker, "compact_native_talker", lambda core: loaded.append(core))
    talker.enable_single_session_graphs(SimpleNamespace(Core=Core), None, capture=False)
    core = Core()
    assert loaded == [core]
    assert not hasattr(core, "adg") and not hasattr(core, "hg")
