from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import httpx

from sophon_harness.ornith import AudioTurn, OrnithBackplane
from sophon_harness.tools import PortalTools
from sophon_harness.voice_recall import recall_for_speech


def test_recall_uses_unencoded_owner_speech_and_excludes_validation_and_other_sessions(tmp_path):
    from portal.episodic_memory import EpisodicMemoryService, MemoryCapture

    memory = EpisodicMemoryService(tmp_path, owner_session="owner", generate=None,
                                   embed=None, admit=lambda: False, start_worker=False)
    try:
        for owner, episode, text, validation in [
            ("owner", "one", "The new telescope is in the attic.", False),
            ("owner", "two", "The new telescope is outside.", True),
            ("other", "three", "The telescope is in the basement.", False),
        ]:
            capture = MemoryCapture(memory, owner, episode, live_turn=True, recorded_validation=validation,
                                    media={"has_audio_input": True})
            capture.observation({"transcript": text, "speech_addressee": "SELF"})
        assert recall_for_speech(memory, "owner", "Where is the telescope?") == [
            {"event_id": 1, "quote": "The new telescope is in the attic."}]
        assert recall_for_speech(memory, "owner", "What did I say?") == []
        assert recall_for_speech(memory, "owner", "How do birds fly?") == []
        memory.clear("other")
        assert recall_for_speech(memory, "other", "Where is the telescope?") == []
    finally:
        memory.close()


def test_first_request_keeps_audio_and_invokes_only_an_admitted_read(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE", "native")
    monkeypatch.setenv("PHOSPHOR_SPECULATIVE_REPLY_ADMISSION", "stream-private-evidence")
    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "phosphor")
    token = tmp_path / "token"
    token.write_text("x" * 32)
    token.chmod(0o600)
    committed = Event()
    calls = []
    definitions = [{"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {}, "additionalProperties": False}}}
        for name in ("get_current_time", "tool_search", "shell")]

    def portal(request):
        if request.url.path == "/api/tools":
            return httpx.Response(200, json={"tools": definitions})
        if request.url.path == "/api/harness/memory/context":
            assert request.method == "POST" and not request.url.query
            return httpx.Response(200, json={"evidence": [{"event_id": 4, "quote": "We meet at noon."}]})
        assert committed.is_set()
        calls.append(request.url.path)
        return httpx.Response(200, json={"result": {"time": "2026-01-14T11:40:00-08:00"}})

    reference = SimpleNamespace(recognize=lambda *_: "What time is it right now?", close=lambda: None)
    history = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": ""}]
    with PortalTools("http://127.0.0.1", token, transport=httpx.MockTransport(portal)) as tools:
        with OrnithBackplane("http://127.0.0.1", "phosphor", reference=reference) as model:
            chat = Mock(return_value={"content": "It is eleven forty.", "tool_calls": []})
            monkeypatch.setattr(model, "_chat", chat)
            for allowed in (False, True):
                cancel = Event()
                media = AudioTurn(bytes(3200))

                def commit():
                    if allowed:
                        committed.set()
                    return allowed

                media.first_context = lambda text: tools.first_reply_context(
                    text, media=media, definitions=definitions, memory=True, cancelled=cancel,
                    commit=commit, observe=None)
                model.complete_direct_acoustic_turn(history, media, definitions, 1, 256, cancel)
                parts = chat.call_args.args[0][-1]["content"]
                assert parts[0]["type"] == "input_audio"
                assert "We meet at noon." in parts[2]["text"]
                assert ("11:40:00" in parts[2]["text"]) is allowed
                assert chat.call_args.kwargs["tool_choice"] == "auto"
                assert calls == (["/api/tools/get_current_time/call"] if allowed else [])
            cancel.set()
            assert media.first_context("What time is it?") == {}
            assert len(calls) == 1


def test_unavailable_and_ambiguous_reads_abstain():
    from sophon_harness.read_policy import select_read

    assert select_read("What time is it?", set()) is None
    assert select_read("", {"get_current_time"}) is None
    assert select_read("Describe an old clock.", {"get_current_time"}) is None
    assert select_read("What time is it right now?", {"get_current_time"}) == "get_current_time"
    assert select_read("How much RAM does this machine have?", {"get_system_snapshot"}) == "get_system_snapshot"


def test_duplicate_native_read_reuses_only_its_own_complete_receipt(tmp_path):
    from training_suite.models.native_turn import NativeToolCall

    token = tmp_path / "token"
    token.write_text("x" * 32)
    token.chmod(0o600)
    definitions = [{"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {}}}} for name in ("get_current_time", "tool_search")]
    requests = []

    def portal(request):
        if request.url.path == "/api/tools":
            return httpx.Response(200, json={"tools": definitions})
        requests.append(request.url.path)
        return httpx.Response(200, json={"result": {"time": "2026-01-14T11:40:00-08:00",
                                                      "utc_offset": "-0800"}})

    def run(messages, *, media, dispatch, cancelled, **options):
        media.first_context("What time is it right now?")
        for call_id in ("one", "two"):
            yield dispatch(NativeToolCall(call_id, "get_current_time", {}), cancelled)

    runtime = SimpleNamespace(backplane=object(), run_committed_turn=run)
    with PortalTools("http://127.0.0.1", token, transport=httpx.MockTransport(portal)) as tools:
        tools.current_resources = lambda: ({}, {}, None, {})
        results = list(tools.run_committed_turn(
            runtime, [{"role": "user", "content": ""}], media=AudioTurn(bytes(3200)),
            automatic_context=True, cancelled=Event(), await_commit=lambda: True))
    assert [result.call.id for result in results] == ["one", "two"]
    assert results[0].data["utc_offset"] == "-0800"
    assert requests == ["/api/tools/get_current_time/call"] * 2
