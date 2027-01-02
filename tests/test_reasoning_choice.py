import json

import pytest

from sophon_harness.reasoning import LEVELS, read_reasoning, write_reasoning


def test_auto_is_the_default_and_survives_a_damaged_file(tmp_path):
    assert read_reasoning(tmp_path) == "auto"
    (tmp_path / "state").mkdir()
    (tmp_path / "state/reasoning.json").write_text("{not json")
    assert read_reasoning(tmp_path) == "auto"
    (tmp_path / "state/reasoning.json").write_text(json.dumps({"level": "maximum"}))
    assert read_reasoning(tmp_path) == "auto"


@pytest.mark.parametrize("level", list(LEVELS))
def test_a_chosen_level_is_read_back(tmp_path, level):
    write_reasoning(tmp_path, level)
    assert read_reasoning(tmp_path) == level


def test_an_unknown_level_is_not_saved(tmp_path):
    with pytest.raises(ValueError):
        write_reasoning(tmp_path, "maximum")
    assert not (tmp_path / "state/reasoning.json").exists()


def test_the_choice_reaches_the_server_on_speech_stop_and_auto_sends_nothing(tmp_path):
    from training_suite.sophon_live_client import _Duplex

    sent = []

    class Socket:
        async def send(self, message):
            sent.append(json.loads(message))

    async def run():
        duplex = _Duplex(Socket(), None, None, None, None, reasoning=lambda: read_reasoning(tmp_path))
        for level in ("auto", "high"):
            write_reasoning(tmp_path, level)
            choice = duplex.reasoning()
            fields = {"reasoning": choice} if choice not in (None, "auto") else {}
            await duplex.control("input.speech_stopped", through_seq=1, **fields)

    import asyncio
    asyncio.run(run())
    assert sent == [{"type": "input.speech_stopped", "through_seq": 1},
                    {"type": "input.speech_stopped", "through_seq": 1, "reasoning": "high"}]


def test_prism_reasoning_options_match_the_installed_client(tmp_path):
    from sophon_harness.prism import reasoning_options

    async def legacy_client(url, frames, boundaries, player, report, log, *, token=None, prebuffer_ms=0):
        return None

    async def current_client(url, frames, boundaries, player, report, log, *,
                             token=None, prebuffer_ms=0, reasoning=None):
        return None

    write_reasoning(tmp_path, "high")
    assert reasoning_options(tmp_path, legacy_client) == {}
    callback = reasoning_options(tmp_path, current_client)["reasoning"]
    assert callback() == "high"
    write_reasoning(tmp_path, "low")
    assert callback() == "low"


def test_prism_silero_filters_background_energy_before_requesting_the_native_floor(monkeypatch):
    from sophon_harness.learned_duplex import load_turn_policy, speech_boundaries

    monkeypatch.setenv("PHOSPHOR_TEST_MODEL_FLOOR", "prism")
    monkeypatch.setenv("PHOSPHOR_NATIVE_DUPLEX_TIMING", "1")
    policy = load_turn_policy(lambda **_: None)
    scores = iter([0.01] * 30 + [0.99] * 6)
    detector = speech_boundaries(policy, lambda **_: None, lambda _: [next(scores)], 512, start_ms=256)
    background = b"\x40\x06" * 320
    assert not any(detector.feed(seq, background) for seq in range(30))
    assert not detector.has_pending_speech
    events = [event.kind for seq in range(30, 36) for event in detector.feed(seq, background)]
    assert events == ["speech_started"]
    assert detector.remote_turn_policy is policy


def test_prism_observatory_trace_options_support_legacy_clients():
    from sophon_harness.prism import trace_options

    def legacy(*, trace_tools=False): pass
    def current(*, trace_tools=False, trace_final_text=False, observe_voice=False): pass
    def older(): pass

    assert trace_options(legacy) == {"trace_tools": True}
    assert trace_options(current) == {"trace_tools": True, "trace_final_text": True, "observe_voice": True}
    assert trace_options(older) == {}
