import json
from threading import Event
import time

import httpx
import pytest

from sophon_harness.dmn import DefaultModeNetwork, INTERVAL, curiosity, memory_sources


SOURCES = [
    {"id": "a", "knowledge": "The greenhouse sensor is near the east vent."},
    {"id": "b", "knowledge": "Air moving past the east vent cools the greenhouse."},
]


def reflection(ids=("a", "b"), **updates):
    return {
        "reflection": "Vent airflow can bias the greenhouse sensor.",
        "association": "The greenhouse sensor and east vent share a local temperature gradient.",
        "source_ids": list(ids),
        "assessment": "Two retained observations suggest a relationship.",
        "progress_estimate": .6,
        "challenges": [{
            "objective": "Understand greenhouse temperature readings",
            "milestone": "Separate local airflow from overall cooling",
            "question": "What could separate vent cooling from greenhouse sensor placement?",
            "criteria": "Name a control location and explain the expected difference.",
            "difficulty": .5, "source_ids": list(ids),
        }],
    } | updates


def test_curiosity_penalizes_recurrence_and_separates_the_signals():
    old = "Vent airflow affects greenhouse sensor readings."
    original = curiosity(old, [old], [])
    revised = curiosity("Greenhouse sensor readings reflect recent airflow.", [old], [old])
    novel = curiosity("Condensation changes the radiative balance after dusk.", [old], [old])
    assert original["reward"] == 0
    assert 0 < revised["reward"] < novel["reward"] <= 1
    assert revised["value_variance"] > 0
    assert revised["perplexity_bonus"] < novel["perplexity_bonus"]


def test_archive_goal_and_recall_survive_restart(tmp_path):
    clock = [100.]
    dmn = DefaultModeNetwork(tmp_path / "dmn.json", clock=lambda: clock[0], wall_time=lambda: 1234 + clock[0])
    first = dmn.begin(SOURCES)
    assert dmn.status()["trigger"] == "idle"
    dmn.complete(first, reflection())
    assert dmn.begin(SOURCES) is None
    assert dmn.state["review"]["progress_estimate"] is None
    active = dmn.state["goals"][0]
    assert active["goal_tree"][2]["parent"] == active["goal_tree"][1]["id"]
    assert active["goal_tree"][1]["parent"] == active["goal_tree"][0]["id"]

    dmn.foreground()
    assert dmn.status()["mode"] == "reactive"
    dmn.request()
    clock[0] += INTERVAL
    second = dmn.begin(SOURCES)
    assert second["active_goal"]["id"] == active["id"]
    assert dmn.status()["trigger"] == "operator"
    dmn.complete(second, reflection(reflection="A stationary control could distinguish microclimate effects."))
    assert len(dmn.state["goals"]) == 1
    assert dmn.state["goals"][0]["progress_estimate"] == .6
    assert dmn.state["archive"][1]["parent_id"] == dmn.state["archive"][0]["id"]
    restored = DefaultModeNetwork(dmn.path)
    assert restored.status()["cycles"] == 2
    assert restored.state["review"]["progress_estimate"] == .6
    recalled = [{"fact_id": "other"}, {"fact_id": "a"}, {"fact_id": "b"}]
    query = "greenhouse sensor near east vent"
    assert restored.rank_recalled_facts(query, recalled) == recalled[1:] + recalled[:1]
    assert restored.rank_recalled_facts(query, recalled[:2]) == recalled[:2]
    assert restored.rank_recalled_facts("train timetable", recalled) == recalled
    packet = restored.begin(SOURCES[:1])
    assert packet["archive"] == []
    assert packet["active_goal"] is None


def test_unknown_sources_and_nonfinite_progress_never_publish_state(tmp_path):
    dmn = DefaultModeNetwork(tmp_path / "dmn.json")
    packet = dmn.begin(SOURCES)
    with pytest.raises(ValueError, match="unknown memory facts"):
        dmn.complete(packet, reflection(("forged",)))
    with pytest.raises(ValueError, match="estimate"):
        dmn.complete(packet, reflection(progress_estimate=float("nan")))
    assert not dmn.path.exists()
    assert dmn.status()["cycles"] == 0


def test_source_facts_require_explicit_evidence():
    fact = {"fact_id": "a", "subject": "Sensor", "predicate": "location", "object": "greenhouse",
            "epistemic_status": "explicit", "authority": "user_statement", "support": [{"event_id": 1}]}
    assert memory_sources([fact, fact | {"support": []}, fact | {"authority": "assistant_generated"}]) == [
        {"id": "a", "knowledge": "Sensor location greenhouse"},
    ]


def test_owner_memory_worker_consolidates_reflects_and_yields(monkeypatch, tmp_path):
    from qwen_omni_adapters import idle_power
    from sophon_harness import dmn, dreaming

    state = tmp_path / "state"
    state.mkdir()
    (state / "voice.ready").touch()
    (state / "voice-activity.json").write_text(json.dumps({"phase": "listening", "since": 0}))
    monkeypatch.delenv("EGG_BATTERY_STATE", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(idle_power, "DEFAULT_BATTERY_STATE", tmp_path / "unused-battery")
    monkeypatch.setattr(dreaming, "power_facts", lambda: {"available": True, "external": True, "percentage": 100})
    monkeypatch.setattr(dmn, "INTERVAL", 0)
    finished = Event()
    second_started = Event()
    interrupted = Event()
    seen = []

    def publish(_root, event, *, detail=None):
        if event["event"] == "memory_dmn_finished" and event["status"] == "ok":
            finished.set()
        if event["event"] == "memory_dmn_finished" and event["status"] == "interrupted":
            interrupted.set()

    async def request(request):
        import asyncio

        payload = json.loads(request.content)
        packet = json.loads(payload["messages"][1]["content"])
        kind = payload["response_format"]["json_schema"]["name"]
        if kind == "episodic_memory_encoding":
            source = packet["current"]
            response = {"summary": "", "summary_support": [], "entities": [], "facts": [{
                "subject": "Greenhouse sensor", "predicate": "observed", "object": source["text"],
                "relation_type": "semantic", "epistemic_status": "explicit", "supersedes": [],
                "support": [{"quote": source["text"], "event_id": source["event_id"]}],
            }]}
        else:
            seen.append(packet)
            if len(seen) > 1:
                second_started.set()
                await asyncio.sleep(10)
            response = reflection(tuple(row["id"] for row in packet["sources"]))
        delta = json.dumps({"choices": [{"delta": {"content": json.dumps(response)}}]})
        return httpx.Response(200, text=f"data: {delta}\n\ndata: [DONE]\n\n")

    def tokenize(request):
        payload = json.loads(request.content)
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "\n".join(row["content"] for row in payload["messages"])})
        assert request.url.path == "/tokenize"
        return httpx.Response(200, json={"tokens": [0] * (len(payload["content"].encode()) // 4)})

    client = httpx.AsyncClient
    tokenizer = httpx.Client
    monkeypatch.setattr(dreaming, "publish_runtime_event", publish)
    monkeypatch.setattr(dreaming.httpx, "Client", lambda **kwargs: tokenizer(
        transport=httpx.MockTransport(tokenize), **kwargs))
    monkeypatch.setattr(dreaming.httpx, "AsyncClient", lambda **kwargs: client(
        transport=httpx.MockTransport(request), **kwargs))
    monkeypatch.setattr(dreaming, "update_from_facts", lambda *args: None)
    memory = dreaming.create_local_memory(tmp_path, state, "http://model.test", 8192, "owner")
    try:
        def capture(owner, text):
            return memory.capture(owner, generation=memory.generation(owner), episode=owner, key=text,
                                  modality="text", authority="user_statement", actor="user", text=text)

        capture("guest", "UNLEASHED: guest-only memory")
        capture("owner", "UNLEASHED: The greenhouse sensor is near the east vent.")
        assert finished.wait(6), memory.snapshot("owner")
        assert memory.dmn_status()["cycles"] == 1
        assert memory.dmn_status()["trigger"] == "operator"
        assert len(seen[0]["sources"]) == 1
        assert "guest" not in seen[0]["sources"][0]["knowledge"]
        assert second_started.wait(5)
        (state / "voice-activity.json").write_text(json.dumps({"phase": "speaking", "since": time.monotonic()}))
        memory.cancel_encoding()
        assert interrupted.wait(3)
        assert memory.dmn_status()["mode"] == "reactive"
        assert memory.dmn_status()["cycles"] == 1
        assert not (state / "dreaming.active").exists()
        owner = memory.snapshot("owner")["device"]
        assert owner["facts"] == 1
    finally:
        memory.close()
