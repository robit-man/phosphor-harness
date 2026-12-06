import json
from threading import Event

import httpx

from sophon_harness.grounded_tasks import CLOCK, GroundedTask
from sophon_harness.learned_skills import FOLLOW_LINK, FOLLOW_LINK_SCHEMA
from sophon_harness.ornith import AudioTurn, OrnithBackplane
from training_suite.sophon_runtime import NativeTurnRuntime, NativeToolResult


CLOCK_SCHEMA = {"type": "function", "function": {"name": CLOCK, "parameters": {"type": "object"}}}


def _completion(*, content=None, tool=None, arguments=None, identifier=None):
    calls = [] if tool is None else [{"id": identifier, "type": "function", "function": {
        "name": tool, "arguments": json.dumps(arguments),
    }}]
    return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": content, "tool_calls": calls,
    }}]})


def _run(request, handler, dispatch, *, committed=None):
    media = AudioTurn(b"", user_text=request, grounded_task=GroundedTask())
    with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(handler)) as model:
        runtime = NativeTurnRuntime(model)
        return list(runtime.run_committed_turn([{"role": "user", "content": ""}], media=media,
                                             tools=[FOLLOW_LINK_SCHEMA, CLOCK_SCHEMA], dispatch=dispatch,
                                             cancelled=Event(), speak=False, max_tool_rounds=6,
                                             await_commit=committed))


def test_suppresses_early_final_and_verifies_two_identical_labels_plus_clock():
    requests = []
    dispatched = []

    def handler(http):
        payload = json.loads(http.content)
        requests.append(payload)
        index = len(requests)
        if index == 1:
            return _completion(content='{"links":["Continue","Continue"],"clock":"month","clock_first":false,"covers_request":true}')
        if index == 2:
            return _completion(content="The page is already open.")
        if index == 5:
            assert payload["tools"] == [CLOCK_SCHEMA] and payload["tool_choice"] == "required"
            return _completion(tool=CLOCK, arguments={}, identifier="clock")
        return _completion(tool=FOLLOW_LINK, arguments={"label": "Continue"}, identifier=str(index))

    def dispatch(call, _cancel):
        dispatched.append(call)
        if call.name == CLOCK:
            return NativeToolResult(call, "ok", {"date": "2026-07-01"})
        title = "Middle Page" if len(dispatched) == 1 else "Actual Destination"
        return NativeToolResult(call, "ok", {"verified_hops": [{"title": title, "url": "https://example.test"}]})

    events = _run("Follow Continue twice, then read the month from the device clock.", handler, dispatch)
    assert [call.name for call in dispatched] == [FOLLOW_LINK, FOLLOW_LINK, CLOCK]
    assert "rejected before execution" in requests[2]["messages"][0]["content"]
    assert [event.text for event in events if getattr(event, "text", "")] == [
        "The page title is Actual Destination. The current month is July."
    ]


def test_ambiguous_observation_stops_clicking_and_asks_for_the_visible_label():
    requests = []

    def handler(http):
        requests.append(json.loads(http.content))
        if len(requests) == 1:
            return _completion(content='{"links":["Flights"],"clock":"none","clock_first":false,"covers_request":true}')
        return _completion(tool=FOLLOW_LINK, arguments={"label": "Flights"}, identifier="find")

    def dispatch(call, _cancel):
        return NativeToolResult(call, "error", {"error": "skill_link_unconfirmed",
                                               "observed_link_labels": ["Flight status", "Departures"]})

    events = _run("Follow Flights and read the title.", handler, dispatch)
    assert len(requests) == 2
    assert "Flight status, Departures. Which one did you mean?" in events[-1].text


def test_draft_cannot_execute_a_planned_tool_before_commit():
    def handler(http):
        if "response_format" in json.loads(http.content):
            return _completion(content='{"links":["Tickets"],"clock":"none","clock_first":false,"covers_request":true}')
        return _completion(tool=FOLLOW_LINK, arguments={"label": "Tickets"}, identifier="planned")

    def uncommitted(*_):
        raise AssertionError("a rejected turn must not dispatch its plan")

    assert _run("Follow Tickets and report the title.", handler, uncommitted, committed=lambda: False) == []


def test_unquoted_link_plan_cannot_adopt_a_fabricated_label():
    task = GroundedTask()
    task.adopt({"links": ["Danger"], "clock": "none", "clock_first": False, "covers_request": True},
               "Follow Tickets", {FOLLOW_LINK})
    assert not task.links


def test_partial_grounded_plan_yields_to_general_native_tool_generation():
    requests = []

    def handler(http):
        payload = json.loads(http.content)
        requests.append(payload)
        if len(requests) == 1:
            return _completion(content='{"links":[],"clock":"time","clock_first":false,"covers_request":false}')
        assert payload["tool_choice"] == "auto"
        return _completion(content="I can address both parts.")

    def unexpected_dispatch(*_args):
        raise AssertionError("no tool was generated")

    events = _run("Check the time and explain how tides work.", handler, unexpected_dispatch)
    assert len(requests) == 2
    assert events[-1].text == "I can address both parts."


def test_replans_from_browser_evidence_without_repeating_an_earlier_effect():
    requests = []
    dispatched = []

    def handler(http):
        requests.append(json.loads(http.content))
        index = len(requests)
        if index == 1:
            return _completion(content='{"links":["Tickets","open Ferry"],"clock":"none","clock_first":false,"covers_request":true}')
        if index == 4:
            assert "browser verified these initial labels" in requests[-1]["messages"][0]["content"]
            return _completion(content='{"links":["Tickets","Ferry"],"clock":"none","clock_first":false,"covers_request":true}')
        label = {2: "Tickets", 3: "open Ferry", 5: "Ferry"}[index]
        return _completion(tool=FOLLOW_LINK, arguments={"label": label}, identifier=str(index))

    def dispatch(call, _cancel):
        label = call.arguments["label"]
        dispatched.append(label)
        if label == "open Ferry":
            return NativeToolResult(call, "error", {"error": "skill_link_unconfirmed", "matching_links": 0,
                                                   "observed_link_labels": ["Ferry", "Bookings"]})
        title = "Harbor Tickets" if label == "Tickets" else "Island Service"
        return NativeToolResult(call, "ok", {"verified_hops": [{"title": title, "url": "https://example.test"}]})

    events = _run("Follow Tickets, then open Ferry and say the destination title.", handler, dispatch)
    assert dispatched == ["Tickets", "open Ferry", "Ferry"]
    assert events[-1].text == "The page title is Island Service."


def test_failed_browser_generation_leaves_independent_clock_step_runnable():
    requests = []

    def handler(http):
        requests.append(json.loads(http.content))
        index = len(requests)
        if index == 1:
            return _completion(content='{"links":["Harbor"],"clock":"month","clock_first":false,"covers_request":true}')
        if index < 4:
            return _completion(content="A claim without a tool call.")
        return _completion(tool=CLOCK, arguments={}, identifier="clock")

    def dispatch(call, _cancel):
        assert call.name == CLOCK
        return NativeToolResult(call, "ok", {"date": "2026-07-01"})

    events = _run("Open Harbor, then tell me the month from your clock.", handler, dispatch)
    assert 'with these grounded arguments: {"label": "Harbor"}' in requests[2]["messages"][0]["content"]
    assert events[-1].text == "I couldn't verify the requested link Harbor. The current month is July."


def test_parallel_duplicate_native_calls_only_advance_one_ordered_step():
    requests = []
    dispatched = []

    def handler(http):
        requests.append(json.loads(http.content))
        index = len(requests)
        if index == 1:
            return _completion(content='{"links":["Continue","Continue"],"clock":"none","clock_first":false,"covers_request":true}')
        reply = _completion(tool=FOLLOW_LINK, arguments={"label": "Continue"}, identifier=f"next-{index}")
        if index == 2:
            body = reply.json()
            tool_calls = body["choices"][0]["message"]["tool_calls"]
            tool_calls.append({**tool_calls[0], "id": "duplicate-next"})
            return httpx.Response(200, json=body)
        return reply

    def dispatch(call, _cancel):
        dispatched.append(call.id)
        return NativeToolResult(call, "ok", {"verified_hops": [
            {"title": f"Stage {len(dispatched)}", "url": f"https://example.test/{len(dispatched)}"}
        ]})

    events = _run("Follow Continue twice and say the title.", handler, dispatch)
    assert dispatched == ["next-2", "next-3"]
    assert events[-1].text == "The page title is Stage 2."


def test_repair_retains_later_requested_links_omitted_from_revised_plan():
    request = "In the browser window, open Gallery, then Tickets."
    task = GroundedTask()
    task.adopt({"links": ["browser window", "Gallery", "Tickets"], "clock": "none", "clock_first": False, "covers_request": True},
               request, {FOLLOW_LINK})
    progress = task.progress(())
    task.repair_links({"links": ["Gallery"], "clock": "none", "clock_first": False, "covers_request": True},
                      progress, ("Gallery",), request)
    assert task.progress(()).links == ("Gallery", "Tickets")
