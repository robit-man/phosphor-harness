import json
from pathlib import Path

import httpx

from sophon_harness.context_compaction import (
    CHECKPOINT, CHECKPOINT_GRAPH, compact_active_turn, compact_receipt_bodies, fit_tool_menu,
)
from sophon_harness.ornith import OrnithBackplane


def task_history(groups):
    messages = [{"role": "system", "content": "Use tools and verify results."},
                {"role": "user", "content": "Inspect each report and continue the remaining checks."}]
    for index in range(groups):
        identifier = f"call-{index}"
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function",
              "function": {"name": "shell", "arguments": json.dumps({"command": f"check report-{index}"})}}]},
            {"role": "tool", "name": "shell", "tool_call_id": identifier, "content": json.dumps({"status": "ok",
              "data": {"exit_code": 0, "stdout": f"verified report-{index}\n" + "details " * 1000}})},
        ])
    return messages


def test_compacts_completed_native_rounds_and_retains_exact_receipts(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOSPHOR_TOOL_OUTPUT_DIR", str(tmp_path))
    original = task_history(10)
    compact = compact_active_turn(original)
    assert compact[:2] == original[:2]
    assert compact[-4:] == original[-4:]
    checkpoint = compact[2]
    assert checkpoint[CHECKPOINT]
    assert json.loads(Path(checkpoint[CHECKPOINT]).read_text()) == original[2:-4]
    assert "report-7" in checkpoint["content"]
    graph = json.loads(Path(checkpoint[CHECKPOINT_GRAPH]).read_text())
    assert graph["archive"] == checkpoint[CHECKPOINT]
    assert graph["nodes"][0]["id"] == "call-0"
    assert any(edge["relation"] == "after" for edge in graph["edges"])
    assert len(original) == 22
    assert compact_active_turn(compact)[-2:] == original[-2:]


def test_context_rejection_compacts_active_task_and_keeps_generating(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOSPHOR_TOOL_OUTPUT_DIR", str(tmp_path))
    calls = []

    def response(request):
        payload = json.loads(request.content)
        messages = payload["messages"]
        calls.append(messages)
        if len(request.content) > 25000:
            return httpx.Response(400, json={"error": {"message": "request (15000 tokens) exceeds the available context size (8192 tokens), try increasing it"}})
        assert messages[1]["content"] == "Inspect each report and continue the remaining checks."
        assert all(CHECKPOINT not in message for message in messages)
        tool_ids = {call["id"] for item in messages for call in item.get("tool_calls", ())}
        assert all(item["tool_call_id"] in tool_ids for item in messages if item["role"] == "tool")
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Continue checking the remaining reports."}}]})

    with OrnithBackplane("http://127.0.0.1", "ornith", transport=httpx.MockTransport(response)) as model:
        model.context_window = None
        answer = model._chat(task_history(12), max_tokens=256)
        assert answer["content"].startswith("Continue")
        assert len(calls) > 1
        # On the following tool round the complete original history remains
        # available; proactively compact against the actual allocated context.
        model.context_window = 8192
        answer = model._chat(task_history(16), max_tokens=256)
        assert answer["content"].startswith("Continue")
        assert list(tmp_path.glob("context-*.json"))


def test_receipt_compaction_keeps_raw_portal_results_and_file_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOSPHOR_TOOL_OUTPUT_DIR", str(tmp_path))
    inventory = {
        "action": "list", "path": "/workspace",
        "entries": [{"name": "report.txt"}] * 400,
    }
    file_page = {
        "action": "read", "path": "/workspace/report.txt", "content": "observed record\n" * 600,
        "offset_chars": 120, "next_offset_chars": 9720, "total_chars": 9720,
        "truncated": False, "sha256": "a" * 64,
    }
    messages = []
    for index, result in enumerate((inventory, file_page)):
        call_id = f"file-{index}"
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "function": {
                "name": "workspace_file", "arguments": {"action": result["action"], "path": result["path"]},
            }}]},
            {"role": "tool", "tool_name": "workspace_file", "tool_call_id": call_id,
             "content": json.dumps(result)},
        ])

    compacted = compact_receipt_bodies(messages, [], 1400)
    overview = json.loads(compacted[1]["content"])["data"]
    assert overview["receipt_preview"]["path"] == "/workspace"
    assert "report.txt" in overview["receipt_preview"]["entries"]
    assert json.loads(Path(overview["full_receipt"]).read_text()) == messages[1:2]
    bounded = json.loads(compacted[3]["content"])
    assert bounded == {**file_page, "content": file_page["content"][:2400],
                       "next_offset_chars": 2520, "truncated": True}
    assert compacted[3]["tool_call_id"] == "file-1"
    assert json.loads(messages[3]["content"]) == file_page
    assert list(tmp_path.iterdir()) == [Path(overview["full_receipt"])]


def test_small_context_preserves_discovery_and_model_selected_tool():
    def tool(name, chars):
        return {"type": "function", "function": {"name": name, "description": "x" * chars,
                "parameters": {"type": "object", "properties": {}}}}
    tools = [tool("shell", 100), tool("tool_search", 120), tool("selected", 300)] + [
        tool(f"other_{i}", 2500) for i in range(10)]
    history = [{"role": "user", "content": "Complete a task."},
               {"role": "tool", "name": "tool_search", "content": json.dumps({"data": {"available_tools": ["selected"]}})}]
    fitted = fit_tool_menu(history, tools, 2800)
    names = [tool["function"]["name"] for tool in fitted]
    assert {"shell", "tool_search", "selected"} <= set(names)
    assert len(fitted) < len(tools)
    assert all(item in tools for item in fitted)


def test_checkpoint_graph_links_observed_values_reused_by_later_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOSPHOR_TOOL_OUTPUT_DIR", str(tmp_path))
    history = task_history(4)
    path = "/tmp/observed-report.json"
    history[3]["content"] = json.dumps({"status": "ok", "data": {"path": path}})
    history[8]["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": path})
    compact = compact_active_turn(history)
    graph = json.loads(Path(compact[2][CHECKPOINT_GRAPH]).read_text())
    assert any(edge["relation"] == "observed_value_reuse" and edge["from"] == "call-0"
               and edge["to"] == "call-3" for edge in graph["edges"])
    assert path in compact[2]["content"]


def test_oversized_tool_menu_is_budgeted_before_chat(monkeypatch):
    requests = []
    tools = [{"type": "function", "function": {"name": name, "description": "details " * size,
             "parameters": {"type": "object", "properties": {}}}}
             for name, size in [("tool_search", 20), ("shell", 20), ("large", 2500), ("larger", 2500)]]

    def response(request):
        payload = json.loads(request.content)
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": json.dumps(payload)})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [0] * (len(payload["content"]) // 3)})
        requests.append(payload)
        assert len(json.dumps(payload)) < 10000
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": "Ready."}}]})

    with OrnithBackplane("http://127.0.0.1:9000", "phosphor", transport=httpx.MockTransport(response)) as model:
        model.context_window = 4096
        result = model._chat([{"role": "system", "content": "Use available tools."},
                              {"role": "user", "content": "Inspect the local state."}], max_tokens=768, tools=tools)
    assert result["content"] == "Ready."
    assert len(requests) == 1
    assert {t["function"]["name"] for t in requests[0]["tools"]} == {"shell", "tool_search"}
    assert "tool_search to discover" in requests[0]["messages"][0]["content"]
