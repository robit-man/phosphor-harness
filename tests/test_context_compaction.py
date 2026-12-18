import json
from pathlib import Path

import httpx

from sophon_harness.context_compaction import CHECKPOINT, compact_active_turn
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
