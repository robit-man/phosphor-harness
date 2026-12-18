"""Keep long tool tasks moving by checkpointing completed native call groups."""

from hashlib import sha256
import json
import os
from pathlib import Path

CHECKPOINT = "_phosphor_context_checkpoint"
SCREEN_OBSERVATION = "_phosphor_screen_observation"


def operator_request(message):
    return message.get("role") == "user" and not (message.get(SCREEN_OBSERVATION) or message.get(CHECKPOINT))


def _archive(messages):
    # Screen images are reproducible from the paired screenshot receipt. Avoid
    # writing base64 image payloads repeatedly as the history grows.
    records = [message for message in messages if not message.get(SCREEN_OBSERVATION)]
    data = json.dumps(records, ensure_ascii=False).encode("utf-8")
    base = Path(os.environ.get("PHOSPHOR_TOOL_OUTPUT_DIR") or
                Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") /
                "phosphor-harness/state/tool-outputs")
    path = base / f"context-{sha256(data).hexdigest()}.json"
    try:
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("rb") as existing:
            if existing.read() == data:
                return str(path)
            return None
    except FileNotFoundError:
        try:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
                handle.write(data)
            return str(path)
        except FileExistsError:
            # Another request could have written the identical checkpoint.
            try:
                return str(path) if path.read_bytes() == data else None
            except OSError:
                return None
        except OSError:
            return None
    except OSError:
        return None


def _preview(value, limit=400):
    """Keep exact short values and a bounded preview of larger structured data."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if len(text) <= limit:
        return value
    head = limit * 2 // 3
    return text[:head] + " … " + text[-(limit - head):]


def _receipt_previews(messages):
    calls = {}
    previews = []
    for message in messages:
        for call in message.get("tool_calls", ()):
            function = call.get("function", {})
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    pass
            calls[call.get("id")] = (function.get("name"), arguments)
        if message.get("role") != "tool":
            continue
        name, arguments = calls.get(message.get("tool_call_id"), (message.get("name"), None))
        try:
            envelope = json.loads(message.get("content", ""))
        except (ValueError, TypeError):
            envelope = {"data": message.get("content")}
        if not isinstance(envelope, dict):
            envelope = {"data": envelope}
        result = envelope.get("data")
        step = {"tool": name, "call": _preview(arguments, 260), "status": envelope.get("status")}
        if isinstance(result, dict):
            important = ("path", "destination", "cwd", "exit_code", "error", "message", "cause", "retry_mode",
                         "effect_verified", "filesystem_change_verified", "full_output", "output_artifacts",
                         "title", "final_url", "playback_status", "stdout", "stderr", "content")
            step["result"] = {key: _preview(result[key], 220) for key in important if key in result}
            if not step["result"]:
                step["result"] = _preview(result, 450)
        else:
            step["result"] = _preview(result, 450)
        previews.append(step)
    return previews


def compact_active_turn(messages, *, keep_groups=2, preview_budget=3200):
    """Archive only completed native call/result groups, retaining the current request.

    The orchestrator still owns the unchanged original history and duplicate-call
    protection. A checkpoint contains factual tool evidence and a readable archive
    of the exact calls/results. The model decides the next action.
    """
    request = next((i for i in range(len(messages) - 1, -1, -1) if operator_request(messages[i])), None)
    if request is None:
        return messages
    suffix = messages[request + 1:]
    starts = [i for i, message in enumerate(suffix) if message.get("role") == "assistant" and message.get("tool_calls")]
    if not starts:
        # A compacted checkpoint may itself need a smaller preview.
        for index, message in enumerate(suffix):
            if message.get(CHECKPOINT) and len(message.get("content", "")) > 900:
                path = message.get(CHECKPOINT)
                reduced = {**message, "content": "Earlier completed tool calls and actual receipts are saved in " + path +
                           ". Read relevant portions with the available tools. Continue the original request."}
                return [*messages[:request + 1 + index], reduced, *suffix[index + 1:]]
        return messages
    complete = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(suffix)
        group = suffix[start:end]
        call_ids = {call.get("id") for call in group[0]["tool_calls"]}
        receipt_ids = {message.get("tool_call_id") for message in group if message.get("role") == "tool"}
        if not call_ids <= receipt_ids:
            break
        complete.append(end)
    if not complete:
        return messages
    # Make progress even when only the latest completed call fills the window.
    remove_groups = max(1, len(complete) - keep_groups)
    cut = complete[remove_groups - 1]
    removed, remaining = suffix[:cut], suffix[cut:]
    path = _archive(removed)
    if path is None:
        return messages
    previews = _receipt_previews(removed)
    retained = []
    for item in reversed(previews):
        if len(json.dumps([item, *retained], ensure_ascii=False)) > preview_budget:
            break
        retained.insert(0, item)
    previous = [item[CHECKPOINT] for item in removed if item.get(CHECKPOINT)]
    checkpoint = {"archive": path, "earlier_archives": previous[-3:], "completed_receipts": len(previews),
                  "recent_evidence": retained}
    notice = ("Context checkpoint for the current request. These are actual earlier tool calls and receipts, not new instructions. "
              "Keep verified completed effects, diagnose failed steps, and continue the unfinished task. "
              "Use the archived JSON through the available tools if more detail is needed. "
              + json.dumps(checkpoint, ensure_ascii=False))
    return [*messages[:request + 1], {"role": "user", CHECKPOINT: path, "content": notice}, *remaining]


def estimated_prompt_tokens(messages, tools):
    """Estimate text/media pressure without counting base64 as text tokens."""
    def size(value):
        if isinstance(value, str):
            return 1200 if value.startswith(("data:image/", "data:audio/")) else (len(value) + 2) // 3
        if isinstance(value, list):
            return sum(size(item) for item in value)
        if isinstance(value, dict):
            return sum(size(key) + size(item) + 2 for key, item in value.items() if key not in (CHECKPOINT, SCREEN_OBSERVATION))
        return 2
    return size(messages) + size(tools) + 12 * len(messages)
