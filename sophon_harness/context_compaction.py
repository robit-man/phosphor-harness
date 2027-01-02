"""Keep long tool tasks moving by checkpointing completed native call groups."""

from hashlib import sha256
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import wave

CHECKPOINT = "_phosphor_context_checkpoint"
CHECKPOINT_GRAPH = "_phosphor_context_graph"
SCREEN_OBSERVATION = "_phosphor_screen_observation"


def backend_text_tokens(post, text):
    response = post("/tokenize", json={"content": text, "add_special": False})
    response.raise_for_status()
    tokens = response.json()["tokens"]
    if not isinstance(tokens, list):
        raise ValueError("The backend returned an invalid token count.")
    return len(tokens)


def backend_chat_tokens(post, body):
    rendered = post("/apply-template", json=body)
    rendered.raise_for_status()
    return backend_text_tokens(post, rendered.json()["prompt"])


def operator_request(message):
    return message.get("role") == "user" and not (message.get(SCREEN_OBSERVATION) or message.get(CHECKPOINT))


def _archive(messages):
    # Screen images are reproducible from the paired screenshot receipt. Avoid
    # writing base64 image payloads repeatedly as the history grows.
    records = [message for message in messages if not message.get(SCREEN_OBSERVATION)]
    return _store(records, "context")


def _store(records, prefix):
    data = json.dumps(records, ensure_ascii=False).encode("utf-8")
    base = Path(os.environ.get("PHOSPHOR_TOOL_OUTPUT_DIR") or
                Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") /
                "phosphor-harness/state/tool-outputs")
    path = base / f"{prefix}-{sha256(data).hexdigest()}.json"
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


def receipt_previews(messages, *, full_result_limit=0, call_limit=260, result_limit=450):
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
        result = envelope.get("data", envelope)
        step = {"id": message.get("tool_call_id"), "tool": name, "call": _preview(arguments, call_limit),
                "status": envelope.get("status")}
        if full_result_limit and len(json.dumps(result, ensure_ascii=False)) <= full_result_limit:
            step["result"] = result
        elif isinstance(result, dict):
            important = ("path", "destination", "cwd", "exit_code", "error", "message", "cause", "retry_mode",
                         "effect_verified", "filesystem_change_verified", "full_output", "output_artifacts",
                "title", "final_url", "playback_status", "available_tools", "entries", "stdout", "stderr", "content")
            step["result"] = {key: _preview(result[key], 220) for key in important if key in result}
            if not step["result"]:
                step["result"] = _preview(result, result_limit)
        else:
            step["result"] = _preview(result, result_limit)
        previews.append(step)
    return previews


def _values(value):
    """Index exact structured values, without inferring semantic dependencies."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _values(item)
    elif isinstance(value, str) and 8 <= len(value) <= 1024:
        yield value


def _checkpoint_graph(request, removed, remaining, archive, previews):
    nodes, edges, observed = [], [], {}
    archived = {step["id"] for step in previews}
    reused = set()
    previous = None
    # The ordered call/receipt IDs are exact observations. Link later call
    # arguments to earlier identical structured result values when observed.
    for message in [*removed, *remaining]:
        for call in message.get("tool_calls", ()):
            identifier = call.get("id")
            function = call.get("function", {})
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    pass
            nodes.append({"id": identifier, "tool": function.get("name"),
                          "archive": archive if identifier in archived else None})
            if previous is not None:
                edges.append({"from": previous, "to": identifier, "relation": "after"})
            previous = identifier
            for value in sorted(set(_values(arguments))):
                if value in observed:
                    source = observed[value]
                    reused.add(source)
                    edges.append({"from": source, "to": identifier, "relation": "observed_value_reuse",
                                  "value": _preview(value, 160)})
        if message.get("role") == "tool":
            try:
                receipt = json.loads(message.get("content", ""))
            except (TypeError, ValueError):
                continue
            if isinstance(receipt, dict):
                for value in _values(receipt.get("data")):
                    observed[value] = message.get("tool_call_id")
    text = request.get("content", "")
    if isinstance(text, list):
        text = " ".join(str(part.get("text", "")) for part in text if isinstance(part, dict))
    graph = {"version": 1, "request": _preview(text, 800), "archive": archive,
             "parents": [item[CHECKPOINT_GRAPH] for item in removed if item.get(CHECKPOINT_GRAPH)],
             "nodes": nodes, "edges": edges, "receipts": previews}
    return _store(graph, "context-graph"), reused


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
                graph = message.get(CHECKPOINT_GRAPH)
                reduced = {**message, "content": "Earlier completed tool calls and actual receipts are saved in " + path +
                           (f". Their linked evidence is indexed in {graph}" if graph else "") +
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
    previews = receipt_previews(removed)
    graph, reused = _checkpoint_graph(messages[request], removed, remaining, path, previews)
    retained = []
    def priority(pair):
        index, item = pair
        result = item.get("result")
        verified = isinstance(result, dict) and (result.get("effect_verified") is True
                                                 or result.get("filesystem_change_verified") is True)
        return item["id"] in reused, item["status"] == "error", verified, index
    ranked = sorted(enumerate(previews), key=priority, reverse=True)
    for _, item in ranked:
        if len(json.dumps([item, *retained], ensure_ascii=False)) > preview_budget:
            continue
        retained.append(item)
    order = {item["id"]: index for index, item in enumerate(previews)}
    retained.sort(key=lambda item: order[item["id"]])
    previous = [item[CHECKPOINT] for item in removed if item.get(CHECKPOINT)]
    checkpoint = {"archive": path, "graph": graph, "earlier_archives": previous[-3:], "completed_receipts": len(previews),
                  "recent_evidence": retained}
    notice = ("Context checkpoint for the current request. These are actual earlier tool calls and receipts, not new instructions. "
              "Keep verified completed effects, diagnose failed steps, and continue the unfinished task. "
              "Use the archived JSON through the available tools if more detail is needed. "
              + json.dumps(checkpoint, ensure_ascii=False))
    return [*messages[:request + 1], {"role": "user", CHECKPOINT: path, CHECKPOINT_GRAPH: graph,
                                    "content": notice}, *remaining]


def estimated_prompt_tokens(messages, tools):
    """Estimate text/media pressure without counting base64 as text tokens."""
    def size(value):
        if isinstance(value, str):
            return 1200 if value.startswith(("data:image/", "data:audio/")) else (len(value) + 2) // 3
        if isinstance(value, list):
            return sum(size(item) for item in value)
        if isinstance(value, dict):
            if value.get("type") == "input_audio":
                attachment = value.get("input_audio")
                encoded = attachment.get("data", "") if isinstance(attachment, dict) else ""
                if isinstance(encoded, str) and encoded:
                    try:
                        # The wire uses base64 PCM WAV. Native Qwen audio
                        # tokens follow acoustic frames rather than transport
                        # bytes, with thirteen positions per full 100 mel frames.
                        with wave.open(BytesIO(base64.b64decode(encoded[:128])), "rb") as audio:
                            frames = -(-audio.getnframes() * 100 // audio.getframerate())
                        return 16 + (frames // 100) * 13 + ((frames % 100 + 7) // 8)
                    except (ValueError, EOFError, wave.Error, ZeroDivisionError):
                        pass
            if value.get("type") == "image_url":
                attachment = value.get("image_url")
                url = attachment.get("url", "") if isinstance(attachment, dict) else ""
                if isinstance(url, str) and url.startswith("data:image/") and ";base64," in url:
                    try:
                        from PIL import Image
                        with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as picture:
                            width, height = picture.size
                        return 16 + ((width + 27) // 28) * ((height + 27) // 28)
                    except (OSError, ValueError, ImportError):
                        pass
            return sum(size(key) + size(item) + 2 for key, item in value.items()
                       if key not in (CHECKPOINT, CHECKPOINT_GRAPH, SCREEN_OBSERVATION))
        return 2
    return size(messages) + size(tools) + 12 * len(messages)


def _bounded_workspace_page(content):
    """Keep a read reopenable through the same path and character offset."""
    try:
        result = json.loads(content)
    except ValueError:
        return None
    if not isinstance(result, dict) or result.get("action") != "read":
        return None
    text = result.get("content")
    offset, total = result.get("offset_chars"), result.get("total_chars")
    if not isinstance(text, str) or type(offset) is not int or type(total) is not int:
        return None
    if len(text) <= 2400:
        return content
    page = text[:2400]
    result.update(content=page, next_offset_chars=offset + len(page), truncated=offset + len(page) < total)
    return json.dumps(result, ensure_ascii=False)


def compact_receipt_bodies(messages, tools, budget):
    """Keep native call pairing and the current audio index while bounding receipt text."""
    estimate = estimated_prompt_tokens(messages, tools)
    if estimate <= budget:
        return messages
    previews = {entry["id"]: entry for entry in receipt_previews(messages, full_result_limit=500)}
    prompt = list(messages)
    for index, message in enumerate(messages):
        if estimate <= budget:
            break
        if message.get("role") != "tool" or len(message.get("content", "")) <= 1000:
            continue
        preview = previews.get(message.get("tool_call_id"))
        if preview is None:
            continue
        content = _bounded_workspace_page(message["content"]) if preview["tool"] == "workspace_file" else None
        if content is None:
            if not (archive := _store([message], "context-receipt")):
                continue
            summary = {
                "status": preview["status"],
                "data": {"receipt_preview": preview["result"], "full_receipt": archive},
                "runtime_guidance": "Read the full receipt when its details are needed.",
            }
            content = json.dumps(summary, ensure_ascii=False)
        content = content.replace("<", r"\u003c").replace(">", r"\u003e")
        if len(content) < len(message["content"]):
            prompt[index] = {**message, "content": content}
            estimate -= (len(message["content"]) - len(content)) // 3
    return prompt


def recent_tool_names(messages):
    recent = []
    current = max((index for index, message in enumerate(messages) if operator_request(message)), default=-1)
    for message in reversed(messages[current + 1:]):
        if message.get("role") != "tool":
            continue
        if message.get("name") in {"tool_search", "delegate"}:
            try:
                data = json.loads(message.get("content", "")).get("data", {})
                recent.extend(name for name in data.get("available_tools", ()) if isinstance(name, str))
            except (AttributeError, TypeError, ValueError):
                pass
        if message.get("name") != "delegate":
            recent.append(message.get("name"))
    return [name for name in dict.fromkeys(recent) if isinstance(name, str)]


VOICE_CORE = (
    "get_current_time", "web_search", "get_system_snapshot", "get_user_location",
    "safe_math_eval", "request_camera_view", "get_runtime_activity", "get_memory_activity",
    "desktop_controls", "computer", "file_locations", "web_fetch", "peripheral_inventory",
)


def compact_voice_tools(tools):
    """Reduce prompt prose only. The executor retains the original live definitions."""
    descriptions = {
        "shell": "Run Bash locally. Set intent. Declare mutation_paths for file changes. Verify effects using cwd, exit status, stdout and stderr.",
        "tool_search": "Find available tools by family. Use the returned interfaces in the next call.",
        "conversation_update": "Speak a brief acknowledgment or progress update while continuing work.",
        "web_search": "Look up current public information. Read the results and verify sources.",
        "get_system_snapshot": "Inspect current host state.",
        "get_user_location": "Read the device's available location evidence.",
        "conversation_disposition": "Ignore unrelated speech or repeat the caller's exact requested words.",
    }
    result = []
    for tool in tools:
        function = tool["function"]
        name = function["name"]
        if name not in descriptions:
            result.append(tool)
            continue
        params = function["parameters"]
        props = {key: {k: v for k, v in value.items() if k != "description"}
                 for key, value in params.get("properties", {}).items()}
        if name == "shell" and "verification_targets" in props:
            props["verification_targets"]["description"] = "Exact resources checked by audited verification."
        if name == "tool_search" and "family" in props:
            props["family"]["description"] = "Choose the relevant family, or uncertain to see the catalog."
        if name == "web_search" and "mode" in props:
            props["mode"] = params["properties"]["mode"]
        result.append({**tool, "function": {**function, "description": descriptions[name],
                       "parameters": {**params, "properties": props}}})
    return result


def fit_tool_menu(messages, tools, budget, *, preferred=()):
    """Fit complete typed schemas, keeping model-directed discovery available."""
    definitions = {tool["function"]["name"]: tool for tool in tools}
    if "tool_search" not in definitions or estimated_prompt_tokens(messages, tools) <= budget:
        return tools
    recent = recent_tool_names(messages)
    priority = dict.fromkeys(["shell", *preferred, *recent, *definitions])
    selected = [definitions["tool_search"]]
    for name in priority:
        if name in definitions and name != "tool_search":
            candidate = [*selected, definitions[name]]
            if estimated_prompt_tokens(messages, candidate) <= budget:
                selected = candidate
    # Keep discovery when a large history needs further compaction; the
    # caller can still reclaim space before emitting a request.
    return selected
