"""Discover and call the adapter's authoritative tool definitions."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from threading import Event
import time
from urllib.parse import quote, urlsplit

import httpx

from .news import NEWS_TOOL, get_headlines
from .portal_server import read_token

CORE_TOOLS = (
    "tool_search", "get_current_time", "get_user_location", "get_system_snapshot", "safe_math_eval",
    "memory_write", "memory_read", "memory_search", "get_news_headlines", "web_search", "web_fetch",
)
VOICE_TOOL_ROUNDS = 6
# These operations can change or inspect an operator's environment outside the
# conversation. The user reviews the exact call outside model-generated speech.
REVIEW_TOOLS = frozenset({
    "background_task", "bluetooth_io", "browser_interact", "camera_qr",
    "capture_view", "computer_use", "file_deliver", "gui_interact", "mcp_call",
    "mcp_connections", "mcp_resource", "native_ui", "network_io",
    "request_camera_view", "serial_io", "shell", "subagent_delegate",
    "subagent_forget", "terminal_session", "workspace_file",
})
REPEATABLE_READS = frozenset({
    "get_current_time", "get_system_snapshot", "get_user_location", "get_portal_capabilities",
    "safe_math_eval", "memory_read", "memory_search", "document_search", "session_search",
    "tool_search", "web_search", "web_fetch", "get_news_headlines", "peripheral_inventory",
})
MAX_RESPONSE = 24 * 1024 * 1024
MAX_RECEIPT = 12_000
APPROVAL_TTL = 300
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}\Z")


def current_turn(messages, audio_index):
    user_index = audio_index if audio_index is not None else next(
        (index for index in range(len(messages) - 1, -1, -1) if messages[index].get("role") == "user"), -1,
    )
    return messages[user_index + 1:]


def active_tools(definitions, messages, audio_index):
    """Retain exact typed schemas revealed during the current committed turn."""
    chosen = set(CORE_TOOLS)
    for message in current_turn(messages, audio_index):
        if message.get("role") != "tool":
            continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, ValueError):
            continue
        if not isinstance(envelope, dict):
            continue
        data = envelope.get("data")
        if isinstance(data, dict):
            if message.get("name") == "tool_search" and data.get("allowlisted_only") is True:
                chosen.update(name for name in data.get("available_tools", []) if isinstance(name, str))
            if envelope.get("status") == "error" and data.get("retry_mode") == "change_capability":
                chosen.update(name for name in data.get("alternative_tools", []) if isinstance(name, str))
    return [item for item in definitions if item["function"]["name"] in chosen]


_ID = re.compile(r"[a-f0-9]{24}\Z")


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class ReviewQueue:
    """Bind a one-shot local approval to the exact normalized tool request."""

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)

    def _write(self, path: Path, value: dict) -> None:
        with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as output:
            output.write(_json(value) + "\n")
            filename = output.name
        os.replace(filename, path)

    def _proposal(self, identifier: str) -> tuple[Path, dict]:
        if not _ID.fullmatch(identifier):
            raise ValueError("invalid review ID")
        path = self.directory / f"{identifier}.json"
        value = json.loads(path.read_text())
        if time.time() - value["created"] > APPROVAL_TTL:
            raise ValueError("this tool proposal expired")
        return path, value

    def approve(self, identifier: str) -> dict:
        _, record = self._proposal(identifier)
        self._write(self.directory / f"{identifier}.approved", record)
        return record

    def pending(self) -> list[dict]:
        results = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                _, record = self._proposal(path.stem)
            except (FileNotFoundError, ValueError):
                continue
            results.append(record)
        return results

    def check(self, session: str, name: str, arguments: dict) -> dict | None:
        identity = {"session": session, "tool": name, "arguments": arguments}
        identifier = hashlib.sha256(_json(identity).encode()).hexdigest()[:24]
        approved = self.directory / f"{identifier}.approved"
        proposal = self.directory / f"{identifier}.json"
        try:
            _, record = self._proposal(identifier)
        except (FileNotFoundError, ValueError):
            self._write(proposal, {**identity, "id": identifier, "created": time.time()})
        else:
            try:
                signed = json.loads(approved.read_text())
                if signed == record:
                    approved.unlink()
                    proposal.unlink(missing_ok=True)
                    return None
            except FileNotFoundError:
                pass
        return {"ok": False, "error": "operator_approval_required", "review_id": identifier,
                "next_action": "The person at the device can review and approve this exact call."}


def _text_receipt(value, token: str):
    if isinstance(value, str):
        return value.replace(token, "[private token]")[:MAX_RECEIPT]
    if isinstance(value, list):
        return [_text_receipt(item, token) for item in value]
    if isinstance(value, dict):
        image = value.get("encoding") == "base64" or value.get("type") in {"image", "audio"}
        return {
            key: "[binary artifact]" if (image and key == "data") or key == "blob"
            else _text_receipt(item, token)
            for key, item in value.items()
        }
    return value


class PortalTools:
    """Use the authenticated tool API, independent of its language endpoint."""

    def __init__(self, url: str, token_file: Path, reviews: ReviewQueue, *,
                 transport: httpx.BaseTransport | None = None, tool_timeout_s: float = 20):
        origin = urlsplit(url)
        if (origin.scheme != "http" or origin.hostname not in {"127.0.0.1", "::1", "localhost"}
                or origin.username or origin.password or origin.query or origin.fragment
                or origin.path not in {"", "/"}):
            raise ValueError("connect the tool API through a local address")
        self.token = read_token(token_file)
        if not 0 < tool_timeout_s <= 295:
            raise ValueError("tool_timeout_s must be between 0 and 295 seconds")
        self.tool_timeout_s = tool_timeout_s
        self.reviews = reviews
        self.session = hashlib.sha256(b"omni-voice-session\0" + self.token.encode()).hexdigest()
        self.client = httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {self.token}"},
            cookies={"omni_portal_session": self.session},
            follow_redirects=False, timeout=httpx.Timeout(tool_timeout_s, connect=min(tool_timeout_s, 5)),
            trust_env=False, transport=transport,
        )
        self._definitions = self._discover()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.client.close()

    def _request(self, method: str, path: str, **kwargs) -> dict:
        with self.client.stream(method, path, **kwargs) as response:
            response.raise_for_status()
            payload = bytearray()
            for part in response.iter_bytes():
                if len(payload) + len(part) > MAX_RESPONSE:
                    raise ValueError("tool response exceeded the byte limit")
                payload.extend(part)
        value = json.loads(payload)
        if not isinstance(value, dict):
            raise ValueError("the tool API returned an invalid response")
        return value

    def _discover(self) -> dict[str, dict]:
        result = self._request("GET", "/api/tools")
        tools = {}
        for definition in result["tools"]:
            function = definition["function"]
            name = function["name"]
            if (definition["type"] != "function" or not _NAME.fullmatch(name)
                    or name in tools or function["parameters"]["type"] != "object"):
                raise ValueError("invalid or duplicate adapter tool definition")
            tools[name] = definition
        if "tool_search" not in tools:
            raise ValueError("the tool API does not expose typed tool discovery")
        tools.setdefault("get_news_headlines", NEWS_TOOL)
        return tools

    @property
    def definitions(self) -> list[dict]:
        return list(self._definitions.values())

    def attach(self, path: Path) -> dict:
        import mimetypes

        with path.open("rb") as handle:
            media = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            return self._request("POST", "/api/harness/attachments",
                                 files={"file": (path.name, handle, media)})

    def set_location(self, location: dict | None) -> dict:
        if location is None:
            return self._request("DELETE", "/api/harness/location")
        return self._request("POST", "/api/harness/location", json=location)

    def invoke(self, name: str, arguments: dict) -> dict:
        if name not in self._definitions:
            return {"ok": False, "error": "unknown_tool"}
        if name == "get_news_headlines":
            return get_headlines(arguments)
        if name in REVIEW_TOOLS:
            pending = self.reviews.check(self.session, name, arguments)
            if pending is not None:
                return pending
        try:
            value = self._request("POST", f"/api/tools/{quote(name, safe='')}/call",
                                  json={"arguments": arguments})["result"]
            if not isinstance(value, dict):
                raise ValueError("expected an object tool receipt")
            receipt = _text_receipt(value, self.token)
            serialized = _json(receipt)
            if len(serialized) > MAX_RECEIPT:
                # Keep executor status and routing information even when output is large.
                bounded = {key: receipt[key] for key in (
                    "ok", "error", "message", "exit_code", "timed_out", "available",
                    "retryable", "disposition", "alternative_tools", "failure_scope",
                ) if key in receipt}
                bounded.update(truncated=True, receipt_preview=serialized[: MAX_RECEIPT // 3])
                return bounded
            return receipt
        except httpx.HTTPStatusError as failure:
            status = failure.response.status_code
            return {"ok": False, "error": "tool_http_error", "http_status": status,
                    "retryable": status in {429, 502, 503, 504}}
        except (httpx.ConnectError, httpx.TimeoutException):
            return {
                "ok": False, "error": "tool_transport_unavailable", "retryable": True,
                "message": "The tool portal did not return a result. The operation may already have run.",
            }
        except (httpx.HTTPError, KeyError, ValueError):
            return {"ok": False, "error": "tool_request_failed"}

    def failure_receipt(self, name: str, result: dict) -> dict | None:
        result = dict(result)
        if name == "get_user_location" and result.get("available") is False:
            result["error"] = "location_unavailable"
        if name == "shell" and (result.get("timed_out") or result.get("exit_code", 0) != 0):
            result.setdefault("error", "shell_timeout" if result.get("timed_out") else "shell_exit_nonzero")
        if result.get("ok") is not False and not result.get("error"):
            return None
        error = result.get("error")
        alternatives = result.get("alternative_tools")
        if not isinstance(alternatives, list):
            alternatives = []
        result["alternative_tools"] = [tool for tool in alternatives
                                       if isinstance(tool, str) and tool in self._definitions]
        if error == "operator_approval_required":
            mode = "needs_approval"
        elif error == "location_unavailable":
            mode = "needs_location"
        elif result["alternative_tools"] and result.get("disposition") == "change_capability":
            mode = "change_capability"
        elif name in REPEATABLE_READS and result.get("retryable") is True:
            mode = "repeat_read_once"
        elif error == "ToolInputError" or (name == "shell" and error == "shell_exit_nonzero"
                                           and result.get("intent") in {"inspect", "verify"}):
            mode = "correct_arguments"
        else:
            mode = "report_failure"
        result["retry_mode"] = mode
        return result

    def dispatch(self, call, cancelled: Event):
        from training_suite.sophon_runtime import NativeToolResult

        if cancelled.is_set():
            return NativeToolResult(call, "cancelled", None)
        result = self.invoke(call.name, call.arguments)
        failure = self.failure_receipt(call.name, result)
        return NativeToolResult(call, "error", failure) if failure else NativeToolResult(call, "ok", result)

    def run_committed_turn(self, runtime, messages, **options):
        options.setdefault("tool_timeout_s", self.tool_timeout_s + 2)
        yield from runtime.run_committed_turn(
            messages, tools=self.definitions, dispatch=self.dispatch, **options,
        )
