"""Discover and call the adapter's authoritative tool definitions."""

from __future__ import annotations

import base64
from datetime import date
import hashlib
import json
import time
from pathlib import Path
import re
from shlex import join as shell_join
from threading import Event, RLock
from urllib.parse import quote, urlsplit
from uuid import uuid4

import httpx

from .bluetooth import BLUETOOTH_SCAN_TOOL, bluetooth_observation
from .desktop_controls import DESKTOP_CONTROL_TOOL, desktop_control
from .file_locations import FILE_LOCATIONS_TOOL, file_locations
from .learned_skills import BrowserLearningTurn, FOLLOW_LINK, FOLLOW_LINK_SCHEMA, SkillStore, follow_link
from .speak_thinking import SPEAK_THINKING_TOOL, TOOL_NAME as THINKING_TOOL
from .news import NEWS_TOOL, get_headlines
from .portal_server import read_token
from .regex_tools import REGEX_BUILD_TOOL, REGEX_EXAMPLE_TOOL, REGEX_FIELDS_TOOL, build_regex, infer_workspace_field_regex, read_regex_example
from .wifi import WIFI_SCAN_TOOL, wifi_observation
from .computer import COMPUTER_TOOL, display_available, run_computer
from .workspace_zip import MAX_MEMBERS
from .acoustic_history import recognition_text, with_recognition_text
from .resources import available_catalog, filter_discovery, host_resources, resource_context

TURN_AUDIO_OBSERVATION = "observe_turn_audio"

def delegation_tool(groups):
    """Let the first acoustic decode choose a family without loading its schemas."""
    return {"type": "function", "function": {
        "name": "delegate",
        "description": ("Hand off work needing current facts, memory, device observations or actions. "
                        "Speak a brief acknowledgment first. Give the goal and select the most relevant family."),
        "parameters": {"type": "object", "properties": {
            "task": {"type": "string", "minLength": 1, "maxLength": 1024},
            "family": {"type": "string", "enum": [*sorted(groups), "uncertain"],
                       "description": "Use desktop for an installed app, named browser, or current window. "
                                      "Use web for page lookup and the managed Chromium tab."},
        }, "required": ["task", "family"], "additionalProperties": False},
    }}


def tool_families(names, families):
    """Project the current inventory, including harness-local interfaces."""
    groups = {key: [name for name in members if name in names] for key, members in families.items()}
    for group, members in {
        "web": ("get_news_headlines",), "desktop": ("computer", "desktop_controls"),
        "peripherals": ("scan_wifi_networks", "scan_bluetooth_devices"),
        "memory": ("get_memory_activity", "get_identity_context", "recall_perception", "recall_learned_memory"),
        "system": ("get_runtime_activity", "speak-thinking"), "filesystem": ("file_locations",),
        "media": (TURN_AUDIO_OBSERVATION,),
    }.items():
        groups.setdefault(group, []).extend(name for name in members if name in names)
    return {key: list(dict.fromkeys(members)) for key, members in groups.items() if members}


TURN_AUDIO_TOOL = {"type": "function", "function": {
    "name": TURN_AUDIO_OBSERVATION,
    "description": "Read non-speech sound evidence from the current voice turn when the speaker asks about a sound.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}}

MEMORY_ACTIVITY_TOOL = {"type": "function", "function": {
    "name": "get_memory_activity",
    "description": "Inspect episodic memory and idle consolidation status, recent completed source events, annotations, pending work, errors and power policy.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}}

RUNTIME_ACTIVITY_TOOL = {"type": "function", "function": {
    "name": "get_runtime_activity",
    "description": "Inspect observed local runtime state and recent information flow, including input, inference, tool actions, memory, identity, speech, and service activity.",
    "parameters": {"type": "object", "properties": {"channel": {"type": "string", "enum": ["INPUT", "HEARD", "INFERENCE", "TOOLS", "TASKS", "MEMORY", "IDENTITY", "SAID", "VOICE", "SYSTEM"]},
        "window_seconds": {"type": "integer", "minimum": 1, "maximum": 86400}}, "additionalProperties": False},
}}

NEURAL_MEMORY_TOOL = {"type": "function", "function": {"name": "recall_learned_memory",
    "description": "Retrieve a uniquely scoped source-linked fact or a related reusable procedure from independently qualified neural readouts. Use related procedures as prior experience, adapting to the current task and verifying its actual effects. Verification status and source accompany every result.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string", "maxLength": 500}},
                   "required": ["query"], "additionalProperties": False}}}

PERCEPTION_TOOLS = [
    {"type": "function", "function": {"name": "get_identity_context",
        "description": "Read current candidate face and active speaker identities, unknown faces and observation time.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "remember_person",
        "description": "Enroll the current person's face or voice after they explicitly agree to being remembered. Select the face index if more than one face is visible. Use only the person's agreed name.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string", "minLength": 1, "maxLength": 100},
            "modalities": {"type": "array", "items": {"type": "string", "enum": ["face", "voice"]}, "minItems": 1, "maxItems": 2, "uniqueItems": True},
            "face_index": {"type": "integer", "minimum": 0}, "consent": {"type": "boolean", "const": True}},
            "required": ["name", "modalities", "consent"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "recall_perception",
        "description": "Search locally remembered scenes and interactions by natural-language visual description, names, or conversation, using CLIP and stored associations. Results identify their actual source and similarity.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string", "maxLength": 500}},
            "required": ["query"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "forget_person",
        "description": "Remove a named person's enrolled face and voice templates and identity associations when explicitly requested.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string", "minLength": 1}},
            "required": ["name"], "additionalProperties": False}}},
]

CORE_TOOLS = (
    "shell", "tool_search", "get_current_time", "get_user_location", "get_system_snapshot", "peripheral_inventory",
    "safe_math_eval", "scan_wifi_networks", "get_news_headlines", "web_search", "web_fetch", "request_camera_view",
    "browser_interact", "scan_bluetooth_devices", FOLLOW_LINK,
    THINKING_TOOL, "computer", "desktop_controls", "workspace_file", "file_locations", TURN_AUDIO_OBSERVATION, "get_memory_activity", "get_runtime_activity", "get_identity_context", "remember_person", "recall_perception", "forget_person", "recall_learned_memory",
)
# Native Prism has expensive audio-prefill and host expert decode. Keep the common
# direct capabilities visible; the typed discovery gateway exposes the full catalog.
PRISM_CORE_TOOLS = (
    "shell", "tool_search", "background_task", "get_current_time", "get_user_location", "safe_math_eval",
    "web_search", "web_fetch", "browser_interact", "computer", "request_camera_view", "get_memory_activity", "get_runtime_activity", "get_identity_context", "remember_person", "recall_perception", "forget_person", "recall_learned_memory",
)
# None leaves native tool use unbounded: a turn ends when the model answers or is cancelled.
VOICE_TOOL_ROUNDS = None
FILE_TOOL_ROUNDS = None
REPEATABLE_READS = frozenset({
    "get_current_time", "get_system_snapshot", "get_user_location", "get_portal_capabilities",
    "safe_math_eval", "memory_read", "memory_search", "episodic_search", "get_memory_activity", "get_runtime_activity", "get_identity_context", "recall_perception", "recall_learned_memory", "document_search", "session_search",
    "tool_search", "web_search", "web_fetch", "get_news_headlines", "peripheral_inventory", "scan_wifi_networks",
    "scan_bluetooth_devices",
})
MAX_RESPONSE = 24 * 1024 * 1024
MAX_RECEIPT = 12_000
OBSERVATION_LIMIT = 3_000
_DESKTOP_FALLBACK = ("desktop_controls", "computer")
_FOREGROUND_TOOLS = frozenset({"native_ui", "gui_interact"})
_FOREGROUND_UNAVAILABLE = "native_foreground_wayland_unsupported"
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}\Z")
_DEVICE_TOOLS = {"serial": "serial_io", "bluetooth_controllers": "bluetooth_io", "network": "network_io"}
_TOOL_DIRECTIVE = re.compile(
    r"(?:^|[.!?,;]\s+|\b(?:and|then)\s+)\s*(?:please\s+)?(?:use|call|invoke|run)\s+(?:(?:your|the)\s+)?`?",
    re.I,
)
_TOOL_ALIASES = {"safe_math_eval": "calculator"}
_COPY_FILE = '''set -eu
source=$1
destination=$2
test -f "$source"
if [[ -n "$3" ]]; then
    checksum=$(sha256sum < "$source")
    if [[ "${checksum%% *}" != "$3" ]]; then
        echo 'The source file has a different SHA-256 digest.' >&2
        exit 3
    fi
fi
if [[ ! -e "$destination" && ! -L "$destination" ]]; then
    temporary=$(mktemp --tmpdir="$(dirname -- "$destination")" .phosphor-copy.XXXXXX)
    trap 'rm -f -- "$temporary"' EXIT
    cp -- "$source" "$temporary"
    cmp -s -- "$source" "$temporary"
    if ! ln -T -- "$temporary" "$destination"; then
        test -f "$destination"
    fi
fi
test -f "$destination"
cmp -s -- "$source" "$destination"
sha256sum < "$destination"
'''
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _workspace_operations(definition):
    function = definition["function"]
    schema = function["parameters"]
    properties = schema["properties"]
    actions = properties["action"]
    return {**definition, "function": {**function, "description": function.get("description", "") +
            " Use copy with path and destination for an exact file copy. Use checksum to read a file's SHA-256 "
            "or compare it with expected_sha256. Use zip_create with the destination path and the exact list of "
            "source files. Use zip_list to check the resulting ZIP member names and integrity.",
            "parameters": {**schema, "properties": {**properties,
                "action": {**actions, "enum": [*actions["enum"], "copy", "checksum", "zip_create", "zip_list"]},
                "destination": {"type": "string", "minLength": 1, "maxLength": 4096,
                                "description": "Destination file for copy. The parent directory may be created with mkdir."},
                "sources": {"type": "array", "minItems": 1, "maxItems": MAX_MEMBERS, "uniqueItems": True,
                            "description": "The exact absolute paths to include using zip_create.",
                            "items": {"type": "string", "minLength": 1, "maxLength": 4096}},
            }}}}


def current_turn(messages, audio_index):
    user_index = audio_index if audio_index is not None else next(
        (index for index in range(len(messages) - 1, -1, -1) if messages[index].get("role") == "user"), -1,
    )
    return messages[user_index + 1:]


def requested_tools(definitions, request_text):
    """Match registered tool names explicitly invoked in the user's current turn."""
    if not isinstance(request_text, str):
        return set()
    phrases = [request_text[match.end():].casefold().replace("_", " ")
               for match in _TOOL_DIRECTIVE.finditer(request_text)]
    names = set()
    for item in definitions:
        name = item["function"]["name"]
        labels = (name.casefold().replace("_", " "), _TOOL_ALIASES.get(name))
        if any(re.match(rf"{re.escape(label)}\b", phrase)
               for label in labels if label for phrase in phrases):
            names.add(name)
    return names


def active_tools(definitions, messages, audio_index, *, explicitly_requested=(), initial_core=CORE_TOOLS):
    """Retain exact typed schemas revealed during the current committed turn."""
    chosen = set(initial_core)
    # The live runtime supplies this optional public speech channel only for
    # addressed voice sessions. Keep it available across tool discovery rounds.
    chosen.add("conversation_update")
    chosen.update(explicitly_requested)
    unavailable = set()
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
            if message.get("name") in {"tool_search", "delegate"} and data.get("allowlisted_only") is True:
                chosen.update(name for name in data.get("available_tools", []) if isinstance(name, str))
            if envelope.get("status") == "error" and data.get("capability_unavailable") is True:
                unavailable.add(message.get("name"))
            if envelope.get("status") == "error" and data.get("retry_mode") == "change_capability":
                chosen.update(name for name in data.get("alternative_tools", []) if isinstance(name, str))
                if message.get("name") in _FOREGROUND_TOOLS and data.get("error") == _FOREGROUND_UNAVAILABLE:
                    unavailable.update(_FOREGROUND_TOOLS)
            if message.get("name") == "peripheral_inventory" and envelope.get("status") == "ok":
                observed = data.get("observed_device_categories", [])
                chosen.update(tool for key, tool in _DEVICE_TOOLS.items() if key in data or key in observed)
            if (message.get("name") == "scan_bluetooth_devices" and envelope.get("status") == "ok"
                    and data.get("devices")):
                chosen.add("bluetooth_io")
            if (message.get("name") == "subagent_delegate" and envelope.get("status") == "ok"
                    and data.get("status") == "completed" and isinstance(data.get("task_id"), str)):
                chosen.update(("subagent_result", "subagent_forget"))
    return [item for item in definitions if item["function"]["name"] in chosen - unavailable]


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


_PAGE_FIRST = ("ok", "error", "message", "url", "final_url", "title", "text", "elements", "results")


def _json_page_first(value) -> str:
    """Serialize with the fields a model acts on first, so a cut keeps them rather than layout metadata."""
    if not isinstance(value, dict):
        return _json(value)
    ordered = {key: value[key] for key in _PAGE_FIRST if key in value}
    ordered.update((key, value[key]) for key in sorted(value) if key not in ordered)
    return json.dumps(ordered, ensure_ascii=False, allow_nan=False)


def _browser_summary(value):
    retained = {key: value[key] for key in (
        "url", "final_url", "title", "action_receipt", "coordinate_space", "viewport", "interaction_mode",
        "rendered", "ready_state", "task_blocked", "next_action", "http_status", "browser_visible_on_desktop", "surface",
    ) if key in value}
    fields = ("id", "role", "label", "name", "text", "href", "type", "disabled", "checked", "focused", "x", "y", "width", "height")
    elements = value.get("elements")
    if isinstance(elements, list):
        kept = []
        for element in elements:
            if isinstance(element, dict) and element.get("id"):
                item = {key: element[key][:160] if isinstance(element[key], str) else element[key]
                        for key in fields if key in element and element[key] not in (None, "")}
                if len(_json([*kept, item])) > 2800:
                    break
                kept.append(item)
        retained.update(elements=kept, element_count=len(elements))
    if isinstance(value.get("visible_text"), str):
        retained["visible_text"] = value["visible_text"][:1300]
    return retained


def _middle_cut(text: str, limit: int, full_output: str | None) -> str:
    """Keep the head and tail of a long result and say where the whole result is."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    where = f"; the full result is in {full_output}, readable with the shell or workspace_file tools" \
        if full_output else ""
    return text[:head] + f"\n…[{len(text) - head - tail} characters cut{where}]…\n" + text[-tail:]


def _save_full_receipt(name: str, serialized: str) -> str | None:
    """Keep the whole tool result on disk so the model can read any part of it later."""
    import os
    import time

    base = os.environ.get("PHOSPHOR_TOOL_OUTPUT_DIR") or os.path.join(
        os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
        "phosphor-harness", "state", "tool-outputs")
    try:
        os.makedirs(base, mode=0o700, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)[:40]
        path = os.path.join(base, f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000:06d}-{safe}.json")
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
            handle.write(serialized)
        return path
    except OSError:
        return None


def _bound_observation(name, arguments, receipt):
    directory = name == "workspace_file" and arguments.get("action") == "list"
    if name not in {"web_fetch", "web_search"} and not directory:
        return receipt
    serialized = _json(receipt)
    if len(serialized) <= OBSERVATION_LIMIT:
        return receipt
    path = _save_full_receipt(name, serialized)
    if path is None:
        return receipt
    if directory and isinstance(entries := receipt.get("entries"), list):
        preview = []
        for entry in entries:
            if len(_json([*preview, entry])) > OBSERVATION_LIMIT - 600:
                break
            preview.append(entry)
        return {**receipt, "entries": preview, "observed_entries": len(entries), "truncated": True, "full_output": path}
    if isinstance(content := receipt.get("content"), str):
        return {**receipt, "content": _middle_cut(content, OBSERVATION_LIMIT - 600, path),
                "truncated": True, "full_output": path}
    if isinstance(results := receipt.get("results"), list):
        preview = [{key: item[key] for key in ("title", "url", "link_status") if key in item}
                   for item in results[:8] if isinstance(item, dict)]
        return {**receipt, "results": preview, "truncated": True, "full_output": path}
    return receipt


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


def _voice_task_receipt(value):
    """Give live speech the task's actual status without its full executor context."""
    def task_summary(task):
        summary = {key: task[key] for key in ("task_id", "status", "current_stage", "round") if key in task}
        for key, limit in (("objective", 420), ("result", 1600), ("error", 480)):
            if isinstance(text := task.get(key), str) and text:
                archive = _save_full_receipt("background_task", _json(task)) if key == "result" and len(text) > limit else None
                summary[key] = _middle_cut(text, limit, archive)
        if isinstance(progress := task.get("progress"), list):
            summary["progress"] = [line[:320] for line in progress[-3:] if isinstance(line, str)]
        return summary

    result = {key: value[key] for key in ("accepted", "found", "worker_ready", "next_action", "ok", "error", "message")
              if key in value}
    if "task_id" in value:
        result.update(task_summary(value))
    if isinstance(value.get("task"), dict):
        result["task"] = task_summary(value["task"])
    for key in ("tasks", "active_tasks"):
        if isinstance(entries := value.get(key), list):
            result[key] = [task_summary(task) for task in entries if isinstance(task, dict)]
    return result


def _compact_episodic_receipt(receipt):
    if not isinstance(receipt.get("results"), list):
        return receipt
    fields = ("event_id", "episode", "modality", "actor", "authority", "occurred_at", "channels")
    results = [{**{key: row[key] for key in fields if key in row}, "text": str(row.get("text", ""))[:1300]}
               for row in receipt["results"] if isinstance(row, dict)]
    facts = list(receipt.get("facts", ()))
    compact = {**receipt, "results": results, "facts": facts}
    while len(_json(compact)) > MAX_RECEIPT and facts:
        facts.pop()
    while len(_json(compact)) > MAX_RECEIPT and len(results) > 1:
        results.pop()
    return compact


class PortalTools:
    """Use the authenticated tool API, independent of its language endpoint."""

    def __init__(self, url: str, token_file: Path, *,
                 transport: httpx.BaseTransport | None = None, tool_timeout_s: float = 20):
        origin = urlsplit(url)
        if (origin.scheme != "http" or origin.hostname not in {"127.0.0.1", "::1", "localhost"}
                or origin.username or origin.password or origin.query or origin.fragment
                or origin.path not in {"", "/"}):
            raise ValueError("connect the tool API through a local address")
        self.token = read_token(token_file)
        from .preferences import installed_runtime_root
        self.perception_root = next((parent for parent in token_file.parents if (parent / "perception-models").is_dir()),
                                    installed_runtime_root() or token_file.parent.parent)
        self.perception = None
        if not 0 < tool_timeout_s <= 295:
            raise ValueError("tool_timeout_s must be between 0 and 295 seconds")
        self.tool_timeout_s = tool_timeout_s
        self.session = hashlib.sha256(b"omni-voice-session\0" + self.token.encode()).hexdigest()
        self.skills = SkillStore(token_file.parent / "learned-skills.sqlite3", self.session)
        self.browser_lock = RLock()
        self.password_request: tuple[str, float] | None = None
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
        if self.perception is not None:
            self.perception.close()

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
            if name == "shell":
                definition = {**definition, "function": {**function, "description": (
                    "Run a Bash command on this device. Compose installed commands and read their output. "
                    "A receipt includes the working directory, exit status, stdout, and stderr. "
                    "For larger file content, pass a bounded section through stdin and verify the resulting file. "
                    "With mutate_filesystem, include mutation_paths for the files or directories you expect to change. "
                    "Use a concise read-only command for inspection or verification. Resolve existing paths with actual file listings; capitalization in a speech recognition hypothesis is tentative. For availability checks, "
                    "inspect existing executable or package metadata. Commands that download or install packages "
                    "establish a new capability and require a corresponding request, so avoid them for inventory alone. "
                    "Use the result to close the request or choose the next genuinely necessary check."
                )}}
            if name == "terminal_session":
                definition = {**definition, "function": {**function, "description": function["description"] +
                    " The list action enumerates only terminal sessions managed by this portal. Machine-wide terminal "
                    "processes or windows can be inspected through shell or desktop observations."}}
            tools[name] = definition
        if "tool_search" not in tools:
            raise ValueError("the tool API does not expose typed tool discovery")
        tools.setdefault("get_news_headlines", NEWS_TOOL)
        tools.setdefault(THINKING_TOOL, SPEAK_THINKING_TOOL)
        tools.setdefault("get_memory_activity", MEMORY_ACTIVITY_TOOL)
        tools.setdefault("get_runtime_activity", RUNTIME_ACTIVITY_TOOL)
        tools.setdefault("regex_build", REGEX_BUILD_TOOL)
        if display_available():
            tools.setdefault("computer", COMPUTER_TOOL)
            tools.setdefault("desktop_controls", DESKTOP_CONTROL_TOOL)
        if "workspace_file" in tools:
            tools.setdefault("file_locations", FILE_LOCATIONS_TOOL)
            if "shell" in tools:
                tools["workspace_file"] = _workspace_operations(tools["workspace_file"])
            tools.setdefault("regex_example", REGEX_EXAMPLE_TOOL)
            tools.setdefault("regex_infer_fields", REGEX_FIELDS_TOOL)
        if "network_io" in tools:
            tools.setdefault("scan_wifi_networks", WIFI_SCAN_TOOL)
        if "bluetooth_io" in tools:
            tools.setdefault("scan_bluetooth_devices", BLUETOOTH_SCAN_TOOL)
        return tools

    def _configured_definitions(self) -> list[dict]:
        definitions = list(self._definitions.values())
        if "browser_interact" in self._definitions and self.skills.status()["promoted"]:
            index = list(self._definitions).index("browser_interact")
            browser = definitions[index]
            function = browser["function"]
            definitions[index:index + 1] = [FOLLOW_LINK_SCHEMA, {**browser, "function": {
                **function, "description": (
                    "For a link named on the current page, use follow_verified_browser_link. "
                    "Use navigate only with a URL supplied or grounded by a tool result. "
                    + function.get("description", "")
                ),
            }}]
        return definitions

    def _perception_memory(self):
        from .preferences import memory_preferences

        if not memory_preferences(self.perception_root)["perception_memory"]:
            if self.perception is not None:
                self.perception.close()
                self.perception = None
            return None
        if self.perception is None:
            from .perception_memory import PerceptionMemory
            assets = self.perception_root / "perception-models"
            if not assets.is_dir():
                return None
            try:
                self.perception = PerceptionMemory(self.perception_root / "state", assets)
            except (OSError, ValueError, RuntimeError):
                return None
        return self.perception

    def _observe_perception(self, pcm, camera, cancelled):
        from .perception_memory import Observation
        from .preferences import read_preferences
        from .runtime_observatory import publish_runtime_event

        observation = Observation()
        perception = self._perception_memory()
        if perception is None or cancelled.is_set():
            return observation
        activity_id = uuid4().hex
        started = time.monotonic()
        publish_runtime_event(self.perception_root, {"event": "identity_observation_started", "phase": "start", "activity_id": activity_id})
        automatic_camera = camera and read_preferences(self.perception_root).get("automatic_camera_identity", False)
        camera_captured = False

        def observe_faces():
            nonlocal camera_captured
            if automatic_camera and perception.capabilities()["face"] and not cancelled.is_set():
                try:
                    result = self._request("POST", "/api/harness/camera", json={"mode": "still"}, timeout=4)
                    frame = result.get("frame", {})
                    if frame.get("mime_type") == "image/jpeg":
                        jpeg = base64.b64decode(frame["data"], validate=True)
                        camera_captured = True
                        perception.observe_faces(observation, jpeg)
                except (httpx.HTTPError, ValueError, KeyError, TypeError, RuntimeError):
                    pass
        try:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1) as capture:
                pending_faces = capture.submit(observe_faces)
                if pcm:
                    perception.observe_voice(observation, pcm)
                pending_faces.result()
            return observation
        finally:
            publish_runtime_event(self.perception_root, {"event": "identity_observation_finished", "phase": "end",
                "activity_id": activity_id, "face_count": len(observation.face_evidence),
                "recognized_count": len(observation.identified_people()), "elapsed_s": round(time.monotonic()-started, 3),
                "automatic_camera_captured": camera_captured,
                "status": "interrupted" if cancelled.is_set() else "ok"})

    def _available_definitions(self, resources, families, *, visual_session):
        from .neural_memory import NeuralMemory
        neural = NeuralMemory(self.perception_root)
        if neural.status().get("ready"):
            self._definitions["recall_learned_memory"] = NEURAL_MEMORY_TOOL
        else:
            self._definitions.pop("recall_learned_memory", None)
        perception = self._perception_memory()
        for definition in PERCEPTION_TOOLS:
            name = definition["function"]["name"]
            if perception is not None and any(perception.capabilities().values()):
                self._definitions[name] = definition
            else:
                self._definitions.pop(name, None)
        if resources.get("desktop"):
            self._definitions.setdefault("computer", COMPUTER_TOOL)
        if resources.get("desktop") or resources.get("audio_output"):
            self._definitions.setdefault("desktop_controls", DESKTOP_CONTROL_TOOL)
        return available_catalog(self._configured_definitions(), resources, families, visual_session=visual_session)

    @property
    def definitions(self) -> list[dict]:
        resources, families, _, _ = self.current_resources()
        return self._available_definitions(resources, families, visual_session=True)

    def _adapter_result(self, name, arguments):
        deadline = None
        if name == "shell":
            # Leave time for the executor to reap its process and return a receipt before the HTTP deadline.
            maximum = max(1, int(self.tool_timeout_s) - 3)
            requested = arguments.get("timeout_seconds")
            if requested is None or type(requested) is int and requested > maximum:
                arguments = {**arguments, "timeout_seconds": maximum}
                deadline = maximum
        value = self._request("POST", f"/api/tools/{quote(name, safe='')}/call",
                              json={"arguments": arguments})["result"]
        if not isinstance(value, dict):
            raise ValueError("expected an object tool receipt")
        if deadline is not None:
            value["executor_timeout_seconds"] = deadline
        return value

    def _workspace_operation(self, arguments):
        action = arguments["action"]
        paths = [arguments.get("path")] + ([arguments.get("destination")] if action == "copy" else [])
        if any(not isinstance(path, str) or not path or "\0" in path for path in paths):
            return {"ok": False, "error": "ToolInputError", "message": "Supply the source path and, for copy, a destination file."}
        paths = [str(Path(path).expanduser()) for path in paths]
        expected = arguments.get("expected_sha256")
        if expected is not None and (not isinstance(expected, str) or not _SHA256.fullmatch(expected)):
            return {"ok": False, "error": "ToolInputError", "message": "Use a 64-character lowercase SHA-256 digest."}
        command = _COPY_FILE if action == "copy" else 'test -f "$1" && sha256sum < "$1"'
        arguments_for_shell = [*paths, expected or ""] if action == "copy" else paths
        options = {"command": shell_join(["bash", "-c", command, "phosphor-file", *arguments_for_shell]),
                   "intent": "mutate_filesystem" if action == "copy" else "verify"}
        if action == "copy":
            options["mutation_paths"] = [paths[1]]
        result = self._adapter_result("shell", options)
        words = result.get("stdout", "").split()
        if result.get("exit_code") != 0 or len(words) != 2 or words[1] != "-" or not _SHA256.fullmatch(words[0]):
            return {"ok": False, "action": action, "error": "workspace_operation_failed",
                    "message": result.get("stderr", "").strip()[:350] or
                    "Check that the source exists and the destination parent exists. A different existing file was preserved.",
                    "timed_out": bool(result.get("timed_out"))}
        digest = words[0]
        receipt = {"ok": True, "action": action, "path": paths[-1], "sha256": digest,
                   "effect_verified": expected is None or expected == digest,
                   "task_progress": result.get("task_progress") is True}
        if action == "copy":
            receipt["source_path"] = paths[0]
        if expected is not None and expected != digest:
            receipt.update(ok=False, error="checksum_mismatch", message="The source file has a different SHA-256 digest.")
        return receipt

    def _browser(self, arguments):
        return self._adapter_result("browser_interact", arguments)

    def _workspace_zip(self, arguments):
        action = arguments["action"]
        destination = arguments.get("path")
        sources = arguments.get("sources", [])
        creating = action == "zip_create"
        if (not isinstance(sources, list) or creating and not 1 <= len(sources) <= MAX_MEMBERS
                or not creating and sources
                or any(not isinstance(name, str) or len(name) > 4096 or "\0" in name
                       or not Path(name).is_absolute() for name in [destination, *sources])):
            return {"ok": False, "error": "ToolInputError",
                    "message": "Supply the absolute ZIP path and, for zip_create, the absolute paths of its source files."}
        helper = Path(__file__).with_name("workspace_zip.py")
        options = {"command": shell_join(["/usr/bin/python3", str(helper), action, destination, *sources]),
                   "intent": "mutate_filesystem" if creating else "verify"}
        if creating:
            options["mutation_paths"] = [destination]
        result = self._adapter_result("shell", options)
        if result.get("exit_code") == 0:
            return json.loads(result.get("stdout", ""))
        return {"ok": False, "error": "zip_operation_failed",
                "message": "The ZIP operation did not finish. Check the archive path and file permissions."}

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

    def memory_status(self) -> dict:
        return self._request("GET", "/api/harness/memory", timeout=4)

    def thinking_status(self) -> bool:
        return self._request("GET", "/api/harness/speak-thinking", timeout=4).get("enabled") is True

    def remember_episode(self, episode: dict) -> dict:
        return self._request("POST", "/api/harness/memory", json=episode, timeout=4)

    def submit_password(self, handle: str, password: str) -> bool:
        try:
            value = self._request("POST", "/api/harness/terminal-password",
                                  json={"handle": handle, "password": password})
        except (httpx.HTTPError, ValueError):
            return False
        return value.get("submitted") is True

    def current_resources(self):
        try:
            inventory = self._request("GET", "/api/harness/resources", timeout=3)
            resources = inventory["resources"]
            families = inventory["families"]
            if not isinstance(resources, dict) or not isinstance(families, dict):
                raise ValueError("invalid resource inventory")
            directory = inventory.get("working_directory")
            if not isinstance(directory, str) or not Path(directory).is_absolute():
                directory = None
            observations = inventory.get("observations", {})
            if not isinstance(observations, dict):
                observations = {}
            return {key: value for key, value in resources.items() if type(value) is int and value > 0}, families, directory, observations
        except (httpx.HTTPError, ValueError, KeyError):
            # The portal and voice client share the host. Older portals can still
            # provide a camera capability receipt; use passive local visibility
            # for the remaining devices until the portal updates.
            observations = {}
            return host_resources(camera_count=int(self.camera_available() is True), observations=observations), {}, None, observations

    @staticmethod
    def _voice_resource_context(resources, directory, observations, names, media=None, *, stable_prefix=False):
        changing = {"activity_state", "memory_state", "learned_procedure_catalog", "background_tasks"}
        persistent = ({key: value for key, value in observations.items() if key not in changing}
                      if stable_prefix else observations)
        context = resource_context(resources, visual_session="request_camera_view" in names,
                                   working_directory=directory, observations=persistent)
        if "computer" in names:
            context += (" For actions in a named or existing desktop app, including a browser, use the desktop family. "
                        "The web family's managed tab has its own Chromium profile. "
                        "Use computer for screen input and verification. The camera sees physical surroundings.")
        current = resource_context({}, visual_session=False, observations={key: value for key, value in observations.items()
                                                                                 if key in changing}) if stable_prefix else ""
        if "background_task" in names:
            context += (" Hand sustained, multi-step work off with background_task. Give it the caller's full objective "
                        "and concrete completion criteria. Acknowledge a queued task briefly and stay available for "
                        "live conversation. Use its task ID to check verified progress or pass through an addressed "
                        "correction. A task acceptance receipt establishes only that the request was queued.")
        if "get_runtime_activity" in names or "get_memory_activity" in names:
            context += (" Your local runtime exposes observable information flow, memory records and consolidation activity. "
                        "Use the relevant introspection or recall capabilities to ground claims about your own current state, "
                        "past activity, and what you know or remember. Interpret conversational language in context and answer "
                        "in your selected voice using actual evidence. Avoid generic explanations of artificial assistants.")
        if "get_identity_context" in names:
            context += (" Use current identity evidence only as tentative observations from enrolled templates. "
                        "When a new face or voice is relevant to the current addressed conversation, naturally ask their name "
                        "and whether they want to be remembered. Do not infer a person's identity from appearance alone. "
                        "Multiple visible people need not include the current speaker. Use recall_perception for earlier people and scenes.")
            observed = getattr(media, "perception_observation", None)
            if observed is not None:
                evidence = " Current perception evidence: " + json.dumps(observed.summary(), ensure_ascii=False)
                if stable_prefix:
                    current += evidence
                else:
                    context += evidence
        if getattr(media, "learned_evidence", None):
            evidence = " Source-linked learned readouts: " + json.dumps(media.learned_evidence, ensure_ascii=False)
            if stable_prefix:
                current += evidence
            else:
                context += evidence
        return context, current

    def native_prefix_context(self, *, visual_session):
        """Read the actual device inventory for an exact reusable native prompt."""
        resources, families, directory, observations = self.current_resources()
        definitions = self._available_definitions(resources, families, visual_session=visual_session)
        names = {item["function"]["name"] for item in definitions}
        context, _ = self._voice_resource_context(resources, directory, observations, names, stable_prefix=True)
        return definitions, context

    def voice_prefix_tools(self):
        resources, families, _, _ = self.current_resources()
        definitions = self._available_definitions(resources, families, visual_session=True)
        definitions.append(TURN_AUDIO_TOOL)
        names = {item["function"]["name"] for item in definitions}
        return [*definitions, delegation_tool(tool_families(names, families))]

    def camera_available(self):
        try:
            value = self._request("GET", "/api/harness/camera-capability", timeout=2).get("available")
            return value if isinstance(value, bool) else None
        except (httpx.HTTPError, ValueError):
            # An earlier portal may lack capability reporting.
            return None

    def _camera_result(self, call, observe, question, cancelled, *, store_frame=None, defer_observation=False):
        from training_suite.sophon_runtime import NativeToolResult

        if cancelled.is_set():
            return NativeToolResult(call, "cancelled", None)
        mode = call.arguments.get("mode", "still")
        if observe is None:
            result = self.invoke(call.name, call.arguments)
        else:
            try:
                capture = self._request("POST", "/api/harness/camera", json={"mode": mode})
                if cancelled.is_set():
                    return NativeToolResult(call, "cancelled", None)
                if capture.get("ok") is False:
                    result = capture
                else:
                    frame = capture["frame"]
                    encoded = frame["data"]
                    if frame["mime_type"] != "image/jpeg" or not isinstance(encoded, str):
                        raise ValueError("invalid camera MIME type")
                    raw = base64.b64decode(encoded, validate=True)
                    if not raw.startswith(b"\xff\xd8\xff") or len(raw) > 8 * 1024 * 1024:
                        raise ValueError("invalid camera frame")
                    image = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
                    perception = store_frame(image) if store_frame is not None else None
                    if defer_observation:
                        result = {"ok": True, "source": "live_local_camera", "camera_count": capture["camera_count"],
                                  "visual_frame_available": True}
                    else:
                        evidence = observe(image, question())
                        if cancelled.is_set():
                            return NativeToolResult(call, "cancelled", None)
                        result = {"ok": True, "source": "live_local_camera", "camera_count": capture["camera_count"],
                                  "visual_observation": evidence}
                    if perception:
                        result["identity_context"] = perception
            except (httpx.HTTPError, RuntimeError, KeyError, TypeError, ValueError):
                result = {"ok": False, "error": "camera_view_failed",
                          "message": "A live camera image could not be inspected for this request."}
        failure = self.failure_receipt(call.name, result)
        return NativeToolResult(call, "error", failure) if failure else NativeToolResult(call, "ok", result)

    def invoke(self, name: str, arguments: dict, *, browser_receipt=None, visible_catalog=None) -> dict:
        if name not in self._definitions:
            return {"ok": False, "error": "unknown_tool"}
        if name == "recall_learned_memory":
            from .neural_memory import NeuralMemory
            return {"ok": True, "results": NeuralMemory(self.perception_root).recall(arguments["query"])}
        if name in {"recall_perception", "forget_person"}:
            perception = self._perception_memory()
            if perception is None:
                return {"ok": False, "error": "perception_memory_disabled"}
            from .runtime_observatory import publish_runtime_event
            started = time.monotonic()
            try:
                return perception.recall(arguments["query"]) if name == "recall_perception" else perception.forget(arguments["name"])
            finally:
                publish_runtime_event(self.perception_root, {"event": "identity_recall" if name == "recall_perception" else "identity_forgotten",
                                      "elapsed_s": round(time.monotonic() - started, 3)})
        if name == "get_runtime_activity":
            from .control import read_json
            from .runtime_observatory import read_events
            seconds = arguments.get("window_seconds", 300)
            channel = arguments.get("channel")
            events = read_events(self.perception_root, seconds=seconds)
            selected = [event for event in events if not channel or event.get("channel") == channel][-24:]
            result = {"ok": True, "window_seconds": seconds, "current_state": read_json(self.perception_root / "state/voice-activity.json", {}),
                      "events": selected, "total_events": len(events)}
            if channel in (None, "MEMORY"):
                from .neural_memory import NeuralMemory
                result["learned_memory"] = NeuralMemory(self.perception_root).status()
                try:
                    memory = self.memory_status()
                    result["memory"] = {key: memory[key] for key in ("enabled", "encoding_active", "pending", "episodes",
                                                                    "active_facts", "last_encoding_error", "idle_power") if key in memory}
                except (httpx.HTTPError, ValueError):
                    result["memory"] = {"status": "unavailable"}
            return result
        if name == "get_memory_activity":
            try:
                from .neural_memory import NeuralMemory
                return {**self.memory_status(), "learned_memory": NeuralMemory(self.perception_root).status()}
            except (httpx.HTTPError, ValueError):
                return {"ok": False, "error": "memory_status_unavailable", "message": "The local memory status could not be read."}
        if name == "get_news_headlines":
            return get_headlines(arguments)
        if name == "computer":
            return run_computer(arguments)
        if name == "desktop_controls":
            return desktop_control(arguments, tool_timeout=self.tool_timeout_s)
        if name == "file_locations":
            return file_locations()
        if name == THINKING_TOOL:
            try:
                return self._request("POST", "/api/harness/speak-thinking", json=arguments, timeout=4)
            except (httpx.HTTPError, ValueError):
                return {"ok": False, "error": "progress_voice_setting_unavailable"}
        if name == "regex_build":
            return build_regex(arguments)
        if name == "regex_example":
            return read_regex_example(self.invoke)
        if name == "regex_infer_fields":
            return infer_workspace_field_regex(arguments, self.invoke)
        if name == "request_camera_view":
            return {"ok": False, "error": "camera_requires_visual_session",
                    "message": "This camera request needs an active backplane with image input."}
        standalone_wifi = name == "scan_wifi_networks"
        if standalone_wifi and arguments:
            return {"ok": False, "error": "ToolInputError", "message": "Call the Wi-Fi scan with an empty object."}
        adapter_name = "network_io" if standalone_wifi else name
        adapter_arguments = {"action": "wifi_scan"} if standalone_wifi else arguments
        standalone_bluetooth = name == "scan_bluetooth_devices"
        if standalone_bluetooth:
            name_filter = arguments.get("name_contains", "")
            if arguments.keys() - {"name_contains"} or not isinstance(name_filter, str) or len(name_filter) > 64:
                return {"ok": False, "error": "ToolInputError", "message": "Supply an optional advertised name fragment."}
            adapter_name = "bluetooth_io"
            adapter_arguments = {"action": "scan", "timeout_s": 5}
        try:
            if name == "workspace_file" and arguments.get("action") in {"copy", "checksum"}:
                value = self._workspace_operation(arguments)
            elif name == "workspace_file" and arguments.get("action") in {"zip_create", "zip_list"}:
                value = self._workspace_zip(arguments)
            else:
                value = self._adapter_result(adapter_name, adapter_arguments)
            if name == "get_current_time" and isinstance(value.get("date"), str):
                local_date = date.fromisoformat(value["date"])
                value["weekday"] = local_date.strftime("%A")
                value["formatted_date"] = (
                    f"{value['weekday']}, {local_date.strftime('%B')} {local_date.day}, {local_date.year}"
                )
            if browser_receipt is not None and name == "browser_interact":
                browser_receipt(arguments, value)
            if standalone_wifi:
                value = wifi_observation(value)
            if standalone_bluetooth:
                value = bluetooth_observation(value, name_filter.strip())
            receipt = _text_receipt(value, self.token)
            if name == "background_task":
                receipt = _voice_task_receipt(receipt)
            if name == "episodic_search":
                receipt = _compact_episodic_receipt(receipt)
            if name == "terminal_session" and arguments.get("action") == "list" and receipt.get("scope") == "current_portal_session":
                receipt["scope_detail"] = ("This inventory covers terminal sessions managed by the current portal. "
                                           "It excludes unrelated desktop terminals and other shell processes on the machine.")
            if name == "workspace_file" and arguments.get("action") == "list" and arguments.get("path") in (".", ""):
                receipt["standard_folders"] = file_locations()["folders"]
            if name == "browser_interact":
                receipt["surface"] = "managed_chromium"
            if name == "web_fetch" and receipt.get("truncated") is True:
                receipt["source_content_truncated"] = True
                receipt["more_content"] = (
                    "This source response is an excerpt. Use a grounded section URL or another source "
                    "for material beyond it. The full receipt contains this response."
                )
            if (name == "tool_search" and arguments.get("family") == "desktop"
                    and receipt.get("allowlisted_only") is True):
                local = [tool for tool in _DESKTOP_FALLBACK if tool in self._definitions]
                available = receipt.get("available_tools") or []
                receipt["available_tools"] = list(dict.fromkeys(
                    [*local, *(tool for tool in available if isinstance(tool, str))]
                ))
                if local:
                    receipt["desktop_guidance"] = (
                        "Find the requested installed app using application_status. Verify its window with "
                        "window_status or a computer screenshot, then act and verify again. Use application_open "
                        "with the app ID and a known URL to open it there. Use computer for screen input."
                    )
            if visible_catalog is not None and name in {"tool_search", "get_portal_capabilities"}:
                receipt = filter_discovery(receipt, *visible_catalog)
            receipt = _bound_observation(name, arguments, receipt)
            serialized = _json(receipt)
            if len(serialized) > MAX_RECEIPT:
                # Keep executor status and routing information even when output is large.
                bounded = {key: receipt[key] for key in (
                    "ok", "error", "message", "exit_code", "timed_out", "available",
                    "retryable", "disposition", "alternative_tools", "failure_scope", "skill_effect_verified",
                ) if key in receipt}
                if name == "peripheral_inventory":
                    bounded["observed_device_categories"] = sorted(_DEVICE_TOOLS.keys() & receipt.keys())
                full_output = _save_full_receipt(name, serialized)
                bounded.update(truncated=True, full_output=full_output)
                if name == "browser_interact":
                    bounded.update(_browser_summary(receipt))
                else:
                    if isinstance(bounded.get("message"), str):
                        bounded["message"] = bounded["message"][:600]
                    # The preview is serialized as a string, so embedded quotes
                    # and backslashes need space in the enclosing JSON too.
                    remaining = MAX_RECEIPT - len(_json(bounded)) - 512
                    if remaining > 0:
                        bounded["receipt"] = _middle_cut(_json_page_first(receipt), remaining // 2, full_output)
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
        if name == "network_io" and result.get("status") in {"failed", "timeout", "unavailable"}:
            result.setdefault("error", f"network_command_{result['status']}")
        if result.get("ok") is not False and not result.get("error"):
            return None
        error = result.get("error")
        if name == "request_camera_view" and error in {
            "camera_disabled", "camera_unavailable", "camera_requires_visual_session",
        }:
            result["capability_unavailable"] = True
        alternatives = result.get("alternative_tools")
        if not isinstance(alternatives, list):
            alternatives = []
        if name == "web_fetch" and error == "ToolInputError" and "web_search" in self._definitions:
            alternatives = ["web_search", *alternatives]
            result["disposition"] = "change_capability"
            result["message"] = (
                f"{result['message']} If the destination is unavailable, discover an alternative with "
                "web_search and use a returned URL."
            ) if result.get("message") else "Discover a reachable alternative with web_search and use a returned URL."
        if name in _FOREGROUND_TOOLS and error == _FOREGROUND_UNAVAILABLE:
            alternatives = [*_DESKTOP_FALLBACK, *alternatives]
            result["disposition"] = "change_capability"
            result["message"] = (
                "The generic foreground backend cannot operate this Wayland desktop. "
                "Continue from the current state with the offered tools. Use desktop_controls for player, "
                "application, window or device operations, and computer for screen observation and input."
            )
        if (name == "computer" and result.get("failed_action") == "open_file"
                and result.get("cause") == "file_unavailable"):
            alternatives = ["workspace_file", "desktop_controls", *alternatives]
            result["disposition"] = "change_capability"
            result["message"] = (
                "The selected path is not an absolute path to a readable existing file. "
                "Inspect the requested location with workspace_file. If the request includes creating the file, "
                "create it using the appropriate local capability and open the resulting absolute path."
            )
        result["alternative_tools"] = list(dict.fromkeys(
            tool for tool in alternatives if isinstance(tool, str) and tool in self._definitions
        ))
        if error == "location_unavailable":
            mode = "needs_location"
        elif result["alternative_tools"] and result.get("disposition") == "change_capability":
            mode = "change_capability"
        elif name in REPEATABLE_READS and result.get("retryable") is True:
            mode = "repeat_read_once"
        elif error in {"ToolInputError", "browser_navigation_ungrounded", "computer_action_failed"} or (
            name == "shell" and error == "shell_exit_nonzero"
        ):
            mode = "correct_arguments"
        else:
            mode = "report_failure"
        result["retry_mode"] = mode
        return result

    def dispatch(self, call, cancelled: Event, *, learning=None, visible_catalog=None):
        from training_suite.sophon_runtime import NativeToolResult

        if cancelled.is_set():
            return NativeToolResult(call, "cancelled", None)
        if call.name in {"browser_interact", FOLLOW_LINK}:
            with self.browser_lock:
                if cancelled.is_set():
                    return NativeToolResult(call, "cancelled", None)
                if call.name == FOLLOW_LINK and "browser_interact" in self._definitions:
                    result = _text_receipt(follow_link(call.arguments, self.skills, self._browser, cancelled), self.token)
                    result["surface"] = "managed_chromium"
                    if learning is not None:
                        learning.links = {}
                else:
                    result = self.invoke(call.name, call.arguments, browser_receipt=(
                        (lambda arguments, receipt: learning.observe(arguments, receipt, cancelled))
                        if learning is not None else None
                    ))
        else:
            options = {"visible_catalog": visible_catalog} if visible_catalog is not None else {}
            result = self.invoke(call.name, call.arguments, **options)
        failure = self.failure_receipt(call.name, result)
        if failure and learning is not None and call.name == "browser_interact":
            learning.links = {}
        return NativeToolResult(call, "error", failure) if failure else NativeToolResult(call, "ok", result)

    def run_committed_turn(self, runtime, messages, **options):
        from training_suite.models.native_turn import NativeAssistantTurn
        from training_suite.sophon_runtime import NativeToolResult

        options.setdefault("tool_timeout_s", self.tool_timeout_s + 2)
        options.setdefault("conversation_disposition", options.get("media") is not None)
        tool_observer = options.pop("tool_observer", None)
        resource_future = options.pop("resource_future", None)
        observe = getattr(runtime.backplane, "observe_camera", None)
        media = options.get("media")
        cancelled = options.get("cancelled")
        reference = recognition_text(media)
        if reference and messages[-1].get("role") == "user":
            *history, user = messages
            if isinstance(user.get("content"), str):
                # Keep the words in the same user message as their projected audio.
                messages = [*history, {**user, "content": with_recognition_text(user['content'], reference)}]
        resources, families, directory, observations = (resource_future.result() if resource_future is not None
                                                         else self.current_resources())
        observations = dict(observations)
        definitions = self._available_definitions(resources, families, visual_session=observe is not None)
        names = {item["function"]["name"] for item in definitions}
        if media is not None:
            from .runtime_observatory import activity_context
            try:
                observations["activity_state"] = activity_context(self.perception_root)
            except (OSError, ValueError, TypeError):
                observations["activity_state"] = {"status": "unavailable"}
            media.runtime_state = {"activity": observations["activity_state"],
                                   "memory": observations.get("memory_state", {"status": "unavailable"})}
        if "recall_learned_memory" in names and media is not None:
            from .neural_memory import NeuralMemory
            neural = NeuralMemory(self.perception_root)
            if catalog := neural.procedure_catalog():
                observations["learned_procedure_catalog"] = catalog
            if hasattr(media, "learned_lookup"):
                media.learned_lookup = neural.recall
            elif reference:
                media.learned_evidence = neural.recall(getattr(media, "transcript_evidence", ""))
        if "get_identity_context" in names and media is not None:
            def observe_identity(pcm, cancel):
                return self._observe_perception(pcm, bool(resources.get("camera")), cancel)
            if hasattr(media, "perception_provider"):
                media.perception_provider = observe_identity
            else:
                pcm = getattr(media, "perception_pcm", b"")
                media.perception_observation = observe_identity(pcm, cancelled or Event())
                if hasattr(media, "perception_pcm"):
                    media.perception_pcm = b""
        if messages and messages[0].get("role") == "system":
            system, *history = messages
            stable = bool(getattr(runtime.backplane, "stable_native_prefix", False) and media is not None
                          and history and history[-1].get("role") == "user"
                          and isinstance(history[-1].get("content"), str))
            context, current = self._voice_resource_context(resources, directory, observations, names, media,
                                                            stable_prefix=stable)
            if context:
                system = {**system, "content": f"{system['content']}\n\n{context}"}
            if current:
                *earlier, user = history
                evidence = "\n\nCurrent local runtime observations (reported by the device):\n" + current
                history = [*earlier, {**user, "content": user["content"] + evidence}]
            messages = [system, *history]
        if hasattr(media, "audio_observation"):
            definitions = [*definitions, TURN_AUDIO_TOOL]
        can_delegate = media is not None and getattr(runtime.backplane, "live_delegation", False)
        if can_delegate:
            groups = tool_families({item["function"]["name"] for item in definitions}, families)
            definitions = [*definitions, delegation_tool(groups)]
        browser_learning = BrowserLearningTurn(self._browser, self.skills)

        def remember_observed_urls(name, data):
            if name == "web_search":
                browser_learning.remember_urls(data, elements=(("results", "url"),))
            elif name in {"web_fetch", FOLLOW_LINK}:
                browser_learning.remember_urls(data, fields=("url", "final_url"),
                                               elements=(("verified_hops", "url"),))

        if options.get("language", "en") == "en" and hasattr(media, "grounded_task"):
            from .grounded_tasks import GroundedTask

            media.grounded_task = GroundedTask()

        def invoke_dispatch(call, cancelled):
            request = getattr(media, "user_text", None) or messages[-1].get("content", "")
            if call.name == "background_task" and call.arguments.get("action") == "update" and media is not None:
                from dataclasses import replace
                from training_suite.sophon_public_delivery import live_delivery_heard

                if guidance := live_delivery_heard(media):
                    arguments = {**call.arguments, "guidance": guidance[:4000]}
                    result = self.dispatch(replace(call, arguments=arguments), cancelled)
                    return replace(result, call=call)
            if call.name == "delegate":
                if cancelled.is_set():
                    return NativeToolResult(call, "cancelled", None)
                if not can_delegate or not call.arguments["task"].strip():
                    return NativeToolResult(call, "error", {"message": "Give the current task in one sentence."})
                group = call.arguments["family"]
                # Delegation only selects schemas. All effects still require a
                # separate native call validated against the live catalog.
                return NativeToolResult(call, "ok", {
                    "allowlisted_only": True, "family": group, "available_tools": groups.get(group, []),
                    "message": "Continue the task using actual tools and verify the result.",
                })
            if call.name in {"get_identity_context", "remember_person"}:
                from .runtime_observatory import publish_runtime_event
                observation = getattr(media, "perception_observation", None)
                if cancelled.is_set():
                    return NativeToolResult(call, "cancelled", None)
                if observation is None:
                    return NativeToolResult(call, "error", {"error": "no_identity_observation", "message": "Obtain a current camera view or ask the person to speak."})
                if call.name == "get_identity_context":
                    return NativeToolResult(call, "ok", observation.summary())
                try:
                    if not call.arguments.get("consent"):
                        raise ValueError("The person must agree to enrollment")
                    result = self.perception.enroll(observation, call.arguments["name"], call.arguments["modalities"], call.arguments.get("face_index"))
                    publish_runtime_event(self.perception_root, {"event": "identity_enrolled", "status": "ok"})
                    return NativeToolResult(call, "ok", result)
                except (OSError, ValueError, RuntimeError) as error:
                    return NativeToolResult(call, "error", {"error": "identity_enrollment_unavailable", "message": str(error)[:300]})
            if call.name == TURN_AUDIO_OBSERVATION:
                if cancelled.is_set():
                    return NativeToolResult(call, "cancelled", None)
                return NativeToolResult(call, "ok", {
                    "non_speech_sounds": getattr(media, "audio_observation", "")[:OBSERVATION_LIMIT],
                    "scope": "current voice turn",
                })
            if call.name == "computer" and call.arguments.get("action") == "locate_control":
                if cancelled.is_set():
                    return NativeToolResult(call, "cancelled", None)
                locator = getattr(runtime.backplane, "locate_screen_control", None)
                target = call.arguments.get("text")
                if locator is None or not isinstance(target, str) or not target.strip() or call.arguments.get("steps"):
                    return NativeToolResult(call, "error", {"error": "visual_locator_unavailable",
                        "message": "Use locate_control alone with a visible control description, or use the desktop grid."})
                capture = run_computer({"action": "screenshot", "space": call.arguments.get("space")})
                if not capture.get("ok"):
                    return NativeToolResult(call, "error", capture)
                screenshot = capture["screenshot"]
                window = call.arguments.get("window")
                if window and screenshot.get("focused_window") != window:
                    return NativeToolResult(call, "error", {"error": "locator_window_mismatch",
                        "message": "Focus the requested window, then locate the control in it."})
                try:
                    located = locator(screenshot, target, color=call.arguments.get("color"), shape=call.arguments.get("shape"))
                except (RuntimeError, ValueError):
                    if cancelled.is_set():
                        return NativeToolResult(call, "cancelled", None)
                    return NativeToolResult(call, "error", {"error": "visual_locator_failed",
                        "message": "The visual locator did not return a usable point. Try the grid or keyboard focus."})
                return NativeToolResult(call, "ok", {**located, "action": "locate_control", "screenshot": screenshot})
            if not cancelled.is_set() and call.name == "desktop_controls":
                action = call.arguments.get("action")
                url = call.arguments.get("url")
                if (action == "media_open_link" or action == "application_open" and url is not None
                        ) and not browser_learning.grounded_navigation(url, request):
                    error = "media_link_unverified" if action == "media_open_link" else "application_link_unverified"
                    message = "Supply the exact link from a tool observation or the user's request."
                    if action == "application_open":
                        message += " A spoken host and port specify the root HTTP(S) address at that endpoint."
                    return NativeToolResult(call, "error", {"error": error, "retry_mode": "correct_arguments",
                                                            "message": message})
            if call.name == "request_camera_view":
                store_frame = None
                if media is not None:
                    def store_frame(image):
                        if getattr(runtime.backplane, "accepts_camera_frames", False) and hasattr(media, "camera_frame"):
                            media.camera_frame = image
                        observation = getattr(media, "perception_observation", None)
                        if observation is not None and self.perception is not None:
                            jpeg = base64.b64decode(image["image_url"]["url"].split(",", 1)[1], validate=True)
                            self.perception.observe_faces(observation, jpeg)
                            observation.scene_jpeg = jpeg
                            return observation.summary()
                        return None
                return self._camera_result(call, observe, lambda: request, cancelled, store_frame=store_frame,
                                           defer_observation=bool(getattr(runtime.backplane, "accepts_camera_frames", False) and store_frame))
            options_for_call = ({"visible_catalog": (names, families)} if call.name in
                                {"tool_search", "get_portal_capabilities"} else {})
            result = self.dispatch(call, cancelled, learning=browser_learning, **options_for_call)
            if result.status == "ok" and isinstance(result.data, dict):
                remember_observed_urls(call.name, result.data)
            return result

        def dispatch(call, cancelled):
            if tool_observer is None:
                return invoke_dispatch(call, cancelled)
            started = time.monotonic()
            tool_observer(event="tool_dispatch", name=call.name, call_id=call.id)
            result = None
            try:
                result = invoke_dispatch(call, cancelled)
                return result
            finally:
                metadata = {}
                if result is not None and result.status == "error" and isinstance(result.data, dict):
                    code = result.data.get("error")
                    if isinstance(code, str) and code.isidentifier() and len(code) <= 80:
                        metadata["error_type"] = code
                tool_observer(event="tool_dispatch_end", name=call.name, call_id=call.id,
                              status=result.status if result is not None else "interrupted",
                              elapsed_s=round(time.monotonic() - started, 3),
                              **metadata)

        settled = False
        final_text = ""
        for event in runtime.run_committed_turn(
            messages, tools=definitions, dispatch=dispatch, **options,
        ):
            if isinstance(event, NativeAssistantTurn) and event.text and not event.calls and event.disposition != "progress":
                settled = True
                final_text = event.text
            yield event
        if settled and (cancelled is None or not cancelled.is_set()):
            browser_learning.settle()
            observation = getattr(media, "perception_observation", None)
            if observation is not None and self.perception is not None:
                try:
                    request = getattr(media, "user_text", None) or messages[-1].get("content", "")
                    self.perception.remember(observation, f"Caller: {request}\nReply: {final_text}")
                except (OSError, ValueError, RuntimeError):
                    pass
