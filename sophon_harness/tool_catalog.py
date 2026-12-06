"""The shared Phosphor tool discovery, visibility, and instruction contract."""

import re

from .bluetooth import BLUETOOTH_SCAN_TOOL
from .grounded_tasks import CLOCK
from .learned_skills import FOLLOW_LINK, FOLLOW_LINK_SCHEMA
from .news import NEWS_TOOL
from .regex_tools import REGEX_BUILD_TOOL, REGEX_EXAMPLE_TOOL, REGEX_FIELDS_TOOL
from .speak_thinking import SPEAK_THINKING_TOOL, TOOL_NAME as THINKING_TOOL
from .wifi import WIFI_SCAN_TOOL


# Adapter-owned schemas come from discovery. Only names with a harness policy need a row here.
_TOOL_POLICY = {
    "tool_search": ("initial", "repeatable"),
    CLOCK: ("initial", "repeatable", "explicit_read"),
    "get_user_location": ("initial", "repeatable"),
    "get_system_snapshot": ("initial", "repeatable", "explicit_read"),
    "peripheral_inventory": ("initial", "repeatable"),
    "safe_math_eval": ("initial", "repeatable", "explicit_read"),
    "scan_wifi_networks": ("initial", "repeatable", "explicit_read"),
    "get_news_headlines": ("initial", "repeatable"),
    "web_search": ("initial", "repeatable"),
    "web_fetch": ("initial", "repeatable"),
    "request_camera_view": ("initial",),
    "browser_interact": ("initial",),
    "scan_bluetooth_devices": ("initial", "repeatable"),
    FOLLOW_LINK: ("initial",),
    THINKING_TOOL: ("initial",),
    "get_portal_capabilities": ("repeatable",),
    "memory_read": ("repeatable",),
    "memory_search": ("repeatable",),
    "document_search": ("repeatable",),
    "session_search": ("repeatable",),
    "capture_view": ("explicit_read",),
    "shell": ("workspace",),
    "workspace_file": ("workspace",),
    "regex_build": ("workspace",),
    "regex_example": ("workspace",),
    "regex_infer_fields": ("workspace",),
    "regex_save": ("workspace",),
}


def _with_policy(policy):
    return tuple(name for name, flags in _TOOL_POLICY.items() if policy in flags)


CORE_TOOLS = _with_policy("initial")
REPEATABLE_READS = frozenset(_with_policy("repeatable"))
EXPLICIT_READ_TOOLS = frozenset(_with_policy("explicit_read"))
FILE_TOOLS = frozenset(_with_policy("workspace"))

_FUNCTION_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}\Z")
_EXTENSIONS = (
    (NEWS_TOOL, None),
    (SPEAK_THINKING_TOOL, None),
    (REGEX_BUILD_TOOL, None),
    (REGEX_EXAMPLE_TOOL, "workspace_file"),
    (REGEX_FIELDS_TOOL, "workspace_file"),
    (WIFI_SCAN_TOOL, "network_io"),
    (BLUETOOTH_SCAN_TOOL, "bluetooth_io"),
)


def adapter_catalog(discovered):
    """Validate the live or recorded adapter response and register available harness tools."""
    tools = {}
    for definition in discovered:
        function = definition["function"]
        name = function["name"]
        if (definition["type"] != "function" or not _FUNCTION_NAME.fullmatch(name)
                or name in tools or function["parameters"]["type"] != "object"):
            raise ValueError("invalid or duplicate adapter tool definition")
        tools[name] = definition
    if "tool_search" not in tools:
        raise ValueError("the tool API does not expose typed tool discovery")
    for schema, dependency in _EXTENSIONS:
        if dependency is None or dependency in tools:
            tools.setdefault(schema["function"]["name"], schema)
    return tools


def published_tool_definitions(tools, *, promoted_browser_links=False):
    definitions = list(tools.values())
    if promoted_browser_links and "browser_interact" in tools:
        index = list(tools).index("browser_interact")
        browser = definitions[index]
        function = browser["function"]
        link = [] if FOLLOW_LINK in tools else [FOLLOW_LINK_SCHEMA]
        definitions[index:index + 1] = [*link, {**browser, "function": {
            **function, "description": (
                f"For a link named on the current page, use {FOLLOW_LINK}. "
                "Use navigate only with a URL supplied or grounded by a tool result. "
                + function.get("description", "")
            ),
        }}]
    return definitions


TOOL_RECEIPT_GUIDANCE = (
    "Use supplied tools to carry out requested actions on this device. Treat those schemas as executable capabilities. "
    "Check the tool result before reporting an outcome, and use any failure receipt to recover or explain the blocker."
)
CLOCK_GUIDANCE = (
    f"For a current date, time, or time zone, call {CLOCK} during the current turn. A previous answer does not "
    "check the current clock. Use the receipt's formatted_date for the full date, formatted_time for the time, "
    "and formatted_time_with_seconds when seconds were requested. State the requested information once. "
    "Include the timezone or UTC offset when the user asks for it."
)
SPOKEN_PROGRESS_GUIDANCE = (
    f"Use the {THINKING_TOOL} tool when the user asks to change or check the device's spoken progress setting. "
    "Report the state returned by that call. A rejected change requires a matching failure receipt. "
    "When the user asks for an explanation of an answer, give a concise explanation in ordinary speech."
)


def voice_tool_instructions(definitions):
    names = {item["function"]["name"] for item in definitions}
    if not names:
        return ""
    instructions = [TOOL_RECEIPT_GUIDANCE]
    if CLOCK in names:
        instructions.append(CLOCK_GUIDANCE)
    if THINKING_TOOL in names:
        instructions.append(SPOKEN_PROGRESS_GUIDANCE)
    return "\n".join(instructions)
