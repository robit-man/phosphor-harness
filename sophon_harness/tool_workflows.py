"""Select procedural guidance and reconstruct progress from native tool evidence."""

from dataclasses import dataclass
import json

from .learned_skills import FOLLOW_LINK
from .tools import CORE_TOOLS


@dataclass(frozen=True)
class ToolWorkflow:
    name: str
    tools: frozenset[str]
    guidance: str


WORKFLOWS = (
    ToolWorkflow("device_discovery", frozenset({
        "peripheral_inventory", "serial_io", "bluetooth_io", "scan_bluetooth_devices",
    }), (
        "For nearby Bluetooth devices, use scan_bluetooth_devices for a fresh observation. "
        "Peripheral inventory describes the host and its known devices. Report the exact advertised label, "
        "which may be customized. Use a matching observed address "
        "for Bluetooth service discovery and an observed UUID for a read. An advertisement establishes "
        "presence only. Use the serial inventory scope for Linux device paths. For serial I/O, use the "
        "observed device path and a baud rate established by device "
        "evidence. A busy or disconnected receipt leaves the requested device operation unverified. "
        "Stop after the requested observation or verified effect and report any remaining blocker."
    )),
    ToolWorkflow("browser_navigation", frozenset({
        "browser_interact", "web_search", "web_fetch", "web_crawl", FOLLOW_LINK,
    }), (
        "The managed Chromium tab is for general web work. For a named or existing browser window use desktop tools. "
        "Use the user's URL or a search result to navigate. Use an element ID from the current rendered "
        "snapshot to act. A snapshot or a visible hyperlink does not by itself establish navigation. "
        "For a requested current-page link, follow it before reporting its destination. If a failed URL "
        "attempt left the requested page, return to the previous page and inspect its links. "
        "When a spoken label is unclear, ask the speaker to confirm an observed label before clicking. "
        "Report a missing link or control if the current snapshot lacks it. "
        "For an ordinary click, confirm the destination from the post-action URL and title. When the receipt already "
        "verified a link effect independently, use only the titles and URLs in its verified hops. "
        "Continue if a later requested hop is missing from that receipt. A rendered "
        "screenshot confirms the captured page. Verify reference facts and current conditions at a source. "
        "Follow linked definitions for dependent facts and preserve any version or platform conditions in the source. "
        "Use the headlines tool for news coverage."
    )),
    ToolWorkflow("desktop_control", frozenset({"computer", "desktop_controls"}), (
        "Use desktop_controls application_status to find an installed app by name or by MIME type, and application_open "
        "to launch an application by its returned ID, with url when a known link should open there. "
        "For the device's default app, use application_open with the URL or MIME type and omit the application field. "
        "Verify the intended window before input. Use window_focus when its ID is available; otherwise inspect the "
        "active screen. Use native_ui when it exposes grounded controls in the intended window. Use computer for "
        "screen input and fresh screenshots. After an action, verify the resulting page or application state there. "
        "Use computer click_text with the exact visible label to click a labeled control. "
        "Use find_text for reported matches if the label is ambiguous. "
        "If several apps are visible, use the intended window's ID from window_status to restrict label search, clicks, or the grid. "
        "For a control identified by an icon or color, use locate_control with its description or use the window grid. "
        "Treat a locator result as an estimate and check the resulting state after clicking. "
        "Use Tab or Shift+Tab to move focus, Enter or Space to activate, and application keyboard shortcuts when useful. "
        "When replacing text in a confirmed field, select the existing text before typing the replacement and verify the result. "
        "When the screen receipt identifies a focused editor, use read_focused_text to inspect it. "
        "Use select_text to select one exact passage. "
        "Type the replacement, save in the editor, and read the text again to verify the edit. "
        "After opening local media or selecting a track, use media_status to check the actual app, media, and playback. "
        "When results mix collections and individual items, use the displayed item types and filters to select what was requested. "
        "When you have an observed media catalog address for the requested item, use desktop_controls with action "
        "media_open_link and the url field to open it in the requested player. Computer open_file takes a local file or folder path. "
        "If the app's search stays empty or mixes similarly named items, use web_search to find a catalog address. "
        "Continue in the requested app and verify the displayed item and playback. "
        "For currently playing media, trust the player's album and track metadata over the page the app is displaying. "
        "Keep requested playback settings that media_status already confirms. If another item is playing while the "
        "intended collection is open, use that collection's own Play control to start it. "
        "Use media_play if the requested file is loaded and paused. Use media_shuffle to set shuffle and verify it. "
        "Use the desktop's reported tiling shortcuts with the intended window focused, or use window_place. "
        "Verify the resulting window geometry with window_status. "
        "A failed click does not change focus. Inspect the target or use a keyboard shortcut to focus it before typing. "
        "Retain completed steps and use the latest receipt to recover from a failure. "
        "Use diagnostics to answer questions about recent input failures. "
        "Verify the requested change on the resulting screen before reporting success."
    )),
)


def _label(value):
    return value if isinstance(value, str) and len(value) <= 48 and value.isascii() and value.isidentifier() else None


def _player_evidence(player):
    fields = ("id", "player", "title", "previous_title", "album", "playback", "shuffle")
    evidence = {key: value for key in fields if
                isinstance(value := player.get(key), str) and len(value) <= 200 or type(value) is bool}
    artists = player.get("artists")
    if isinstance(artists, list):
        evidence["artists"] = [artist[:120] for artist in artists[:4] if isinstance(artist, str)]
    return evidence


def tool_evidence(turn):
    """Extract bounded task state from matched native calls and results."""
    calls = {}
    outcomes = []
    for message in turn:
        if message["role"] == "assistant":
            calls.update({call["id"]: call["function"] for call in message.get("tool_calls", ())
                          if "id" in call and "function" in call})
        if message["role"] != "tool":
            continue
        call = calls.get(message.get("tool_call_id"))
        if call is None or call["name"] != message.get("name"):
            continue
        try:
            envelope = json.loads(message["content"])
        except (TypeError, ValueError):
            continue
        if not isinstance(envelope, dict) or envelope.get("status") not in ("ok", "error", "cancelled"):
            continue
        result = envelope.get("data")
        step = {"tool": call["name"], "status": envelope["status"]}
        arguments = call.get("arguments")
        if isinstance(arguments, dict) and (action := _label(arguments.get("action") or arguments.get("scope"))):
            step["action"] = action
        if isinstance(result, dict):
            if call["name"] == FOLLOW_LINK and isinstance(hops := result.get("verified_hops"), list):
                step["verified_hops"] = len(hops)
            for field in ("error", "cause", "failed_action", "backend", "retry_mode", "status"):
                if value := _label(result.get(field)):
                    step["result_status" if field == "status" else field] = value
            for field in ("path", "destination", "full_output", "final_url", "player", "title", "album", "playback_status"):
                value = result.get(field)
                if isinstance(value, str) and 0 < len(value) <= 280:
                    step[field] = value
            for field in ("effect_verified", "filesystem_change_verified", "shuffle"):
                if type(result.get(field)) is bool:
                    step[field] = result[field]
            if call["name"] == "desktop_controls":
                if isinstance(players := result.get("players"), list):
                    step["players"] = [_player_evidence(player) for player in players[:3] if isinstance(player, dict)]
                elif result.get("player"):
                    step["player_state"] = _player_evidence(result)
            if call["name"] == "web_fetch" and result.get("section_found") is True:
                for key in ("url", "section_fragment", "content"):
                    if isinstance(value := result.get(key), str):
                        step[key] = value[:520]
            if type(result.get("matching_count")) is int:
                step["matching_count"] = result["matching_count"]
            if envelope["status"] == "ok" and result.get("skill_effect_verified") is True:
                step["skill_effect_verified"] = True
                if (call["name"] == FOLLOW_LINK and result.get("final_action") is True
                        and isinstance(arguments, dict) and arguments.get("final_action") is True):
                    step["final_action"] = True
            if call["name"] == "browser_interact" and result.get("rendered") is True:
                step["rendered"] = True
                if type(result.get("http_status")) is int:
                    step["http_status"] = result["http_status"]
                if isinstance(elements := result.get("elements"), list):
                    step["observed_controls"] = len(elements)
                if isinstance(receipt := result.get("action_receipt"), dict):
                    if actual_action := _label(receipt.get("action")):
                        step["observed_action"] = actual_action
        outcomes.append(step)
    return outcomes


def workflow_context(turn, allowed, requested):
    """Return guidance and compact native evidence for this committed turn."""
    available = {definition["function"]["name"] for definition in allowed}
    outcomes = tool_evidence(turn)
    relevant = (available - set(CORE_TOOLS)) | requested | {step["tool"] for step in outcomes}
    workflows = tuple(workflow for workflow in WORKFLOWS if workflow.tools & relevant & available)
    return workflows, outcomes[-8:]


def receipt_progress(turn):
    """Count observed results and repeated unchanged evidence, keeping the plan native."""
    calls = {}
    observations = set()
    inspection_outputs = set()
    counts = {'successful': 0, 'errors': 0, 'unchanged_repeats': 0}
    for message in turn:
        if message.get('role') == 'assistant':
            calls.update((call['id'], call['function']) for call in message.get('tool_calls', ())
                         if 'id' in call and 'function' in call)
            continue
        if message.get('role') != 'tool':
            continue
        call = calls.get(message.get('tool_call_id'))
        if not call or call.get('name') != message.get('name'):
            continue
        try:
            envelope = json.loads(message['content'])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(envelope, dict) or envelope.get('status') not in {'ok', 'error'}:
            continue
        status = envelope['status']
        counts['successful' if status == 'ok' else 'errors'] += 1
        data = envelope.get('data')
        if not isinstance(data, dict):
            continue
        inspection_output = None
        if call['name'] == 'shell':
            # File artifact paths and timing metadata differ between otherwise
            # identical inspections. Keep the actual process result and effects.
            effect = data.get('effect_receipt', {})
            if isinstance(effect, dict) and effect.get('filesystem_change_verified') is True:
                continue
            inspection = data.get('intent') == 'inspect'
            data = {key: data[key] for key in ('stdout', 'stderr', 'exit_code', 'timed_out', 'error') if key in data}
            if inspection and len(str(data.get('stdout', '')) + str(data.get('stderr', ''))) >= 64:
                inspection_output = json.dumps([status, data], sort_keys=True, ensure_ascii=False)
        elif data.get('effect_verified') is True or data.get('task_progress') is True:
            continue
        identity = json.dumps([call, status, data], sort_keys=True, ensure_ascii=False)
        if identity in observations or (inspection_output is not None and inspection_output in inspection_outputs):
            counts['unchanged_repeats'] += 1
        observations.add(identity)
        if inspection_output is not None:
            inspection_outputs.add(inspection_output)
    return counts
