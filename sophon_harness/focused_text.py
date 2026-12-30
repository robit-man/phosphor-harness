"""Read or select plain text with the Linux accessibility service."""

from __future__ import annotations

from collections import deque
import json
import sys

MAX_TEXT = 16_000
MAX_NODES = 500


def active_windows(atspi):
    desktop = atspi.get_desktop(0)
    active = []
    for index in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(index)
        if app is None:
            continue
        for child in range(app.get_child_count()):
            window = app.get_child_at_index(child)
            if window is not None and window.get_state_set().contains(atspi.StateType.ACTIVE):
                active.append(window)
    return active


def foreground(atspi, *, include_editor=False):
    windows = active_windows(atspi)
    if len(windows) != 1:
        return {}
    window = windows[0]
    app = window.get_application()
    result = {"application": app.get_name(), "title": window.get_name()} if app is not None else {}
    if include_editor:
        try:
            _, node, _, focused = editor(atspi, active=windows)
        except RuntimeError:
            return result
        result["editor"] = {"window": window.get_name(), "role": node.get_role_name(), "focused": focused}
    return result


def editor(atspi, *, active=None):
    if active is None:
        active = active_windows(atspi)
    if len(active) != 1:
        raise RuntimeError("Focus one window before inspecting its editable text.")
    pending = deque(active)
    editable = []
    for _ in range(MAX_NODES):
        if not pending:
            break
        node = pending.popleft()
        if node is None:
            continue
        role = node.get_role()
        if role == atspi.Role.PASSWORD_TEXT:
            continue
        state = node.get_state_set()
        if state.contains(atspi.StateType.EDITABLE) and state.contains(atspi.StateType.SHOWING):
            text = node.get_text_iface()
            if text is not None:
                if state.contains(atspi.StateType.FOCUSED):
                    return active[0], node, text, True
                editable.append((node, text))
                continue
        remaining = max(0, MAX_NODES - len(pending))
        pending.extend(node.get_child_at_index(index) for index in range(min(remaining, node.get_child_count())))
    if not pending and len(editable) == 1:
        node, text = editable[0]
        return active[0], node, text, False
    raise RuntimeError("Focus a visible plain-text editor or field. No unique editable surface was found.")


def inspect(atspi, selection):
    window, node, text, focused = editor(atspi)
    # The proxy also exposes deprecated Accessible methods with the same names.
    text_interface = atspi.Text
    count = text_interface.get_character_count(text)
    content = text_interface.get_text(text, 0, min(count, MAX_TEXT))
    result = {"window": window.get_name(), "role": node.get_role_name(), "focused": focused,
              "text": content, "truncated": count > MAX_TEXT}
    if selection is None:
        return result
    if not selection or count > MAX_TEXT:
        raise RuntimeError("Selection needs nonempty text in an editable field with a readable full document.")
    start = content.find(selection)
    if start < 0 or content.find(selection, start + 1) >= 0:
        raise RuntimeError("Select one exact passage. Include surrounding text to distinguish repeated content.")
    if not focused:
        component = node.get_component_iface()
        if component is None or not component.grab_focus():
            raise RuntimeError("The accessibility service could not focus the editable field.")
    end = start + len(selection)
    if text_interface.get_n_selections(text):
        changed = text_interface.set_selection(text, 0, start, end)
    else:
        changed = text_interface.add_selection(text, start, end)
    selected = text_interface.get_selection(text, 0) if changed else None
    if selected is None or selected.start_offset != start or selected.end_offset != end:
        raise RuntimeError("The editor did not confirm the requested selection.")
    return {"window": window.get_name(), "focused": True, "selected_text": selection, "start": start, "end": end}


def labeled_controls(atspi, label):
    windows = active_windows(atspi)
    if len(windows) != 1:
        return []
    normalized = " ".join(label.casefold().split())
    pending = deque(windows)
    matches = []
    for _ in range(MAX_NODES):
        if not pending:
            return matches
        node = pending.popleft()
        if node is None:
            continue
        state = node.get_state_set()
        if not state.contains(atspi.StateType.SHOWING):
            continue
        name = node.get_name() or ""
        if state.contains(atspi.StateType.SENSITIVE) and " ".join(name.casefold().split()) == normalized:
            action = node.get_action_iface()
            component = node.get_component_iface()
            if action is not None and component is not None:
                names = {action.get_action_name(i).casefold() for i in range(action.get_n_actions())}
                if names & {"click", "press", "activate", "toggle"}:
                    box = component.get_extents(atspi.CoordType.SCREEN)
                    if box.width > 0 and box.height > 0:
                        matches.append({"text": name, "x": box.x + box.width // 2, "y": box.y + box.height // 2})
        remaining = max(0, MAX_NODES - len(pending))
        pending.extend(node.get_child_at_index(i) for i in range(min(remaining, node.get_child_count())))
    return [] if pending else matches


def main():
    try:
        import gi
        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi, GLib
    except (ImportError, ValueError):
        sys.exit("Editable-text inspection needs the system python3-gi and gir1.2-atspi-2.0 packages.")
    Atspi.set_timeout(700, 700)
    try:
        selection = json.load(sys.stdin)
        if isinstance(selection, dict) and selection.get("foreground") is True:
            result = foreground(Atspi, include_editor=selection.get("editor", False))
        elif isinstance(selection, dict):
            result = labeled_controls(Atspi, selection["label"])
        else:
            result = inspect(Atspi, selection)
        print(json.dumps(result, ensure_ascii=False))
    except (GLib.Error, RuntimeError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
