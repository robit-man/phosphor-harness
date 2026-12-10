"""Read or select plain text with the Linux accessibility service."""

from __future__ import annotations

from collections import deque
import json
import sys

MAX_TEXT = 16_000
MAX_NODES = 500


def editor(atspi):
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
    count = text.get_character_count()
    content = text.get_text(0, min(count, MAX_TEXT))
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
    changed = text.set_selection(0, start, end) if text.get_n_selections() else text.add_selection(start, end)
    selected = text.get_selection(0) if changed else None
    if selected is None or selected.start_offset != start or selected.end_offset != end:
        raise RuntimeError("The editor did not confirm the requested selection.")
    return {"window": window.get_name(), "focused": True, "selected_text": selection, "start": start, "end": end}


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
        print(json.dumps(inspect(Atspi, selection), ensure_ascii=False))
    except (GLib.Error, RuntimeError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
