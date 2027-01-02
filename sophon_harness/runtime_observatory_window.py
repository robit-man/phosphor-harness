"""Native amber activity scope for the Phosphor tray."""

from collections import Counter, deque
from pathlib import Path
import json
import math
import re
import subprocess
import sys
from threading import Thread
import time
from urllib.request import urlopen

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import GLib, Gtk, Gdk, Pango, PangoCairo

if __package__:
    from .control import write_file
    from .desktop_memory import request_memory
    from .runtime_observatory import CHANNELS, cpu_counters, gpu_utilization, memory_available, read_events, time_position, TIME_WINDOWS, annotation_life, event_intervals, prism_backend_events, prism_speech_events, publish_runtime_event, event_packet, scope_color, DEFAULT_HUE
else:
    from control import write_file
    from desktop_memory import request_memory
    from runtime_observatory import CHANNELS, cpu_counters, gpu_utilization, memory_available, read_events, time_position, TIME_WINDOWS, annotation_life, event_intervals, prism_backend_events, prism_speech_events, publish_runtime_event, event_packet, scope_color, DEFAULT_HUE


BASE_PALETTE = ((1, .74, .24), (1, .93, .48), (.74, .45, .16), (.44, .24, .09), (.017, .010, .009))
AMBER, HOT, MUTED, EDGE, BLACK = BASE_PALETTE
HUE = DEFAULT_HUE
FONT = "Departure Mono"
LABEL_LINES = 5
CSS = b"""
window.phosphor-observatory, .phosphor-observatory box, .phosphor-observatory grid,
.phosphor-observatory scrolledwindow, .phosphor-observatory viewport, .phosphor-observatory list {
  background: #050302; color: #ffb63d; font-family: 'Departure Mono', monospace;
}
.phosphor-observatory headerbar { background: #110906; color: #ffb63d; border-bottom: 1px solid #79340c; }
.phosphor-observatory headerbar .title { color: #ffb63d; }
.phosphor-observatory label { color: #ffb63d; text-shadow: 0 0 3px alpha(#ffb63d, .18); }
.phosphor-observatory button, .phosphor-observatory combobox button {
  color: #ffb63d; background: #110906; border: 1px solid #c07024; border-radius: 3px; box-shadow: 0 0 4px alpha(#ffb63d, .15); text-shadow: 0 0 3px alpha(#ffb63d, .18);
}
.phosphor-observatory button:checked, .phosphor-observatory button:hover { background: #321505; color: #ffe98a; }
.phosphor-observatory button:focus, .phosphor-observatory combobox:focus,
.phosphor-observatory flowboxchild:focus, .phosphor-observatory row:focus {
  outline-style: none; outline-width: 0; box-shadow: none;
}
.phosphor-observatory .scope-small { font-size: 10px; color: #dfac5a; }
.phosphor-observatory .scope-value { font-size: 15px; color: #ffe98a; }
.phosphor-observatory .scope-card { border: 1px solid #a75c20; border-radius: 3px; padding: 7px; background: #110906; box-shadow: 0 0 5px alpha(#ffb63d, .17); }
.phosphor-observatory .scope-packet { border: 1px solid #a75c20; border-radius: 3px; padding: 8px; box-shadow: 0 0 5px alpha(#ffb63d, .17); }
.phosphor-observatory row { background: #110906; color: #ffb63d; border: 1px solid #744018; border-radius: 3px; box-shadow: 0 0 4px alpha(#ffb63d, .12); }
.phosphor-observatory row:selected { background: #301605; color: #ffe98a; }
.phosphor-observatory paned > separator, .phosphor-observatory paned > separator:hover,
.phosphor-observatory paned > separator:active {
  background: transparent; background-image: none; border: none; box-shadow: none;
}
"""


def apply_scope_hue(hue):
    global AMBER, HOT, MUTED, EDGE, BLACK, HUE
    HUE = hue
    AMBER, HOT, MUTED, EDGE, BLACK = (scope_color(rgb, hue) for rgb in BASE_PALETTE)

    def recolor(match):
        value = match.group()[1:]
        rgb = tuple(int(value[index:index + 2], 16) / 255 for index in (0, 2, 4))
        return "#" + "".join(f"{round(component * 255):02x}" for component in scope_color(rgb, hue))
    return re.sub(r"#[0-9a-fA-F]{6}", recolor, CSS.decode()).encode()


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def unit_state(unit):
    try:
        result = subprocess.run(["systemctl", "--user", "show", "-p", "ActiveState", "--value", unit],
                                capture_output=True, text=True, timeout=2, check=False)
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


_OBSERVED_UNITS = {}
_OBSERVED_MEMORY = {}


def snapshot(root):
    active = unit_state("phosphor.service")
    model = read_json(root / "selection.json", {}).get("model", "phosphor")
    installed = read_json(root / "installed.json", {}).get("version", "—")
    phase = read_json(root / "state/voice-activity.json", {}).get("phase", "waiting") if active == "active" else active
    managed = read_json(root / "state/managed-prism-backend.json", {}).get("service", "")
    backend = unit_state(managed) if managed == "phosphor-prism-backend.service" else active
    units = {"phosphor.service": active, "phosphor-tray.service": unit_state("phosphor-tray.service"),
             "phosphor-update.service": unit_state("phosphor-update.service")}
    if managed == "phosphor-prism-backend.service":
        units[managed] = backend
        units["phosphor-prism-portal.service"] = unit_state("phosphor-prism-portal.service")
    for unit, state in units.items():
        key = (str(root), unit)
        if _OBSERVED_UNITS.get(key) != state:
            _OBSERVED_UNITS[key] = state
            publish_runtime_event(root, {"event": "system_service_state", "unit": unit, "status": state})
    context = None
    if active == "active" and model == "phosphor":
        try:
            with urlopen("http://127.0.0.1:18215/props", timeout=.6) as reply:
                context = json.load(reply)["default_generation_settings"]["n_ctx"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if active == "active" or backend == "active":
        try:
            memory = request_memory(root)
            status = ("consolidating" if memory.get("encoding_active") else "enabled") if memory.get("enabled") else "disabled"
            facts = {key: memory[key] for key in ("episodes", "facts", "pending", "active_facts", "vectors")
                     if key in memory}
            idle = memory.get("idle_power") or {}
            state = {"status": status, "encoding_active": bool(memory.get("encoding_active")),
                     "policy": idle.get("mode"), "battery_percent": idle.get("battery_percent"),
                     "error_code": memory.get("last_encoding_error"), **facts}
            if _OBSERVED_MEMORY.get(str(root)) != state:
                _OBSERVED_MEMORY[str(root)] = state
                publish_runtime_event(root, {"event": "memory_status_observed", **state})
        except (OSError, ValueError, KeyError, TypeError):
            # The portal can be starting or intentionally unavailable.
            pass
    events = read_events(root, include_journal=True, include_details=True)
    marker = root / "state/dreaming.active"
    if active == "active" and marker.is_file() and not any(
            interval["channel"] == "MEMORY" and interval["end"] is None for interval in event_intervals(events)):
        try:
            stamp = marker.stat().st_mtime
            events.append(event_packet({"event": "memory_encoding_started", "phase": "start",
                                        "activity_id": f"memory-marker-{round(stamp * 1000000)}"}, stamp))
        except OSError:
            pass
    if model == "prism" and managed == "phosphor-prism-backend.service":
        events.extend(prism_backend_events(root))
        events.extend(prism_speech_events(root))
        events.sort(key=lambda item: item["time"])
        context = next((event.get("prompt_tokens") for event in reversed(events)
                        if event.get("origin") == "prism_backend" and event.get("prompt_tokens") is not None), None)
    return {"active": active, "phase": phase, "backend": backend, "model": model,
            "version": installed, "context": context, "events": events,
            "cpu": cpu_counters(), "gpu": gpu_utilization(), "memory": memory_available()}


def text(ctx, x, y, value, size=12, color=None):
    color = AMBER if color is None else color
    ctx.select_font_face(FONT)
    ctx.set_font_size(size)
    ctx.move_to(x, y)
    ctx.text_path(value)
    ctx.set_source_rgba(*color, .13)
    ctx.set_line_width(1.5)
    ctx.stroke_preserve()
    ctx.set_source_rgb(*color)
    ctx.fill()


def line(ctx, x1, y1, x2, y2, color=None, width=1):
    color = EDGE if color is None else color
    ctx.move_to(x1, y1)
    ctx.line_to(x2, y2)
    ctx.set_source_rgba(*color, .14)
    ctx.set_line_width(width + 3)
    ctx.stroke_preserve()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(width)
    ctx.stroke()


def rounded_rectangle(ctx, x, y, width, height, radius=3):
    radius = min(radius, width / 2, height / 2)
    ctx.new_sub_path()
    ctx.arc(x + width - radius, y + radius, radius, -math.pi / 2, 0)
    ctx.arc(x + width - radius, y + height - radius, radius, 0, math.pi / 2)
    ctx.arc(x + radius, y + height - radius, radius, math.pi / 2, math.pi)
    ctx.arc(x + radius, y + radius, radius, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def rounded_polyline(ctx, points, radius=3, *, closed=False, sharp=()):
    """Round a polyline's elbows while leaving selected mating points sharp."""
    def corner(previous, current, following, index):
        x, y = current
        incoming = math.hypot(x - previous[0], y - previous[1])
        outgoing = math.hypot(following[0] - x, following[1] - y)
        size = 0 if index in sharp else min(radius, incoming / 2, outgoing / 2)
        if not size:
            return current, current
        return ((x + (previous[0] - x) * size / incoming, y + (previous[1] - y) * size / incoming),
                (x + (following[0] - x) * size / outgoing, y + (following[1] - y) * size / outgoing))

    ctx.new_sub_path()
    if closed:
        first, _ = corner(points[-1], points[0], points[1], 0)
        ctx.move_to(*first)
        indices = range(len(points))
    else:
        ctx.move_to(*points[0])
        indices = range(1, len(points) - 1)
    for i in indices:
        current = points[i]
        a, b = corner(points[(i - 1) % len(points)], current, points[(i + 1) % len(points)], i)
        ctx.line_to(*a)
        if a != b:
            ctx.curve_to(a[0] + (current[0] - a[0]) * 2 / 3, a[1] + (current[1] - a[1]) * 2 / 3,
                         b[0] + (current[0] - b[0]) * 2 / 3, b[1] + (current[1] - b[1]) * 2 / 3, *b)
    if closed:
        ctx.close_path()
    else:
        ctx.line_to(*points[-1])


def draw_interval(ctx, x0, x1, y, closed, opacity, birth=1):
    width, height = max(3, x1 - x0), max(1, 17 * birth)
    top, bottom = y - height / 2, y + height / 2
    tip = x0 + width
    chamfer = min(height / 2, width / 2)
    outline = [(x0, top), (tip - chamfer, top), (tip, y), (tip - chamfer, bottom), (x0, bottom)]
    def shape():
        if closed:
            rounded_rectangle(ctx, x0, top, width, height, 3)
        else:
            rounded_polyline(ctx, outline, closed=True, sharp=(2,))

    ctx.save()
    shape()
    ctx.set_source_rgba(*AMBER, .20 * opacity)
    ctx.fill_preserve()
    ctx.clip()
    ctx.set_source_rgba(*AMBER, .60 * opacity)
    ctx.set_line_width(.8)
    for offset in range(-math.ceil(height), math.ceil(width + height), 7):
        ctx.move_to(x0 + offset, bottom)
        ctx.line_to(x0 + offset + height, top)
    ctx.stroke()
    ctx.restore()
    ctx.set_source_rgba(*HOT, opacity)
    ctx.set_line_width(1)
    # Active packets mate with the right rail through a sharp chamfer. A
    # recorded completion changes that leading edge to the normal flat border.
    shape()
    ctx.set_source_rgba(*HOT, .15 * opacity)
    ctx.set_line_width(4)
    ctx.stroke_preserve()
    ctx.set_source_rgba(*HOT, opacity)
    ctx.set_line_width(1)
    ctx.stroke()


def elastic_birth(age):
    if age <= 0:
        return 0
    return max(0, min(1.12, 1 - math.exp(-age * 8) * math.cos(age * 13)))


def branch(ctx, anchor_x, anchor_y, edge_x, middle_y, opacity):
    # Join the diagonal branch to a horizontal rail through a small rounded elbow.
    dx, dy = edge_x - anchor_x, middle_y - anchor_y
    direction = 1 if dx >= 0 else -1
    elbow_x = anchor_x + direction * min(abs(dy), max(0, abs(dx) - 5))
    diagonal = math.hypot(elbow_x - anchor_x, dy)
    horizontal = abs(edge_x - elbow_x)
    radius = min(3, diagonal / 2, horizontal / 2)
    ctx.set_source_rgba(*AMBER, opacity * .78)
    ctx.set_line_width(.9)
    ctx.move_to(anchor_x, anchor_y)
    if diagonal > 0 and radius > 0:
        ax = elbow_x - (elbow_x - anchor_x) / diagonal * radius
        ay = middle_y - dy / diagonal * radius
        bx = elbow_x + direction * radius
        ctx.line_to(ax, ay)
        ctx.curve_to(ax + (elbow_x - ax) * 2 / 3, ay + (middle_y - ay) * 2 / 3,
                     bx + (elbow_x - bx) * 2 / 3, middle_y, bx, middle_y)
    else:
        ctx.line_to(elbow_x, middle_y)
    ctx.line_to(edge_x, middle_y)
    ctx.stroke()


COMPACT_LABELS = {
    "speech_detected": "HEARING", "client.speech_detected": "HEARING", "draft_started": "DRAFT",
    "input.staged": "STAGED", "input.committed": "COMMIT", "turn_committed": "COMMIT",
    "voice_transcript": "HEARD", "voice_played": "SPOKEN", "voice_model_started": "MODEL", "voice_model_timing": "MODEL",
    "tool_dispatch": "TOOL", "tool_dispatch_end": "RETURN", "response.tool.call": "TOOL",
    "tool.result": "RETURN", "tool_result": "RETURN", "response.text.final": "REPLY",
    "response.text.progress": "UPDATE", "voice_progress_prepared": "UPDATE",
    "response.speech.segment_done": "UPDATE END", "voice_progress_segment_done": "UPDATE END",
    "voice_reply_prepared": "REPLY", "client.first_pcm_received": "PCM RX", "first_generated_pcm": "PCM GEN",
    "first_non_silent_pcm": "PCM OUT", "client.playback_opened": "PLAY", "client.playback_drained": "DRAIN",
    "client.playback_aborted": "ABORT", "response.done": "DONE", "turn_complete": "DONE", "turn_ignored": "IGNORED",
    "response.cancel": "CANCEL", "barge_in": "INTERRUPT", "turn_failed": "FAIL", "voice_speech_failed": "SPEECH FAIL", "task_resumed": "RESUME",
    "interruption_disposition": "DECISION", "listening": "LISTEN", "voice_ready": "READY",
}


def description(packet):
    kind = packet["event"]
    event = {"voice_transcript": "Recognized speech", "voice_played": "Spoken response",
             "memory_consolidation_finished": "Memory consolidation",
             "memory_dmn_finished": "Memory reflection"}.get(kind, kind.replace("_", " ").replace(".", " "))
    fragments = [packet.get("stage") or packet.get("name") or packet.get("unit") or ", ".join(packet.get("names", [])),
                 packet.get("action"), packet.get("decision"), packet.get("status"), packet.get("error_type")]
    if kind == "voice_transcript" and packet.get("character_count") == 0:
        fragments.append("No words recognized")
    for key, label in (("event_id", "source event"), ("cycle_count", "cycles"), ("goal_count", "goals"),
                       ("archive_count", "archive entries")):
        if key in packet:
            fragments.append(f'{label} {packet[key]}')
    if "pending" in packet:
        fragments.append(f'{packet["pending"]} pending')
    if "facts" in packet:
        fragments.append(f'{packet["facts"]} facts')
    if packet.get("occurrences", 1) > 1:
        fragments.append(f'×{packet["occurrences"]}')
    if "elapsed_s" in packet:
        fragments.append(f'{packet["elapsed_s"]:.2f}s')
    if "after_turn_commit_s" in packet:
        fragments.append(f'{packet["after_turn_commit_s"]:.2f}s from commit')
    if packet.get("detail"):
        fragments.append(packet["detail"])
    return " · ".join([event, *(str(value) for value in fragments if value)])


def wrapped_label(text, *, selectable=False):
    label = Gtk.Label(label=text, xalign=0, yalign=0, wrap=True, selectable=selectable)
    label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
    label.set_ellipsize(Pango.EllipsizeMode.END)
    label.set_lines(LABEL_LINES)
    return label


def callout_layout(widget, label, width):
    layout = widget.create_pango_layout(label)
    layout.set_font_description(Pango.FontDescription(f"{FONT} 7"))
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    layout.set_ellipsize(Pango.EllipsizeMode.END)
    layout.set_height(-LABEL_LINES)
    layout.set_width(max(1, int(width - 12)) * Pango.SCALE)
    return layout


class ObservatoryWindow(Gtk.ApplicationWindow):
    def __init__(self, app, root):
        super().__init__(application=app, title="Phosphor Observatory")
        self.root = root
        self.set_icon_from_file(str(Path(__file__).with_name("observatory-icon.png")))
        self.set_default_size(1080, 745)
        self.set_size_request(530, 430)
        self.set_resizable(True)
        self.fullscreen_active = False
        self.get_style_context().add_class("phosphor-observatory")
        self.provider = Gtk.CssProvider()
        saved_hue = read_json(root / "observatory.json", {}).get("hue", DEFAULT_HUE)
        self.hue = saved_hue if type(saved_hue) is int and 0 <= saved_hue < 360 else DEFAULT_HUE
        self.provider.load_from_data(apply_scope_hue(self.hue))
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), self.provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.events = []
        self.resource_trace = deque(maxlen=90)
        self.previous_cpu = None
        self.period = 300
        self.now = time.time()
        self.paused = False
        self.working = False
        self.closed = False
        self.filters = set(CHANNELS)
        self.last_render = None
        self.packet_page = 0
        self.packet_page_size = 70
        self.callouts = {}
        self.hover_point = None
        self.last_frame = time.monotonic()
        self.pane_animation = None
        root_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=13, margin=18)
        self.add(root_box)
        cards = Gtk.FlowBox(selection_mode=Gtk.SelectionMode.NONE, homogeneous=True,
                            column_spacing=8, row_spacing=6, min_children_per_line=2, max_children_per_line=5)
        self.labels = {}
        self.captions = {}
        for label in ("VOICE LOOP", "BACKPLANE", "CONTEXT", "FIRST SPEAKER PCM", "MEM AVAILABLE"):
            card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            card.get_style_context().add_class("scope-card")
            caption = Gtk.Label(label=label, xalign=0)
            caption.get_style_context().add_class("scope-small")
            value = Gtk.Label(label="—", xalign=0)
            value.get_style_context().add_class("scope-value")
            card.pack_start(caption, False, False, 0)
            card.pack_start(value, False, False, 0)
            cards.add(card)
            self.labels[label] = value
            self.captions[label] = caption
        root_box.pack_start(cards, False, False, 0)
        controls = Gtk.FlowBox(selection_mode=Gtk.SelectionMode.NONE, homogeneous=False,
                               column_spacing=5, row_spacing=5, min_children_per_line=2, max_children_per_line=12)
        all_button = Gtk.Button(label="ALL")
        all_button.connect("clicked", lambda *_: self.enable_all())
        controls.add(all_button)
        self.toggles = {}
        for channel in CHANNELS:
            toggle = Gtk.ToggleButton(label=channel, active=True)
            toggle.connect("toggled", self.toggle_channel, channel)
            controls.add(toggle)
            self.toggles[channel] = toggle
        self.pause_button = Gtk.ToggleButton(label="Ⅱ")
        self.pause_button.set_tooltip_text("Pause or resume display")
        self.pause_button.connect("toggled", self.toggle_pause)
        controls.add(self.pause_button)
        duration = Gtk.ComboBoxText()
        for seconds in (60, 300, 600, 900):
            duration.append(str(seconds), f"{seconds // 60} MIN")
        duration.set_active_id("300")
        duration.connect("changed", self.change_period)
        controls.add(duration)
        self.fullscreen_button = Gtk.Button(label="FULL")
        self.fullscreen_button.set_tooltip_text("Toggle fullscreen (F11, Escape)")
        self.fullscreen_button.connect("clicked", lambda *_: self.toggle_fullscreen())
        controls.add(self.fullscreen_button)
        self.packets_button = Gtk.ToggleButton(label="PACKETS 000")
        self.packets_button.set_tooltip_text("Expand or collapse recorded packet details")
        self.packets_button.connect("toggled", self.toggle_packets)
        controls.add(self.packets_button)
        hue_button = Gtk.MenuButton(label="HUE")
        hue_button.set_tooltip_text("Choose the Observatory hue")
        hue_menu = Gtk.Popover.new(hue_button)
        hue_body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=12)
        hue_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 359, 1)
        hue_scale.set_size_request(220, -1)
        hue_scale.set_digits(0)
        hue_scale.set_value(self.hue)
        hue_scale.connect("value-changed", self.change_hue)
        hue_body.pack_start(hue_scale, True, True, 0)
        reset_hue = Gtk.Button(label="DEFAULT PHOSPHOR")
        reset_hue.connect("clicked", lambda *_: hue_scale.set_value(DEFAULT_HUE))
        hue_body.pack_start(reset_hue, False, False, 0)
        hue_menu.add(hue_body)
        hue_body.show_all()
        hue_button.set_popover(hue_menu)
        controls.add(hue_button)
        self.connect("key-press-event", self.key_press)
        self.connect("window-state-event", self.window_state)
        root_box.pack_start(controls, False, False, 0)
        split = self.split = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL, wide_handle=True)
        self.scope = Gtk.DrawingArea()
        self.scope.set_size_request(280, 230)
        self.scope.connect("draw", self.draw_scope)
        self.scope.add_events(Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.POINTER_MOTION_MASK | Gdk.EventMask.LEAVE_NOTIFY_MASK)
        self.scope.connect("button-press-event", self.select_trace)
        self.scope.connect("motion-notify-event", self.hover_motion)
        self.scope.connect("leave-notify-event", self.hover_leave)
        split.pack1(self.scope, resize=True, shrink=False)
        packet = self.packet_panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin_start=10)
        packet.set_no_show_all(True)
        packet.get_style_context().add_class("scope-packet")
        packet.set_size_request(190, -1)
        packet_nav = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.packet_heading = Gtk.Label(label="PACKETS", xalign=0)
        packet_nav.pack_start(self.packet_heading, True, True, 0)
        self.newer_packets = Gtk.Button(label="‹")
        self.newer_packets.set_tooltip_text("Newer packets")
        self.newer_packets.connect("clicked", lambda *_: self.change_packet_page(-1))
        packet_nav.pack_start(self.newer_packets, False, False, 0)
        self.older_packets = Gtk.Button(label="›")
        self.older_packets.set_tooltip_text("Older packets")
        self.older_packets.connect("clicked", lambda *_: self.change_packet_page(1))
        packet_nav.pack_start(self.older_packets, False, False, 0)
        packet.pack_start(packet_nav, False, False, 0)
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.packet_list = Gtk.ListBox(selection_mode=Gtk.SelectionMode.SINGLE)
        self.packet_list.connect("row-selected", self.packet_selected)
        scroll.add(self.packet_list)
        packet.pack_start(scroll, True, True, 0)
        self.detail = wrapped_label("Select a recorded packet", selectable=True)
        self.detail.get_style_context().add_class("scope-small")
        packet.pack_start(self.detail, False, False, 0)
        split.pack2(packet, resize=False, shrink=True)
        root_box.pack_start(split, True, True, 0)
        self.resources = Gtk.DrawingArea()
        self.resources.set_size_request(-1, 82)
        self.resources.connect("draw", self.draw_resources)
        root_box.pack_start(self.resources, False, False, 0)
        self.footer = Gtk.Label(label="Reading local runtime…", xalign=0)
        self.footer.get_style_context().add_class("scope-small")
        root_box.pack_start(self.footer, False, False, 0)
        self.connect("map-event", self.on_native_map)
        self.connect("destroy", self.on_close)
        self.timer = GLib.timeout_add_seconds(2, self.refresh)
        self.animation = GLib.timeout_add(40, self.animate)
        self.refresh()

    def change_hue(self, scale):
        self.hue = round(scale.get_value())
        self.provider.load_from_data(apply_scope_hue(self.hue))
        try:
            write_file(self.root / "observatory.json", json.dumps({"hue": self.hue}) + "\n")
        except OSError:
            pass
        self.scope.queue_draw()
        self.resources.queue_draw()

    def show_observatory(self):
        if self.get_visible():
            self.deiconify()
        else:
            self.show_all()
        timestamp = Gtk.get_current_event_time()
        # Status notifier activation arrives over D-Bus without a GTK input event.
        # Obtain an X server timestamp so X11 window managers can honor activation.
        if timestamp == Gdk.CURRENT_TIME:
            try:
                from gi.repository import GdkX11
                window = self.get_window()
                if isinstance(window, GdkX11.X11Window):
                    timestamp = GdkX11.x11_get_server_time(window)
            except (ImportError, ValueError):
                pass
        self.present_with_time(timestamp)

    def on_native_map(self, _window, _event):
        print("Phosphor Observatory native window mapped", flush=True)
        return False

    def on_close(self, _window):
        self.closed = True
        GLib.source_remove(self.timer)
        GLib.source_remove(self.animation)
        if self.pane_animation is not None:
            GLib.source_remove(self.pane_animation)
            self.pane_animation = None

    def animate(self):
        if self.closed:
            return False
        if not self.paused and Gtk.Settings.get_default().get_property("gtk-enable-animations"):
            self.now = time.time()
            self.scope.queue_draw()
        return True

    def window_state(self, _window, event):
        self.fullscreen_active = bool(event.new_window_state & Gdk.WindowState.FULLSCREEN)
        self.fullscreen_button.set_label("EXIT FULL" if self.fullscreen_active else "FULL")
        return False

    def toggle_fullscreen(self):
        if self.fullscreen_active:
            self.unfullscreen()
        else:
            self.fullscreen()

    def key_press(self, _widget, event):
        if event.keyval == Gdk.KEY_F11:
            self.toggle_fullscreen()
            return True
        if event.keyval == Gdk.KEY_Escape and self.fullscreen_active:
            self.unfullscreen()
            return True
        return False

    def toggle_packets(self, button):
        expanded = button.get_active()
        if self.pane_animation is not None:
            GLib.source_remove(self.pane_animation)
            self.pane_animation = None
        width = max(1, self.split.get_allocated_width())
        initial = self.split.get_position() / width if self.packet_panel.get_visible() else 1.0
        if expanded:
            self.packet_panel.set_no_show_all(False)
            self.packet_panel.show_all()
            self.split.set_position(round(width * initial))
        started = time.monotonic()
        duration = .28 if Gtk.Settings.get_default().get_property("gtk-enable-animations") else 0

        def frame():
            proportion = min(1, (time.monotonic() - started) / duration) if duration else 1
            eased = proportion * proportion * (3 - 2 * proportion)
            current_width = max(1, self.split.get_allocated_width())
            target = max(280 / current_width, .67) if expanded else 1.0
            self.split.set_position(round(current_width * (initial + (target - initial) * eased)))
            self.scope.queue_draw()
            if proportion < 1:
                return True
            if not expanded:
                self.packet_panel.hide()
                self.packet_panel.set_no_show_all(True)
            self.pane_animation = None
            return False

        if duration:
            self.pane_animation = GLib.timeout_add(16, frame)
        else:
            frame()

    def hover_motion(self, _widget, event):
        self.hover_point = (event.x, event.y)
        self.scope.queue_draw()
        return False

    def hover_leave(self, _widget, _event):
        self.hover_point = None
        self.scope.queue_draw()
        return False

    def select_trace(self, widget, event):
        left, right, top, bottom = 93, widget.get_allocated_width() - 58, 30, widget.get_allocated_height() - 30
        if not (left <= event.x <= right and top <= event.y <= bottom):
            return False
        channel = CHANNELS[min(len(CHANNELS) - 1, int((event.y - top) / (bottom - top) * len(CHANNELS)))]
        packets = [packet for packet in self.visible_events() if packet["channel"] == channel]
        if not packets:
            return False
        def distance(packet):
            return abs(left + (right - left) * time_position(self.now - packet["time"], self.period) - event.x)
        selected = min(packets, key=distance)
        if distance(selected) > 12:
            return False
        self.packets_button.set_active(True)
        visible = self.visible_events()
        self.packet_page = (len(visible) - 1 - visible.index(selected)) // self.packet_page_size
        self.render_packets()
        for row in self.packet_list.get_children():
            if row.packet == selected:
                self.packet_list.select_row(row)
                break
        else:
            self.detail.set_text(description(selected))
        return True

    def enable_all(self):
        enabled = self.filters != set(CHANNELS)
        for toggle in self.toggles.values():
            toggle.set_active(enabled)

    def toggle_channel(self, button, channel):
        if button.get_active():
            self.filters.add(channel)
        else:
            self.filters.discard(channel)
        self.render_packets()
        self.scope.queue_draw()

    def toggle_pause(self, button):
        self.paused = button.get_active()
        button.set_label("▶" if self.paused else "Ⅱ")
        if self.paused:
            self.footer.set_text("DISPLAY PAUSED  ·  SERVICE CONTINUES")
        else:
            self.refresh()

    def change_period(self, combo):
        self.period = int(combo.get_active_id())
        self.render_packets()
        self.scope.queue_draw()

    def refresh(self):
        if self.closed or self.paused or self.working:
            return not self.closed
        self.working = True
        def read():
            try:
                data = snapshot(self.root)
            except (OSError, ValueError, KeyError, TypeError) as error:
                GLib.idle_add(self.finish_refresh, None, str(error))
            else:
                GLib.idle_add(self.finish_refresh, data, None)
        Thread(target=read, daemon=True).start()
        return True

    def finish_refresh(self, data, error):
        self.working = False
        if self.closed or self.paused:
            return False
        if error is not None:
            self.footer.set_text("Runtime read unavailable: " + error[:150])
            return False
        self.now = time.time()
        self.events = data["events"]
        self.labels["VOICE LOOP"].set_text(data["phase"].upper())
        self.labels["BACKPLANE"].set_text(data["backend"].upper())
        self.captions["CONTEXT"].set_text("PROMPT TOKENS" if data["model"] == "prism" else "CONTEXT")
        self.labels["CONTEXT"].set_text(f'{data["context"]:,}' if data["context"] else "—")
        pcm = next((event.get("after_turn_commit_s") for event in reversed(self.events)
                    if event["event"] == "first_non_silent_pcm"), None)
        if data["model"] == "prism":
            commits = {event.get("generation"): event["time"] for event in self.events if event["event"] == "input.committed"}
            receive = next((event for event in reversed(self.events) if event["event"] == "client.first_pcm_received" and event.get("generation") in commits), None)
            self.captions["FIRST SPEAKER PCM"].set_text("FIRST PCM RX")
            pcm = max(0, receive["time"] - commits[receive["generation"]]) if receive is not None else None
        else:
            self.captions["FIRST SPEAKER PCM"].set_text("FIRST SPEAKER PCM")
        self.labels["FIRST SPEAKER PCM"].set_text(f"{pcm:.2f}s" if pcm is not None else "—")
        mem = data["memory"]
        self.labels["MEM AVAILABLE"].set_text(f"{mem / 1024:.1f} GiB" if mem is not None else "—")
        cpu = data["cpu"]
        utilization = None
        if cpu and self.previous_cpu and cpu[0] > self.previous_cpu[0]:
            utilization = 100 * (1 - (cpu[1] - self.previous_cpu[1]) / (cpu[0] - self.previous_cpu[0]))
        self.previous_cpu = cpu
        self.resource_trace.append((utilization, data["gpu"]))
        self.footer.set_text(f'{data["version"]}  ·  {data["model"].upper()}  ·  LOCAL RUNTIME  ·  {time.strftime("%H:%M:%S")}')
        self.render_packets()
        self.scope.queue_draw()
        self.resources.queue_draw()
        return False

    def visible_events(self):
        return [event for event in self.events if event["time"] >= self.now - self.period and event["channel"] in self.filters]

    def change_packet_page(self, direction):
        self.packet_page += direction
        self.render_packets()

    def render_packets(self):
        visible = self.visible_events()
        total = len(visible)
        last_page = max(0, (total - 1) // self.packet_page_size)
        self.packet_page = min(last_page, max(0, self.packet_page))
        start = self.packet_page * self.packet_page_size
        end = min(total, start + self.packet_page_size)
        self.packet_heading.set_text(f"{start + 1 if total else 0}–{end} / {total}")
        self.packets_button.set_label(f"PACKETS {total:03d}")
        self.newer_packets.set_sensitive(self.packet_page > 0)
        self.older_packets.set_sensitive(self.packet_page < last_page)
        recent = visible[::-1][start:end]
        signature = tuple((event["time"], event["event"]) for event in recent)
        if signature == self.last_render:
            return
        self.last_render = signature
        for row in self.packet_list.get_children():
            self.packet_list.remove(row)
        if not recent:
            self.detail.set_text("No recorded packets in this time window. Live resource readings continue below.")
        for event in recent:
            row = Gtk.ListBoxRow()
            row.packet = event
            row.set_margin_bottom(7)
            body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4, margin=9)
            stamp = Gtk.Label(label=time.strftime("%H:%M:%S", time.localtime(event["time"])) + "  " + event["channel"], xalign=0)
            stamp.get_style_context().add_class("scope-small")
            body.pack_start(stamp, False, False, 0)
            value = wrapped_label(description(event))
            body.pack_start(value, False, False, 0)
            row.add(body)
            self.packet_list.add(row)
        self.packet_list.show_all()

    def packet_selected(self, _list, row):
        if row is not None:
            fields = [f"{key.replace('_', ' ')}  {value}" for key, value in row.packet.items()
                      if key not in {"time", "channel", "event", "detail"}]
            self.detail.set_text(" · ".join([description(row.packet), *fields]))

    def draw_scope(self, widget, ctx):
        width, height = widget.get_allocated_width(), widget.get_allocated_height()
        ctx.set_source_rgb(*BLACK)
        ctx.paint()
        rounded_rectangle(ctx, 1.5, 1.5, width - 3, height - 3, 3)
        ctx.set_source_rgb(*MUTED)
        ctx.set_line_width(1)
        ctx.stroke()
        left, right, top, bottom = 93, width - 58, 30, height - 30
        if right <= left or bottom <= top:
            return False
        lane = (bottom - top) / len(CHANNELS)
        events = self.visible_events()
        counts = Counter(event["channel"] for event in events)
        last_label = -100.0
        for age in TIME_WINDOWS[self.period]:
            x = left + (right - left) * time_position(age, self.period)
            line(ctx, x, top, x, bottom, EDGE)
            if x - last_label >= 56 and (age == 0 or right - x >= 56):
                label = time.strftime("%H:%M:%S", time.localtime(self.now - age))
                text(ctx, x - 24, 20, label, 9, MUTED)
                age_label = f"+{age // 60}m{age % 60:02d}s" if age >= 60 and age % 60 else (f"+{age // 60}m" if age >= 60 else f"+{age}s")
                text(ctx, x - 18, bottom + 16, age_label, 9, MUTED)
                last_label = x
        for index, channel in enumerate(CHANNELS):
            y = top + lane * (index + .5)
            line(ctx, left, y, right, y, MUTED if channel in self.filters else EDGE, .8)
            ctx.set_source_rgb(*MUTED)
            rounded_polyline(ctx, [(1.5, y - 12), (left - 12, y - 12), (left, y),
                                   (left - 12, y + 12), (1.5, y + 12)], sharp=(2,))
            ctx.stroke()
            text(ctx, 11, y + 4, channel, 10, AMBER if channel in self.filters else MUTED)
            rounded_polyline(ctx, [(width - 1.5, y - 12), (right + 12, y - 12), (right, y),
                                   (right + 12, y + 12), (width - 1.5, y + 12)], sharp=(2,))
            ctx.stroke()
            text(ctx, right + 17, y + 4, f"{counts[channel]:02d}", 11, AMBER)
        annotations = []
        hover_candidates = []
        cutoff = self.now - self.period
        motion = Gtk.Settings.get_default().get_property("gtk-enable-animations") and not self.paused
        intervals = event_intervals(self.events)
        interval_ids = {block["packet"].get("activity_id") for block in intervals if block["packet"].get("activity_id")}
        for interval in intervals:
            channel = interval["channel"]
            end = interval["end"] if interval["end"] is not None else self.now
            if channel not in self.filters or end < cutoff or interval["start"] > self.now:
                continue
            x0 = left + (right - left) * time_position(self.now - interval["start"], self.period)
            x1 = left + (right - left) * time_position(self.now - end, self.period)
            y = top + lane * (CHANNELS.index(channel) + .5)
            age = self.now - end
            birth = elastic_birth(self.now - interval["start"]) if motion else 1
            draw_interval(ctx, x0, x1, y, interval["end"] is not None,
                          max(.4, 1 - .5 * min(1, max(0, age) / 120)), birth)
            identifier = (channel, interval["start"], interval["packet"].get("request_id") or interval["packet"].get("call_id"))
            item = (interval["packet"], x1, y, age, interval["end"] is None, identifier)
            if interval["end"] is None or age < 12.2:
                annotations.append(item)
            if self.hover_point is not None:
                mouse_x, mouse_y = self.hover_point
                if x0 - 12 <= mouse_x <= x1 + 12 and abs(mouse_y - y) <= 16:
                    hover_candidates.append((abs(mouse_y - y) + max(x0 - mouse_x, mouse_x - x1, 0), item))
        for event in events:
            age = self.now - event["time"]
            x = left + (right - left) * time_position(age, self.period)
            y = top + lane * (CHANNELS.index(event["channel"]) + .5)
            opacity = max(.35, 1 - .4 * min(1, max(0, age) / 120))
            if event.get("activity_id") in interval_ids and event.get("phase") in {"start", "end"}:
                continue
            if event["event"] in {"voice_model_started", "voice_model_timing", "tool_dispatch", "tool_dispatch_end",
                                   "speech_detected", "client.speech_detected", "turn_committed", "input.committed",
                                   "turn_complete", "turn_ignored", "turn_failed", "barge_in", "response.done", "response.cancel",
                                   "first_non_silent_pcm", "client.playback_opened", "client.playback_drained",
                                   "client.playback_aborted", "response.tool.call", "tool.result"}:
                continue
            # Instantaneous receipts remain compact packets; streaming operations have their own interval above.
            ctx.set_source_rgba(*AMBER, opacity * .18)
            rounded_rectangle(ctx, x - 4, y - 7, 8, 14, 3)
            ctx.fill()
            ctx.set_source_rgba(*AMBER, opacity)
            rounded_rectangle(ctx, x - 2, y - 5, 4, 10, 2)
            ctx.fill()
            item = (event, x, y, age, False, (event["channel"], event["time"], event["event"]))
            if age < 12.2 and event["event"] not in {"voice_model_started", "voice_model_timing", "tool_dispatch", "tool_dispatch_end"}:
                annotations.append(item)
            if self.hover_point is not None:
                mouse_x, mouse_y = self.hover_point
                if abs(mouse_x - x) <= 12 and abs(mouse_y - y) <= 16:
                    hover_candidates.append((abs(mouse_x - x) + abs(mouse_y - y), item))
        hovered = None
        if hover_candidates:
            hovered = min(hover_candidates, key=lambda item: item[0])[1]
            annotations = [item for item in annotations if item[5] != hovered[5]]
            annotations.insert(0, (hovered[0], hovered[1], hovered[2], hovered[3], True, hovered[5]))
        # High-rate anonymous housekeeping packets remain visible and individually
        # browsable; repeated nearby labels share one real packet count.
        compacted = []
        groups = {}
        for item in sorted(annotations, key=lambda row: row[3]):
            packet, x, y, age, active, identifier = item
            if active or any(packet.get(key) for key in ("activity_id", "request_id", "call_id")):
                compacted.append(item)
                continue
            key = identifier if packet.get("detail") else (packet["channel"], packet["event"])
            if key not in groups:
                groups[key] = [item, 1]
            else:
                groups[key][1] += 1
        for item, count in groups.values():
            packet, x, y, age, active, identifier = item
            if count > 1:
                packet = {**packet, "occurrences": count}
                identifier = (packet["channel"], packet["event"], "recent")
            compacted.append((packet, x, y, age, active, identifier))
        annotations = compacted
        elapsed = min(.12, max(.001, time.monotonic() - self.last_frame))
        self.last_frame = time.monotonic()
        step = 1 - math.exp(-elapsed / .125) if motion else 1
        occupied = []
        targets = {}
        # Open streams have priority; spacing keeps branches and packet labels clear of nearby labels.
        for packet, x, y, age, active, identifier in sorted(annotations, key=lambda row: (not row[4], row[3]))[:10]:
            expansion, opacity = (1, 1) if active else annotation_life(age)
            if opacity < .02:
                continue
            label = description(packet) if expansion > .42 else COMPACT_LABELS.get(packet["event"], packet["event"].replace("_", " "))
            ctx.select_font_face(FONT); ctx.set_font_size(9)
            box_width = min(max(44, ctx.text_extents(label).x_advance + 14), max(44, right - left), 68 + 170 * expansion)
            height_box = max(19, callout_layout(widget, label, box_width).get_pixel_size()[1] + 6)
            candidates = [(x - box_width - 36, y - height_box - 17), (x - box_width - 36, y + 17),
                          (x + 36, y - height_box - 17), (x + 36, y + 17)]
            for proposed_x, proposed_y in candidates:
                bx = max(left + 2, min(right - box_width - 2, proposed_x))
                by = max(top + 2, min(bottom - height_box - 2, proposed_y))
                if motion:
                    by += math.sin(age * 1.25 + y * .02) * 2
                rectangle = (bx, by, box_width, height_box)
                if all(bx >= ox + ow + 7 or bx + box_width + 7 <= ox or by >= oy + oh + 7 or by + height_box + 7 <= oy
                       for ox, oy, ow, oh in occupied):
                    occupied.append(rectangle)
                    targets[identifier] = (bx, by, box_width, opacity, x, y, label)
                    break
        for identifier, target in targets.items():
            if identifier not in self.callouts:
                self.callouts[identifier] = [target[0] + 6, target[1] + 11, max(12, target[2] * .25),
                                             0.0, *target[4:], 0.0, 0.0, 0.0]
        for identifier, box in list(self.callouts.items()):
            target = targets.get(identifier, (*box[:3], 0.0, *box[4:7]))
            for index in range(3):
                velocity = box[7 + index]
                if motion:
                    dt = min(.06, elapsed)
                    velocity = (velocity + (target[index] - box[index]) * 120 * dt) * math.exp(-14 * dt)
                    box[index] += velocity * dt
                else:
                    velocity = 0
                    box[index] = target[index]
                box[7 + index] = velocity
            box[3] += (target[3] - box[3]) * step
            box[4:7] = target[4:7]
            bx, by, box_width, opacity, anchor_x, anchor_y, label = box[:7]
            if opacity < .02:
                if identifier not in targets:
                    del self.callouts[identifier]
                continue
            layout = callout_layout(widget, label, box_width)
            height_box = max(19, layout.get_pixel_size()[1] + 6)
            by = max(top + 2, min(bottom - height_box - 2, by))
            edge = bx + box_width if anchor_x >= bx + box_width / 2 else bx
            middle = by + height_box / 2
            branch(ctx, anchor_x, anchor_y, edge, middle, opacity)
            ctx.set_source_rgba(*scope_color((.08, .038, .017), HUE), opacity * .96)
            rounded_rectangle(ctx, bx, by, box_width, height_box); ctx.fill_preserve()
            ctx.set_source_rgba(*AMBER, opacity * .16); ctx.set_line_width(3); ctx.stroke_preserve()
            ctx.set_source_rgba(*AMBER, opacity); ctx.set_line_width(.8); ctx.stroke()
            ctx.set_source_rgba(*AMBER, opacity)
            ctx.move_to(bx + 6, by + (height_box - layout.get_pixel_size()[1]) / 2)
            PangoCairo.show_layout(ctx, layout)
        return False

    def draw_resources(self, widget, ctx):
        width, height = widget.get_allocated_width(), widget.get_allocated_height()
        ctx.set_source_rgb(*BLACK); ctx.paint()
        count = len(self.resource_trace)
        for index, label in enumerate(("CPU", "GPU")):
            y = 18 + index * 45
            latest = self.resource_trace[-1][index] if count else None
            text(ctx, 8, y + 6, label, 12)
            text(ctx, 47, y + 6, f"{latest:4.0f}%" if latest is not None else "  —", 12, HOT)
            line(ctx, 110, y + 15, width - 8, y + 15, EDGE)
            spacing = (width - 125) / 90
            for column, sample in enumerate(self.resource_trace, 90 - count):
                value = sample[index]
                if value is None:
                    continue
                x = 110 + column * spacing
                for dot in range(max(1, round(min(100, max(0, value)) / 12.5))):
                    ctx.set_source_rgb(*AMBER)
                    ctx.rectangle(x, y + 11 - dot * 3.6, max(1, spacing - 2), 2)
                    ctx.fill()
        return False


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".local/share/phosphor-harness"
    GLib.set_prgname("io.github.robit_man.PhosphorObservatory")
    GLib.set_application_name("Phosphor Observatory")
    app = Gtk.Application(application_id="io.github.robit_man.PhosphorObservatory")
    def activate(application):
        windows = application.get_windows()
        window = windows[0] if windows else ObservatoryWindow(application, root)
        window.show_observatory()
    app.connect("activate", activate)
    return app.run([sys.argv[0]])


if __name__ == "__main__":
    sys.exit(main())
