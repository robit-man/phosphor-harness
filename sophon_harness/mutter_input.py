"""Inject input into GNOME's current Wayland session using its system Gio bindings."""

from __future__ import annotations

import ctypes
import json
import select
import sys
import time

PREFIX = "org.gnome.Mutter."
PATH = "/org/gnome/Mutter/"
KEY_NAMES = {"ctrl": "Control_L", "shift": "Shift_L", "alt": "Alt_L", "super": "Super_L"}
KEYPAD_CODES = dict(zip((f"kp_{digit}" for digit in range(10)), (82, 79, 80, 81, 75, 76, 77, 71, 72, 73)))
CHORD_CODES = {**KEYPAD_CODES, "ctrl": 29, "shift": 42, "alt": 56, "super": 125, "num_lock": 69}


def display_bounds(monitors, logical, properties):
    modes = {tuple(spec): (width, height) for spec, choices, _ in monitors
             for _, width, height, _, _, _, flags in choices if flags.get("is-current")}
    bounds = []
    for x, y, scale, rotation, _, outputs, _ in logical:
        width, height = modes[tuple(outputs[0])]
        if rotation % 2:
            width, height = height, width
        if properties.get("layout-mode", 1) == 1:
            width, height = round(width / scale), round(height / scale)
        bounds.append((x, y, width, height))
    if not bounds:
        raise RuntimeError("GNOME has no active monitor")
    left = min(x for x, _, _, _ in bounds)
    top = min(y for _, y, _, _ in bounds)
    right = max(x + w for x, _, w, _ in bounds)
    bottom = max(y + h for _, y, _, h in bounds)
    return (left, top, right - left, bottom - top), bounds


class Session:
    def __init__(self, gio, glib):
        self.gio = gio
        self.glib = glib
        self.bus = gio.bus_get_sync(gio.BusType.SESSION, None)
        self.xkb = ctypes.CDLL("libxkbcommon.so.0")
        self.xkb.xkb_keysym_from_name.argtypes = (ctypes.c_char_p, ctypes.c_int)
        self.xkb.xkb_keysym_from_name.restype = ctypes.c_uint32
        self.xkb.xkb_utf32_to_keysym.argtypes = (ctypes.c_uint32,)
        self.xkb.xkb_utf32_to_keysym.restype = ctypes.c_uint32
        self.remote = None
        self.stream = None
        self.serial = None

    def call(self, service, path, interface, method, signature=None, values=()):
        args = self.glib.Variant(signature, values) if signature else None
        return self.bus.call_sync(PREFIX + service, path, interface, method, args, None,
                                  self.gio.DBusCallFlags.NONE, 3000, None).unpack()

    def emit(self, method, signature=None, values=()):
        return self.call("RemoteDesktop", self.remote, PREFIX + "RemoteDesktop.Session", method, signature, values)

    def start(self, *, area=None):
        self.remote, = self.call("RemoteDesktop", PATH + "RemoteDesktop", PREFIX + "RemoteDesktop", "CreateSession")
        if area is not None:
            session_id, = self.call("RemoteDesktop", self.remote, "org.freedesktop.DBus.Properties", "Get", "(ss)",
                                    (PREFIX + "RemoteDesktop.Session", "SessionId"))
            options = {"remote-desktop-session-id": self.glib.Variant("s", session_id)}
            cast, = self.call("ScreenCast", PATH + "ScreenCast", PREFIX + "ScreenCast", "CreateSession", "(a{sv})",
                              (options,))
            self.stream, = self.call("ScreenCast", cast, PREFIX + "ScreenCast.Session", "RecordArea", "(iiiia{sv})",
                                     (*area, {}))
        self.emit("Start")

    def stop(self):
        if self.remote is not None:
            try:
                self.emit("Stop")
            except self.glib.Error:
                pass
        self.remote = self.stream = self.serial = None

    def move(self, x, y, shot_width, shot_height):
        serial, monitors, logical, properties = self.call(
            "DisplayConfig", PATH + "DisplayConfig", PREFIX + "DisplayConfig", "GetCurrentState")
        area, bounds = display_bounds(monitors, logical, properties)
        left, top, width, height = area
        if abs(shot_width / shot_height / (width / height) - 1) > 0.015:
            raise RuntimeError("The screenshot and GNOME desktop layout differ. Capture a fresh full screen before clicking.")
        x, y = x * width / shot_width, y * height / shot_height
        if not any(mx <= x + left < mx + mw and my <= y + top < my + mh for mx, my, mw, mh in bounds):
            raise RuntimeError("The target is outside the active monitors. Choose a point on a visible display.")
        if self.stream is None or self.serial != serial:
            self.stop()
            self.start(area=area)
            self.serial = serial
        self.emit("NotifyPointerMotionAbsolute", "(sdd)", (self.stream, x, y))

    def keys(self, chords, hold_s):
        codes = [[self.xkb.xkb_keysym_from_name(KEY_NAMES.get(name, name).encode(), 1) for name in chord]
                 for chord in chords]
        if not all(all(chord) for chord in codes):
            raise ValueError("Unrecognized shortcut. Use key names such as Ctrl+L, Shift+Tab, Return, or F12.")
        for names, chord in zip(chords, codes, strict=True):
            names = [name.casefold() for name in names]
            keys = set(names)
            physical = bool(keys & KEYPAD_CODES.keys() and keys <= CHORD_CODES.keys())
            if physical:
                chord = [CHORD_CODES[name] for name in names]
            lock = physical and not keys & {"shift", "num_lock"} and self.num_lock() is False
            if lock:
                self.press([CHORD_CODES["num_lock"]], physical=True)
                try:
                    self.press(chord, hold_s, physical=True)
                finally:
                    self.press([CHORD_CODES["num_lock"]], physical=True)
            elif physical:
                self.press(chord, hold_s, physical=True)
            else:
                self.press(chord, hold_s)

    def num_lock(self):
        source = self.gio.SettingsSchemaSource.get_default()
        schema = source.lookup("org.gnome.desktop.peripherals.keyboard", True) if source else None
        if schema is not None and schema.has_key("numlock-state"):
            return self.gio.Settings.new_full(schema, None, None).get_boolean("numlock-state")
        return None

    def press(self, chord, hold_s=None, *, physical=False):
        method = "NotifyKeyboardKeycode" if physical else "NotifyKeyboardKeysym"
        pressed = []
        try:
            for symbol in chord:
                self.emit(method, "(ub)", (symbol, True))
                pressed.append(symbol)
            time.sleep(0.025 if hold_s is None else hold_s)
        finally:
            for symbol in reversed(pressed):
                self.emit(method, "(ub)", (symbol, False))
        if hold_s is None:
            time.sleep(0.015)

    def execute(self, action, arguments):
        if action == "move":
            self.move(*arguments)
            return
        if self.remote is None:
            self.start()
        if action == "keys":
            self.keys(*arguments)
        elif action == "type":
            for char in arguments[0]:
                symbol = {"\n": 0xFF0D, "\t": 0xFF09}.get(char) or self.xkb.xkb_utf32_to_keysym(ord(char))
                self.emit("NotifyKeyboardKeysym", "(ub)", (symbol, True))
                self.emit("NotifyKeyboardKeysym", "(ub)", (symbol, False))
                time.sleep(0.012)
        elif action == "button":
            self.emit("NotifyPointerButton", "(ib)", tuple(arguments))
        elif action == "scroll":
            self.emit("NotifyPointerAxisDiscrete", "(ui)", tuple(arguments))


def main():
    from gi.repository import Gio, GLib

    session = Session(Gio, GLib)
    try:
        while True:
            if not select.select([sys.stdin], [], [], 30 if session.remote else None)[0]:
                session.stop()
                continue
            line = sys.stdin.readline()
            if not line:
                break
            try:
                session.execute(*json.loads(line))
                print(json.dumps({"ok": True}), flush=True)
            except (GLib.Error, OSError, KeyError, RuntimeError, ValueError) as error:
                session.stop()
                print(json.dumps({"ok": False, "message": str(error)}), flush=True)
    finally:
        session.stop()


if __name__ == "__main__":
    main()
