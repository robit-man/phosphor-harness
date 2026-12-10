"""Fetch a desktop screenshot via the session bus, using the system Gio bindings."""

from __future__ import annotations

import secrets
import shutil
import sys

PORTAL = "org.freedesktop.portal.Desktop"
OBJECT = "/org/freedesktop/portal/desktop"
REQUEST = "org.freedesktop.portal.Request"


def save_screenshot(output: str, Gio, GLib) -> None:
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    loop = GLib.MainLoop()
    request = None
    response = None

    def received(_bus, _sender, path, _interface, _signal, args):
        nonlocal response
        if path == request:
            response = args.unpack()
            loop.quit()

    def timed_out():
        loop.quit()
        return GLib.SOURCE_CONTINUE

    # Listen before creating the request so immediate portal replies also work.
    subscription = bus.signal_subscribe(PORTAL, REQUEST, "Response", None, None, Gio.DBusSignalFlags.NONE, received)
    try:
        options = {
            "handle_token": GLib.Variant("s", "phosphor_" + secrets.token_hex(12)),
            "interactive": GLib.Variant("b", False),
        }
        request, = bus.call_sync(PORTAL, OBJECT, "org.freedesktop.portal.Screenshot", "Screenshot",
                                 GLib.Variant("(sa{sv})", ("", options)), GLib.VariantType.new("(o)"),
                                 Gio.DBusCallFlags.NONE, 4000, None).unpack()
        timer = GLib.timeout_add_seconds(16, timed_out)
        try:
            loop.run()
        finally:
            GLib.source_remove(timer)
        if response is None:
            try:
                bus.call_sync(PORTAL, request, REQUEST, "Close", None, None, Gio.DBusCallFlags.NONE, 1000, None)
            except GLib.Error:
                pass
            raise RuntimeError("screenshot request timed out; approve desktop capture if prompted")
    finally:
        bus.signal_unsubscribe(subscription)

    status, results = response
    if status != 0:
        raise RuntimeError("screenshot request was cancelled or denied")
    uri = results.get("uri", "")
    path = Gio.File.new_for_uri(uri).get_path() if uri else None
    if not path:
        raise RuntimeError("screenshot portal did not return a local image")
    # The portal owns the returned file and may expose it through the Documents portal.
    shutil.copyfile(path, output)


def main() -> None:
    try:
        from gi.repository import Gio, GLib
    except ImportError:
        sys.exit("screenshot portal requires the system python3-gi package")
    try:
        save_screenshot(sys.argv[1], Gio, GLib)
    except (GLib.Error, OSError, RuntimeError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
