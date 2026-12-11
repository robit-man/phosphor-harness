"""Capture one frame from the current GNOME compositor session."""

from pathlib import Path
import sys

from mutter_input import PATH, PREFIX, Session, display_bounds


def save_frame(output, session, gst):
    gio, glib = session.gio, session.glib
    _, monitors, logical, properties = session.call(
        "DisplayConfig", PATH + "DisplayConfig", PREFIX + "DisplayConfig", "GetCurrentState")
    area, _ = display_bounds(monitors, logical, properties)
    service = PREFIX + "ScreenCast"
    interface = service + ".Session"
    cast, = session.call("ScreenCast", PATH + "ScreenCast", service, "CreateSession", "(a{sv})", ({},))
    try:
        stream, = session.call("ScreenCast", cast, interface, "RecordArea", "(iiiia{sv})", (*area, {}))
        loop = glib.MainLoop()
        nodes = []

        def ready(_bus, _sender, _path, _interface, _signal, args):
            nodes.extend(args.unpack())
            loop.quit()

        subscription = session.bus.signal_subscribe(
            service, service + ".Stream", "PipeWireStreamAdded", stream, None, gio.DBusSignalFlags.NONE, ready)
        try:
            session.call("ScreenCast", cast, interface, "Start")

            def timed_out():
                loop.quit()
                return glib.SOURCE_REMOVE

            timer = glib.timeout_add(3000, timed_out)
            loop.run()
            if nodes:
                glib.source_remove(timer)
        finally:
            session.bus.signal_unsubscribe(subscription)
        if not nodes:
            raise RuntimeError("GNOME did not provide a PipeWire video stream.")

        pipeline = gst.parse_launch(
            f"pipewiresrc path={int(nodes[0])} num-buffers=1 ! videoconvert ! pngenc ! appsink name=frame sync=false")
        try:
            pipeline.set_state(gst.State.PLAYING)
            sample = pipeline.get_by_name("frame").emit("try-pull-sample", 3 * gst.SECOND)
            if sample is None:
                message = pipeline.get_bus().pop_filtered(gst.MessageType.ERROR)
                error = message.parse_error()[0] if message else "GNOME did not produce a desktop frame."
                raise RuntimeError(str(error))
            buffer = sample.get_buffer()
            Path(output).write_bytes(buffer.extract_dup(0, buffer.get_size()))
        finally:
            pipeline.set_state(gst.State.NULL)
    finally:
        try:
            session.call("ScreenCast", cast, interface, "Stop")
        except glib.Error:
            pass


def main():
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gio, GLib, Gst
    except (ImportError, ValueError):
        sys.exit("GNOME capture needs system Python GStreamer and the PipeWire video plugin.")
    try:
        Gst.init(None)
        save_frame(sys.argv[1], Session(Gio, GLib), Gst)
    except (GLib.Error, OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
