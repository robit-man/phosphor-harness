"""Discover and launch applications registered with the Linux desktop."""

import json
import os
from pathlib import Path
import sys


def applications(gio, spawn_flags, action, selector, content_type, filename=""):
    if action == "application_open":
        app = gio.DesktopAppInfo.new(selector)
        if app is None or app.get_is_hidden():
            return {"ok": False, "error": "application_unknown",
                    "message": "Use application_status to find an installed application ID."}
        uris = []
        if filename:
            path = Path(filename)
            if not path.is_absolute() or not path.is_file() or not os.access(path, os.R_OK):
                return {"ok": False, "error": "ToolInputError",
                        "message": "Supply the absolute path of a readable, existing file."}
            if not (app.supports_files() or app.supports_uris()):
                return {"ok": False, "error": "application_does_not_open_files",
                        "message": "This application cannot accept a file at launch. Choose another installed app."}
            uris.append(path.as_uri())
        if not app.launch_uris_as_manager(uris, None, spawn_flags):
            return {"ok": False, "error": "application_launch_failed",
                    "message": "The desktop did not accept the launch."}
        return {"ok": True, "action": action, "application": app.get_id(), "name": app.get_display_name(),
                **({"path": filename} if filename else {}),
                "launch_requested": True, "next": "Check window_status or the screen for the opened application."}

    apps = gio.AppInfo.get_all_for_type(content_type) if content_type else gio.AppInfo.get_all()
    default = gio.AppInfo.get_default_for_type(content_type, False) if content_type else None
    default_id = default.get_id() if default else None
    query = selector.casefold()
    matches = [app for app in apps if app.get_id() and (app.should_show() or app.get_id() == default_id)
               and (query in app.get_display_name().casefold() or query in app.get_id().casefold())]
    matches.sort(key=lambda app: (app.get_id() != default_id, app.get_display_name().casefold(), app.get_id()))
    return {"ok": True, "action": action, "applications": [
        {"id": app.get_id(), "name": app.get_display_name(), "default": app.get_id() == default_id}
        for app in matches[:20]
    ], "count": len(matches)}


def main():
    try:
        from gi.repository import Gio, GLib
    except ImportError:
        print(json.dumps({"ok": False, "error": "application_registry_unavailable",
                          "message": "The system Gio application registry is unavailable. Use the desktop app launcher."}))
        return
    try:
        flags = GLib.SpawnFlags.SEARCH_PATH | GLib.SpawnFlags.STDOUT_TO_DEV_NULL | GLib.SpawnFlags.STDERR_TO_DEV_NULL
        result = applications(Gio, flags, *sys.argv[1:])
    except (GLib.Error, TypeError, ValueError):
        result = {"ok": False, "error": "application_registry_failed",
                  "message": "The desktop application request failed. Check the installed application list."}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
