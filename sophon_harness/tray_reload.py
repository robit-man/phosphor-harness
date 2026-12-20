"""Refresh a running desktop indicator after an unattended package update."""

import os
from pathlib import Path
import select
import signal
import subprocess
import sys


SESSION_ENV = {
    "DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS", "XDG_SESSION_TYPE", "XDG_CURRENT_DESKTOP",
    "DESKTOP_SESSION", "GDK_BACKEND", "GTK_THEME", "LANG", "XDG_CONFIG_HOME",
    "XDG_DATA_HOME", "XDG_DATA_DIRS",
}


def tray_process(process, root, script_name="tray.py"):
    """Recognize only this user's indicator for this installation."""
    try:
        if process.stat().st_uid != os.getuid():
            return False
        args = os.fsdecode((process / "cmdline").read_bytes()).split("\0")
        if len(args) != 4 or args[-1] or Path(args[2]).resolve() != root:
            return False
        script = Path(args[1])
        if script.name != script_name or script.parent.name != "sophon_harness":
            return False
        base = script.parent.parent
        return base.resolve() == (root / "current").resolve() or base.parent.resolve() == root / "releases"
    except (OSError, ValueError):
        return False


def reload_running_trays(root):
    root = root.resolve()
    script = root / "current/sophon_harness/tray_reload.py"
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        script_name = next((name for name in ("tray.py", "runtime_observatory_window.py")
                            if tray_process(process, root, name)), None)
        if script_name is None:
            continue
        try:
            environment = dict(item.split("=", 1) for item in
                               os.fsdecode((process / "environ").read_bytes()).split("\0") if "=" in item)
            if not (environment.get("DISPLAY") or environment.get("WAYLAND_DISPLAY")):
                continue
            # The updater's service cgroup ends when setup exits. Start the
            # replacement in its own user unit with the old desktop environment.
            session = [f"--setenv={key}={value}" for key, value in environment.items()
                       if key in SESSION_ENV or key.startswith("LC_")]
            manager_env = dict(os.environ)
            manager_bus = Path(f"/run/user/{os.getuid()}/bus")
            if manager_bus.is_socket():
                manager_env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={manager_bus}"
            subprocess.run(["systemd-run", "--user", "--collect", "--quiet",
                            f"--unit=phosphor-tray-reload-{process.name}", *session,
                            "/usr/bin/python3", str(script), str(root), process.name, script_name],
                           check=True, timeout=15, env=manager_env)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Phosphor tray refresh could not start: {error}", file=sys.stderr)


def replace_tray(root, pid, script_name="tray.py"):
    if script_name not in {"tray.py", "runtime_observatory_window.py"}:
        raise ValueError("Unknown Phosphor desktop application.")
    # Use a pidfd to prevent signaling an unrelated process if the PID is reused.
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        if not tray_process(Path("/proc") / str(pid), root.resolve(), script_name):
            return
        signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        poll = select.poll()
        poll.register(descriptor, select.POLLIN)
        if not poll.poll(10000):
            raise RuntimeError("Previous Phosphor tray did not exit.")
    finally:
        os.close(descriptor)
    script = root / "current/sophon_harness" / script_name
    os.execv("/usr/bin/python3", ["/usr/bin/python3", str(script), str(root)])


if __name__ == "__main__":
    replace_tray(Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
