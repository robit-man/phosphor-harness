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
        script_name = next((name for name in ("runtime_observatory_window.py",)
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


def ensure_tray(root, *, refresh=False):
    """Use the logged-in graphical session, including when setup runs unattended."""
    def systemctl(*args, check=True):
        return subprocess.run(["systemctl", "--user", *args], check=check,
                              capture_output=True, text=True, timeout=20)

    unit = "phosphor-tray.service"
    environment = dict(line.split("=", 1) for line in
                       systemctl("show-environment").stdout.splitlines() if "=" in line)
    if not (environment.get("DISPLAY") or environment.get("WAYLAND_DISPLAY")):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return
        systemctl("import-environment", *sorted(SESSION_ENV & os.environ.keys()))
    active = systemctl("is-active", "--quiet", unit, check=False).returncode == 0
    if active:
        if refresh:
            systemctl("restart", unit)
        return
    # Migrate only processes belonging to this installation. Stop a supervised
    # legacy indicator before starting the replacement so it cannot respawn.
    root = root.resolve()
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal() or not tray_process(process, root):
            continue
        try:
            cgroup = (process / "cgroup").read_text()
            if "phosphor-tray-emergency.service" in cgroup:
                systemctl("stop", "phosphor-tray-emergency.service")
            else:
                stop_tray(root, int(process.name), "tray.py")
        except ProcessLookupError:
            continue
        except FileNotFoundError:
            continue
    systemctl("reset-failed", unit, check=False)
    systemctl("start", unit)


def stop_tray(root, pid, script_name):
    # Use a pidfd to prevent signaling an unrelated process if the PID is reused.
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        if not tray_process(Path("/proc") / str(pid), root.resolve(), script_name):
            return False
        signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        poll = select.poll()
        poll.register(descriptor, select.POLLIN)
        if not poll.poll(10000):
            raise RuntimeError("Previous Phosphor desktop application did not exit.")
        return True
    finally:
        os.close(descriptor)


def replace_tray(root, pid, script_name="tray.py"):
    if script_name not in {"tray.py", "runtime_observatory_window.py"}:
        raise ValueError("Unknown Phosphor desktop application.")
    if not stop_tray(root, pid, script_name):
        return
    script = root / "current/sophon_harness" / script_name
    os.execv("/usr/bin/python3", ["/usr/bin/python3", str(script), str(root)])


if __name__ == "__main__":
    replace_tray(Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
