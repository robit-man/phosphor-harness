"""User-service, desktop integration and backplane settings for Phosphor."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit

SERVICE = "phosphor.service"
TIMER = "phosphor-update.timer"
UPDATE = "phosphor-update.service"
TRAY = "phosphor-tray.service"
MODELS = {"phosphor": "Phosphor (local)", "prism": "Phosphor Prism"}


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if default is None:
            raise
        return default


def write_file(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def settings(root):
    return read_json(root / "selection.json", {"model": "phosphor"})


def selected_model(root):
    model = settings(root)["model"]
    if model not in MODELS:
        raise ValueError(f"Unknown Phosphor model: {model}")
    return model


def validated_prism(url, token_file, silence_ms=512, prebuffer_ms=0):
    endpoint = urlsplit(url)
    if (endpoint.scheme != "ws" or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}
            or endpoint.username is not None or endpoint.password is not None
            or endpoint.path != "/acoustic" or endpoint.query or endpoint.fragment
            or not endpoint.port):
        raise ValueError("Use a loopback URL such as ws://127.0.0.1:19695/acoustic.")
    path = Path(token_file).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_mode & 0o077:
        raise ValueError("Choose a readable token file with permission 0600.")
    if not 100 <= silence_ms <= 2000 or not 0 <= prebuffer_ms <= 2000:
        raise ValueError("Silence must be 100–2000 ms and playback buffer 0–2000 ms.")
    return {"url": url, "token_file": str(path), "silence_ms": silence_ms, "prebuffer_ms": prebuffer_ms}


def systemctl(*args, timeout=30):
    result = subprocess.run(
        ["systemctl", "--user", "--no-pager", *args],
        capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "The service command failed.")
    return result.stdout


def managed_prism_service(root):
    path = root / "state/managed-prism-backend.json"
    if not path.is_file():
        return None
    unit = read_json(path).get("service")
    if not isinstance(unit, str) or not re.fullmatch(r"phosphor-prism(?:-[a-z0-9-]+)?\.service", unit):
        raise ValueError("Invalid locally managed Prism backend service.")
    return unit


def manage_prism_backend(root, action):
    """Tie local managed weights to the listening service's lifecycle."""
    unit = managed_prism_service(root)
    if unit is None:
        return
    if action == "start" and selected_model(root) != "prism":
        return
    systemctl(action, "--no-block", unit)


def change_selection(root, *, model=None, prism=None):
    path = root / "selection.json"
    previous = settings(root)
    updated = dict(previous)
    if prism is not None:
        updated["prism"] = validated_prism(**prism)
    if model is not None:
        if model not in MODELS:
            raise ValueError(f"Unknown Phosphor model: {model}")
        if model == "prism":
            if "prism" not in updated:
                raise ValueError("Configure the Prism acoustic endpoint first.")
            validated_prism(**updated["prism"])
        updated["model"] = model
    if updated == previous:
        return
    write_file(path, json.dumps(updated) + "\n")
    if updated["model"] != previous["model"] or (updated["model"] == "prism" and prism is not None):
        try:
            systemctl("try-restart", SERVICE)
        except (RuntimeError, subprocess.TimeoutExpired):
            write_file(path, json.dumps(previous) + "\n")
            raise


def read_status():
    output = systemctl(
        "show", "-p", "Id", "-p", "ActiveState", "-p", "SubState",
        "-p", "UnitFileState", "-p", "Result", SERVICE, TIMER, UPDATE,
    )
    units = {}
    for block in output.strip().split("\n\n"):
        fields = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if fields.get("Id"):
            units[fields["Id"]] = fields
    return units


def systemd_arg(value):
    value = str(value).replace("%", "%%").replace("$", "$$")
    return json.dumps(value, ensure_ascii=False)


def desktop_arg(value):
    value = str(value).replace("%", "%%")
    value = "".join("\\" + char if char in '\\\"$' + chr(96) else char for char in value)
    return '"' + value.replace("\\", "\\\\") + '"'


def absolute_install_args(args):
    executables = {"--python", "--voice-python", "--talker-python", "--tools-python", "--llama-server"}
    paths = {"--weights", "--profile", "--camera-device"}
    saved = []
    values = iter(args)
    for item in values:
        if item == "--root":
            next(values)
            continue
        if item in {"--manual", "--update-install"}:
            continue
        saved.append(item)
        if item in executables | paths:
            value = next(values)
            if item in executables:
                value = shutil.which(value) or value
            saved.append(os.path.abspath(value))
    return saved


def install_desktop(root, code, config_home, version, args, *, voice_python=None, sources=None, data_home=None):
    previous_version = read_json(root / "installed.json", {}).get("version")
    current = root / "current"
    with TemporaryDirectory(dir=root) as temporary:
        link = Path(temporary) / "current"
        link.symlink_to(code, target_is_directory=True)
        link.replace(current)

    updater = current / "sophon_harness/update.py"
    tray = current / "sophon_harness/tray.py"
    units = config_home / "systemd/user"
    new_timer = not (units / TIMER).exists()
    write_file(units / UPDATE, f"""[Unit]
Description=Check for and install Phosphor Harness updates

[Service]
Type=oneshot
ExecStart=/usr/bin/python3 {systemd_arg(updater)} {systemd_arg(root)}
TimeoutStartSec=2h
""")
    write_file(units / TIMER, """[Unit]
Description=Check every 15 minutes for Phosphor Harness updates

[Timer]
OnBootSec=2min
OnCalendar=*:0/15
RandomizedDelaySec=60
Persistent=true

[Install]
WantedBy=timers.target
""")
    write_file(units / TRAY, f"""[Unit]
Description=Phosphor desktop indicator
PartOf=graphical-session.target
StartLimitIntervalSec=0

[Service]
Type=exec
ExecStart=/usr/bin/python3 {systemd_arg(tray)} {systemd_arg(root)}
Restart=on-failure
RestartSec=3
""")
    write_file(config_home / "autostart/phosphor-tray.desktop", f"""[Desktop Entry]
Type=Application
Name=Phosphor Harness
Icon=audio-input-microphone
Exec=/usr/bin/python3 {desktop_arg(current / "sophon_harness/control.py")} ensure-tray {desktop_arg(root)}
Terminal=false
""")
    if data_home is not None:
        observatory = current / "sophon_harness/runtime_observatory_window.py"
        icon = current / "sophon_harness/observatory-icon.png"
        write_file(data_home / "applications/io.github.robit_man.PhosphorObservatory.desktop", f"""[Desktop Entry]
Type=Application
Name=Phosphor Observatory
Icon={icon}
Exec=/usr/bin/python3 {desktop_arg(observatory)} {desktop_arg(root)}
StartupWMClass=io.github.robit_man.PhosphorObservatory
StartupNotify=true
Terminal=false
Categories=Utility;
""")
    installed = {"version": version, "args": absolute_install_args(args)}
    if voice_python is not None:
        installed["voice_python"] = str(voice_python)
    if sources is not None:
        installed["sources"] = str(sources)
    write_file(root / "installed.json", json.dumps(installed) + "\n")
    managed = read_json(root / "state/managed-prism-backend.json", {})
    if (previous_version and previous_version != version
            and managed.get("portal_service") == "phosphor-prism-portal.service"):
        systemctl("try-restart", "phosphor-prism-portal.service")
    unit = managed_prism_service(root)
    if unit is not None:
        # The listening service starts its registered backend when needed.
        # Independent boot activation would load weights even when paused.
        try:
            systemctl("is-enabled", "--quiet", unit)
        except RuntimeError:
            pass
        else:
            systemctl("disable", "--no-reload", unit)
        try:
            systemctl("is-active", "--quiet", SERVICE)
        except RuntimeError:
            manage_prism_backend(root, "stop")
        else:
            if selected_model(root) != "prism":
                manage_prism_backend(root, "stop")
            elif (previous_version and previous_version != version and managed.get("runtime_managed") is True
                  and "--update-install" not in args):
                # The updater restarts the listening unit after installation.
                # Its stop and start hooks already own the backend lifecycle.
                systemctl("try-restart", unit, timeout=120)
    if previous_version and previous_version != version:
        if __package__:
            from .tray_reload import reload_running_trays
        else:
            from tray_reload import reload_running_trays
        reload_running_trays(root)
    return new_timer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("selected", "select", "start-managed-prism", "stop-managed-prism"):
        action = actions.add_parser(name)
        action.add_argument("root", type=Path)
        if name == "select":
            action.add_argument("model", choices=MODELS)
    indicator = actions.add_parser("ensure-tray")
    indicator.add_argument("root", type=Path)
    indicator.add_argument("--refresh", action="store_true")
    install = actions.add_parser("install-desktop")
    install.add_argument("--runtime-python", type=Path)
    install.add_argument("--sources", type=Path)
    install.add_argument("--data-home", type=Path)
    install.add_argument("root", type=Path)
    install.add_argument("code", type=Path)
    install.add_argument("config_home", type=Path)
    install.add_argument("version")
    install.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.command == "selected":
            print(selected_model(args.root))
        elif args.command == "select":
            change_selection(args.root, model=args.model)
        elif args.command == "start-managed-prism":
            manage_prism_backend(args.root, "start")
        elif args.command == "stop-managed-prism":
            try:
                manage_prism_backend(args.root, "stop")
            finally:
                if __package__:
                    from .alsa_duplex import restore_profile
                else:
                    from alsa_duplex import restore_profile
                restore_profile(args.root)
        elif args.command == "ensure-tray":
            if __package__:
                from .tray_reload import ensure_tray
            else:
                from tray_reload import ensure_tray
            ensure_tray(args.root, refresh=args.refresh)
        else:
            new = install_desktop(args.root, args.code, args.config_home, args.version, args.args,
                                  voice_python=args.runtime_python, sources=args.sources, data_home=args.data_home)
            print("new" if new else "existing")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Phosphor: {error}\n")


if __name__ == "__main__":
    main()
