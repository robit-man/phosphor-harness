"""Desktop controls for the Phosphor user service."""

import json
from pathlib import Path
from uuid import uuid4
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
import subprocess
import sys
from threading import Thread

import gi

gi.require_version("Gtk", "3.0")
try:
    gi.require_version("AyatanaAppIndicator3", "0.1")
    from gi.repository import AyatanaAppIndicator3 as AppIndicator
except (ValueError, ImportError):
    gi.require_version("AppIndicator3", "0.1")
    from gi.repository import AppIndicator3 as AppIndicator
from gi.repository import Gio, GLib, Gtk

from desktop_dialogs import DesktopDialogs
from tray_icon import BlockIcon, STATES

from reasoning import LEVELS, read_reasoning, write_reasoning
from voice_sources import MAX_UPLOAD, SUFFIXES, VoiceSources
from control import MODELS, SERVICE, TIMER, UPDATE, change_selection, read_json, read_status, settings, systemctl


class Tray(DesktopDialogs):
    def __init__(self, app, root, *, read_units=read_status):
        self.app, self.root, self.read_units = app, root, read_units
        self.busy = False
        self.refreshing = False
        self.revision = 0
        self.rendering = False
        self.running = False
        self.login_enabled = False
        self.updates_enabled = False
        self.menu = Gtk.Menu()
        self.header = self.item(self.menu, "Phosphor is checking status…")
        self.header.set_sensitive(False)
        self.menu.append(Gtk.SeparatorMenuItem())
        self.pause = self.item(self.menu, "Pause listening", self.toggle_pause)
        self.restart = self.item(self.menu, "Restart voice service", lambda: self.apply(systemctl, "try-restart", SERVICE))
        self.login = self.item(self.menu, "Start voice at login", self.toggle_login)

        model_entry = self.item(self.menu, "Models")
        model_menu = Gtk.Menu()
        model_entry.set_submenu(model_menu)
        self.models = {
            model: self.item(model_menu, title, lambda selected=model: self.choose_model(selected))
            for model, title in MODELS.items()
        }
        self.item(model_menu, "Configure Prism…", self.configure_prism)
        self.item(model_menu, "Model details…", self.model_details)
        reasoning_entry = self.item(self.menu, "Reasoning")
        reasoning_menu = Gtk.Menu()
        reasoning_entry.set_submenu(reasoning_menu)
        self.reasoning = {
            level: self.item(reasoning_menu, title, lambda selected=level: self.choose_reasoning(selected))
            for level, title in LEVELS.items()
        }
        self.show_reasoning()
        self.menu.append(Gtk.SeparatorMenuItem())
        self.item(self.menu, "Audio settings…", self.audio_settings)
        self.item(self.menu, "Test voice…", self.test_voice)
        self.voice_sources = VoiceSources(self.root / "state")
        self.voice_item = self.item(self.menu, "Voice source")
        self.voice_menu = Gtk.Menu()
        self.voice_item.set_submenu(self.voice_menu)
        self.voice_signature = None
        self.menu_model = "phosphor"
        self.show_voice_sources()
        self.item(self.menu, "Conversation settings…", self.conversation_settings)
        self.system_message_item = self.item(self.menu, "System message…", self.system_message)
        self.item(self.menu, "Memory and dreaming…", self.memory_settings)
        self.item(self.menu, "Personality…", self.personality_settings)

        self.menu.append(Gtk.SeparatorMenuItem())
        self.auto_update = self.item(self.menu, "Automatic updates", self.toggle_auto_update)
        self.update = self.item(self.menu, "Check for updates now", lambda: self.apply(systemctl, "start", "--no-block", UPDATE))
        self.item(self.menu, "Service status…", lambda: self.read_details("Phosphor service status", systemctl, "show", SERVICE))
        self.item(self.menu, "Observatory…", self.open_observatory)
        self.item(self.menu, "Recent logs…", self.logs)
        self.item(self.menu, "Quit tray", app.quit)

        self.menu.show_all()
        self.indicator = AppIndicator.Indicator.new(
            "phosphor-harness", "audio-input-microphone", AppIndicator.IndicatorCategory.APPLICATION_STATUS,
        )
        self.indicator.set_title("Phosphor Harness")
        self.icon = BlockIcon(self.indicator, self.root / "state")
        self.indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)
        self.indicator.set_menu(self.menu)
        self.refresh()
        GLib.timeout_add_seconds(2, self.refresh)

    def item(self, menu, label, action=None):
        widget = Gtk.MenuItem(label=label)
        if action is not None:
            widget.connect("activate", lambda _item: action())
        menu.append(widget)
        return widget

    def background(self, work, done):
        def run():
            try:
                result, error = work(), None
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                result, error = None, str(exc)
            GLib.idle_add(done, result, error)
        Thread(target=run, daemon=True).start()

    def refresh(self):
        if self.refreshing or self.busy:
            return True
        self.refreshing = True
        revision = self.revision

        def read():
            return (
                self.read_units(), settings(self.root),
                read_json(self.root / "installed.json", {}).get("version", ""),
                (self.root / "state/voice.ready").is_file(), self.voice_sources.views(),
            )

        def done(snapshot, error):
            if revision == self.revision:
                self.render(snapshot, error)
            else:
                self.refreshing = False
                self.refresh()

        self.background(read, done)
        return True

    def render(self, snapshot, error=None):
        self.refreshing = False
        if self.busy:
            return
        self.rendering = True
        try:
            if error:
                self.set_label(self.header, "Phosphor service unavailable")
                self.icon.update_service("failed")
                self.pause.set_sensitive(False)
                self.restart.set_sensitive(False)
                self.login.set_sensitive(False)
                return
            units, configuration, version, ready, voice_sources = snapshot
            service, timer, update = (units.get(unit, {}) for unit in (SERVICE, TIMER, UPDATE))
            active = service.get("ActiveState", "inactive")
            self.running = active in {"active", "activating", "reloading"}
            if active == "failed" or service.get("SubState") == "auto-restart":
                icon_mode = "failed"
            elif self.running:
                icon_mode = "running" if ready else "starting"
            else:
                icon_mode = "paused"
            self.icon.update_service(icon_mode)
            self.set_label(self.pause, "Pause listening" if self.running else "Resume listening")
            self.pause.set_sensitive(True)
            self.restart.set_sensitive(self.running)
            self.login.set_sensitive(True)
            self.login_enabled = service.get("UnitFileState") == "enabled"
            self.updates_enabled = timer.get("UnitFileState") == "enabled"
            self.set_label(self.login, f"Start voice at login · {'On' if self.login_enabled else 'Off'}")
            self.set_label(self.auto_update, f"Automatic updates · {'On' if self.updates_enabled else 'Off'}")
            updating = update.get("ActiveState") in {"activating", "active"}
            self.set_label(self.update, "Updating Phosphor…" if updating else "Check for updates now")
            self.update.set_sensitive(not updating)
            model = configuration.get("model", "phosphor")
            self.menu_model = model
            self.system_message_item.set_sensitive(model == "phosphor")
            self.show_voice_sources(voice_sources, ready=ready)
            for candidate, item in self.models.items():
                self.set_label(item, f"{'●' if model == candidate else '○'} {MODELS[candidate]}")
            self.models["prism"].set_sensitive(bool(configuration.get("prism")))
            self.show_reasoning()
            status = {
                "active": "Listening" if ready else "Starting audio",
                "activating": "Starting",
                "deactivating": "Pausing",
                "failed": "Service failed",
                "inactive": "Paused",
            }.get(active, active.title())
            if self.running:
                status = STATES[self.icon.state()][0]
            title = f"{MODELS.get(model, model)} · {status}"
            if version:
                title += f" · {version}"
            # Keep the registered menu and every child in place while the panel displays it.
            self.set_label(self.header, title)
        finally:
            self.rendering = False

    @staticmethod
    def set_label(item, label):
        if item.get_label() != label:
            item.set_label(label)

    def apply(self, action, *args, **kwargs):
        if self.busy or self.rendering:
            return
        self.busy = True
        self.revision += 1

        def done(_result, error):
            self.busy = False
            if error:
                self.show_text("Phosphor could not complete the action", error)
            self.refresh()

        self.background(lambda: action(*args, **kwargs), done)

    def toggle_pause(self):
        self.apply(systemctl, "stop" if self.running else "start", "--no-block", SERVICE)

    def toggle_login(self):
        self.apply(systemctl, "disable" if self.login_enabled else "enable", SERVICE)

    def toggle_auto_update(self):
        self.apply(systemctl, "disable" if self.updates_enabled else "enable", "--now", TIMER)

    def show_reasoning(self):
        selected = read_reasoning(self.root)
        for level, item in self.reasoning.items():
            self.set_label(item, f"{'●' if level == selected else '○'} {LEVELS[level]}")

    def choose_reasoning(self, level):
        # The voice client reads the choice at the next speech stop, so no restart is needed.
        try:
            write_reasoning(self.root, level)
        except OSError as error:
            self.show_text("Phosphor could not save the reasoning level", str(error))
        self.show_reasoning()

    def show_voice_sources(self, sources=None, *, ready=False):
        if sources is None:
            sources = self.voice_sources.views()
        prism = self.menu_model == "prism"
        available = (self.menu_model == "phosphor" or (prism and self.voice_sources.prism_available(
            settings(self.root).get("prism", {}).get("url"))))
        self.voice_item.set_sensitive(available)
        signature = (sources, ready, prism, available)
        if self.voice_signature == signature:
            return
        self.voice_signature = signature
        for item in self.voice_menu.get_children():
            self.voice_menu.remove(item)
        for voice in sources["presets"]:
            selected = voice["id"] == sources["active"]
            if selected:
                self.set_label(self.voice_item, f'Voice source · {voice["label"]}')
            self.item(self.voice_menu, f'{"●" if selected else "○"} {voice["label"]}',
                      lambda selected_id=voice["id"]: self.apply(self.voice_sources.select, selected_id))
        self.voice_menu.append(Gtk.SeparatorMenuItem())
        self.item(self.voice_menu, "Import voice clip…", self.choose_voice_clip).set_sensitive(ready and not prism)
        self.voice_menu.show_all()

    def choose_voice_clip(self):
        dialog = Gtk.FileChooserDialog(title="Import voice clip", action=Gtk.FileChooserAction.OPEN)
        dialog.add_buttons("Cancel", Gtk.ResponseType.CANCEL, "Import", Gtk.ResponseType.ACCEPT)
        filter_audio = Gtk.FileFilter()
        filter_audio.set_name("Audio clips")
        for suffix in SUFFIXES:
            filter_audio.add_pattern(f"*{suffix}")
            filter_audio.add_pattern(f"*{suffix.upper()}")
        dialog.add_filter(filter_audio)
        dialog.set_extra_widget(Gtk.Label(label="Choose at least five seconds of speech you have permission to clone."))
        dialog.show_all()

        def finish(widget, response):
            filename = widget.get_filename() if response == Gtk.ResponseType.ACCEPT else None
            widget.destroy()
            if filename:
                self.apply(self.upload_voice_clip, Path(filename))
                self.set_label(self.voice_item, "Preparing voice clip…")

        dialog.connect("response", finish)

    def upload_voice_clip(self, path):
        with path.open("rb") as stream:
            clip = stream.read(MAX_UPLOAD + 1)
        if not clip or len(clip) > MAX_UPLOAD:
            raise ValueError("Choose an audio file up to 50 MiB.")
        token = (self.root / "state/portal.token").read_text().strip()
        filename = "".join(char for char in path.name if char.isprintable() and char not in '"\\')
        boundary = uuid4().hex
        prefix = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                  "Content-Type: application/octet-stream\r\n\r\n")
        request = Request("http://127.0.0.1:18214/api/harness/voices", method="POST",
                          data=prefix.encode() + clip + f"\r\n--{boundary}--\r\n".encode(),
                          headers={"Authorization": f"Bearer {token}",
                                   "Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=480) as response:
                if response.status != 201:
                    raise ValueError("Phosphor did not confirm the imported voice.")
        except HTTPError as error:
            try:
                detail = json.load(error).get("error")
            except (ValueError, OSError):
                detail = None
            raise ValueError(detail or "Phosphor could not import the voice clip.") from error

    def choose_model(self, model):
        self.apply(change_selection, self.root, model=model)

    def configure_prism(self):
        configuration = settings(self.root).get("prism", {})
        dialog = Gtk.Dialog(title="Phosphor Prism")
        dialog.add_buttons("Cancel", Gtk.ResponseType.CANCEL, "Save", Gtk.ResponseType.OK)
        grid = Gtk.Grid(column_spacing=12, row_spacing=8, margin=15)
        dialog.get_content_area().add(grid)
        options = (
            ("Acoustic URL", "url", "ws://127.0.0.1:19695/acoustic"),
            ("Private token file", "token_file", ""),
        )
        entries = {}
        for row, (label, key, default) in enumerate(options):
            entry = Gtk.Entry(text=str(configuration.get(key, default)), width_chars=42)
            grid.attach(Gtk.Label(label=label, xalign=0), 0, row, 1, 1)
            grid.attach(entry, 1, row, 1, 1)
            entries[key] = entry
        dialog.show_all()

        def save(widget, response):
            if response == Gtk.ResponseType.OK:
                values = {key: field.get_text().strip() for key, field in entries.items()}
                values.update(silence_ms=configuration.get("silence_ms", 512),
                              prebuffer_ms=configuration.get("prebuffer_ms", 0))
                self.apply(change_selection, self.root, prism=values)
            widget.destroy()

        dialog.connect("response", save)

    def open_observatory(self):
        # Use the same native entry point as a direct launch. Gtk.Application
        # handles activation of an existing window across all launch paths.
        script = Path(__file__).with_name("runtime_observatory_window.py")
        try:
            Gio.Subprocess.new([sys.executable, str(script), str(self.root)], Gio.SubprocessFlags.NONE)
        except GLib.Error as error:
            print(f"Observatory launch failed: {error.message}", file=sys.stderr, flush=True)
            self.show_text("Phosphor Observatory", error.message)

    def logs(self):
        def journal():
            return subprocess.check_output(
                ["journalctl", "--user", "--no-pager", "-n", "100", "-u", SERVICE, "-u", UPDATE],
                stderr=subprocess.STDOUT, text=True, timeout=15,
            )
        self.read_details("Recent Phosphor logs", journal)

    def read_details(self, title, command, *args):
        self.background(lambda: command(*args), lambda text, error: self.show_text(title, error or text))

    def show_text(self, title, text):
        window = Gtk.ApplicationWindow(application=self.app, title=title)
        window.set_default_size(700, 440)
        scroll = Gtk.ScrolledWindow()
        view = Gtk.TextView(editable=False, monospace=True, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        view.get_buffer().set_text(text or "")
        scroll.add(view)
        window.add(scroll)
        window.show_all()


def main():
    root = Path(sys.argv[1])
    app = Gtk.Application(application_id="io.github.robit_man.PhosphorHarness")

    def activate(application):
        if not hasattr(application, "tray"):
            application.hold()
            application.tray = Tray(application, root)

    app.connect("activate", activate)
    return app.run([sys.argv[0]])


if __name__ == "__main__":
    sys.exit(main())
