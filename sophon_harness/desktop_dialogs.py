"""Phosphor's audio, model, memory and personality settings dialogs."""

from pathlib import Path
import subprocess
import time

from gi.repository import GLib, Gtk

from control import SERVICE, read_json, settings, systemctl
from desktop_audio import active_audio, audio_devices, gpu_devices, input_level, test_speaker, voice_check
from desktop_memory import request_memory
from personality import (
    MOOD, SPECTRUM, STYLE, TRAITS, demeanor_anchor, effective_mood, effective_personality, learned_profile, manual_profile,
    mood_anchor, save_personality, spectrum_traits,
)
from preferences import (
    POWER_MODES, installed_system_message, memory_preferences, prism_system_message, read_preferences, save_preferences,
)
from resource_limits import resource_limits, shared_memory
from speak_thinking import read_setting, write_setting


def dropdown(pairs, selected):
    widget = Gtk.ComboBoxText()
    for key, label in pairs:
        widget.append(key, label)
    if not widget.set_active_id(selected):
        widget.set_active(0)
    return widget


def toggle(value):
    widget = Gtk.CheckButton()
    widget.set_active(value)
    return widget


def number(value, limits, step):
    widget = Gtk.SpinButton.new_with_range(*limits, step)
    widget.set_value(value)
    return widget


class SettingsDialog:
    def __init__(self, title, *, active=False, save=True):
        self.window = Gtk.Dialog(title=title)
        self.window.add_button("Close" if not save else "Cancel", Gtk.ResponseType.CANCEL)
        self.save_button = None
        if save:
            self.save_button = self.window.add_button("Apply and restart voice" if active else "Save",
                                                      Gtk.ResponseType.OK)
        self.grid = Gtk.Grid(column_spacing=12, row_spacing=10, margin=16)
        self.window.get_content_area().add(self.grid)
        self.index = 0
        self.closed = False
        self.window.connect("destroy", self.on_destroy)

    def on_destroy(self, *_):
        self.closed = True

    def add(self, label, widget=None):
        row = Gtk.Label(label=label, xalign=0, wrap=True, max_width_chars=68)
        self.grid.attach(row, 0, self.index, 1 if widget is not None else 2, 1)
        if widget is not None:
            self.grid.attach(widget, 1, self.index, 1, 1)
        self.index += 1
        return row

    def show(self, save=None):
        def response(window, choice):
            if choice == Gtk.ResponseType.OK and save:
                save()
            window.destroy()
        self.window.connect("response", response)
        self.window.show_all()

    def poll(self, seconds, callback):
        def tick():
            if self.closed:
                return False
            callback()
            return True
        GLib.timeout_add_seconds(seconds, tick)
        tick()


class DesktopDialogs:
    """Keep live diagnostics inside windows and the tray menu instance intact."""

    def audio_settings(self):
        def show(devices, error):
            if error:
                self.show_text("Audio devices unavailable", error)
                return
            inputs, outputs = devices
            handle = SettingsDialog("Audio settings", active=self.running)
            prefs = read_preferences(self.root)
            initial = read_json(self.root / "installed.json", {}).get("args", [])
            chosen = []
            for name, records in (("microphone", inputs), ("speaker", outputs)):
                arg = f"--{name}"
                selected = prefs.get(name, initial[initial.index(arg) + 1] if arg in initial else "")
                choices = [("", "Follow system default"), *records]
                if selected and selected not in dict(choices):
                    choices.append((selected, f"Unavailable · {selected}"))
                widget = dropdown(choices, selected)
                handle.add(name.capitalize(), widget)
                chosen.append(widget)
            microphone, speaker = chosen
            direct = toggle(prefs.get("direct_usb_playback", False))
            handle.add("Direct ALSA playback for USB speakers", direct)
            def update_direct(widget):
                direct.set_sensitive((widget.get_active_id() or "").startswith("alsa_output.usb-"))
            speaker.connect("changed", update_direct)
            update_direct(speaker)
            volume = number(prefs.get("volume", 100), (0, 100), 5)
            handle.add("Phosphor playback volume (%)", volume)
            meter = Gtk.LevelBar.new_for_interval(0, 1)
            meter.set_hexpand(True)
            handle.add("Microphone level", meter)
            test = Gtk.Button(label="Test speaker")
            handle.add("Play a short tone", test)
            route_label = handle.add("")
            detail = handle.add("Speak to check the selected microphone.")
            in_progress = False

            def probe():
                route = active_audio() if self.running else None
                try:
                    level = input_level(microphone_id, self.root)
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as failure:
                    return route, 0, str(failure)
                return route, level, None

            def refresh():
                nonlocal in_progress, microphone_id
                if in_progress:
                    return
                microphone_id = microphone.get_active_id()
                in_progress = True

                def result(value, error):
                    nonlocal in_progress
                    in_progress = False
                    if handle.closed:
                        return
                    if error:
                        detail.set_text(error)
                        return
                    route, level, problem = value
                    meter.set_value(level)
                    if route:
                        actual_mic = dict(inputs).get(route[0], route[0])
                        actual_speaker = dict(outputs).get(route[1], route[1])
                        route_label.set_text(f"Active microphone · {actual_mic}\nActive speaker · {actual_speaker}")
                    else:
                        route_label.set_text("Waiting for an active audio route" if self.running else "Voice is paused")
                    detail.set_text(problem or "Microphone level is measured from the selected device.")

                self.background(probe, result)

            microphone_id = ""
            def play(_button):
                picked, level = speaker.get_active_id(), volume.get_value_as_int()
                use_direct = direct.get_sensitive() and direct.get_active()
                self.background(lambda: test_speaker(picked, level, direct=use_direct, root=self.root),
                                lambda _result, error: detail.set_text(error or "Speaker test finished.")
                                if not handle.closed else None)
            test.connect("clicked", play)
            handle.show(lambda: self.apply(save_preferences, self.root, {
                "microphone": microphone.get_active_id(), "speaker": speaker.get_active_id(),
                "direct_usb_playback": direct.get_sensitive() and direct.get_active(),
                "volume": volume.get_value_as_int(),
            }))
            handle.poll(1, refresh)

        self.background(lambda: audio_devices(self.root), show)

    def test_voice(self):
        handle = SettingsDialog("Test voice", save=False)
        start = time.time()
        if not self.running:
            handle.add("Choose Resume listening in the tray, then open this test again.")
            handle.show()
            return
        handle.add('Say “Can you hear me?” into the active microphone.')
        stages = [handle.add(message) for message in (
            "Speech detection · Waiting", "Turn accepted · Waiting", "Reply sent to speaker · Waiting",
        )]
        detail = handle.add("")
        pending = False

        def refresh():
            nonlocal pending
            if pending:
                return
            pending = True

            def apply(snapshot, error):
                nonlocal pending
                pending = False
                if handle.closed:
                    return
                if error:
                    detail.set_text(error)
                    return
                heard, accepted, playback, problem = snapshot
                for item, label, complete in zip(stages, ("Speech detection", "Turn accepted", "Reply sent to speaker"),
                                                 (heard, accepted, playback), strict=True):
                    item.set_text(f"{label} · {'Done' if complete else 'Waiting'}")
                if not problem and not playback and time.time() - start > 15:
                    problem = ("No reply audio reached the speaker stream yet." if accepted else
                               "Speech has not been accepted yet." if heard else "No speech detected since the test opened.")
                detail.set_text(problem or ("Confirm that you heard the reply from your speakers." if playback else ""))
            self.background(lambda: voice_check(start), apply)

        handle.show()
        handle.poll(1, refresh)

    def conversation_settings(self):
        prefs = read_preferences(self.root)
        selected = settings(self.root)
        prism = selected.get("model") == "prism"
        prism_config = selected.get("prism", {})
        handle = SettingsDialog("Conversation settings", active=self.running)
        interrupt = toggle(prefs.get("interrupt", True))
        silence = number(prefs.get("silence_ms", prism_config.get("silence_ms", 512) if prism else 512),
                         (100, 2000), 32)
        thinking_file = self.root / "state/speak-thinking.json"
        thinking = toggle(read_setting(thinking_file))
        handle.add("Interrupt replies by speaking", interrupt)
        handle.add("Wait after speech ends (ms)", silence)
        if not prism:
            handle.add("Speak thinking", thinking)
        advanced = Gtk.Expander(label="Advanced")
        grid = Gtk.Grid(row_spacing=8, column_spacing=12, margin_top=8)
        echo = toggle(prefs.get("echo_cancel", not prism))
        buffer = number(prefs.get("buffer_ms", prism_config.get("prebuffer_ms", 0) if prism else 900),
                        (0, 2000), 50)
        for index, (label, widget) in enumerate((("Echo cancellation", echo), ("Reply playback buffer (ms)", buffer))):
            grid.attach(Gtk.Label(label=label, xalign=0), 0, index, 1, 1)
            grid.attach(widget, 1, index, 1, 1)
        advanced.add(grid)
        handle.add("", advanced)

        def save():
            values = {"interrupt": interrupt.get_active(), "silence_ms": silence.get_value_as_int(),
                      "echo_cancel": echo.get_active(), "buffer_ms": buffer.get_value_as_int()}
            speak = thinking.get_active()

            def update():
                previous = read_setting(thinking_file)
                if not prism and previous != speak:
                    thinking_file.parent.mkdir(parents=True, exist_ok=True)
                    write_setting(thinking_file, speak)
                    try:
                        save_preferences(self.root, values, restart=False)
                        systemctl("try-restart", SERVICE)
                    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                        write_setting(thinking_file, previous)
                        raise
                else:
                    save_preferences(self.root, values)
            self.apply(update)

        handle.show(save)

    def system_message(self):
        try:
            prism_default = prism_system_message(self.root)
            key = "prism_system_prompt" if prism_default is not None else "system_prompt"
            default = prism_default if prism_default is not None else installed_system_message(self.root)
            current = read_preferences(self.root).get(key, default)
        except (OSError, ValueError, KeyError, IndexError) as error:
            self.show_text("System message unavailable", str(error))
            return
        handle = SettingsDialog("Phosphor system message")
        if prism_default is not None:
            handle.add("Managed local Prism · Personality and live device context are added during conversation.")
        elif settings(self.root).get("model") == "prism":
            handle.add("Editing local Phosphor’s message. The connected Prism server manages its own message.")
        else:
            handle.add("Local Phosphor · Personality and live device context are added during conversation.")
        editor = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR, left_margin=10, right_margin=10,
                              top_margin=10, bottom_margin=10)
        editor.get_buffer().set_text(current)
        scroll = Gtk.ScrolledWindow()
        scroll.set_size_request(540, 300)
        scroll.add(editor)
        handle.grid.attach(scroll, 0, handle.index, 2, 1)
        handle.index += 1
        reset = Gtk.Button(label="Restore default")
        reset.connect("clicked", lambda _button: editor.get_buffer().set_text(default))
        handle.add("Save to use the message on the next turn.", reset)

        def save():
            buffer = editor.get_buffer()
            text = buffer.get_text(*buffer.get_bounds(), True)
            self.apply(save_preferences, self.root, {key: None if text == default else text}, restart=False)

        handle.show(save)

    def model_details(self):
        selected = settings(self.root)
        prism = selected.get("model") == "prism"
        handle = SettingsDialog("Model details", active=self.running, save=not prism)
        if prism:
            handle.add("Phosphor Prism · Remote")
            handle.add(selected.get("prism", {}).get("url", "Acoustic endpoint unavailable"))
            test = Gtk.Button(label="Test connection")
            handle.add("Authenticated acoustic connection", test)
            detail = handle.add("")

            def run(_button):
                release = self.root / "current"
                python = self.root / "voice/bin/python"
                installed = read_json(self.root / "installed.json", {})
                args = installed.get("args", [])
                if "voice_python" in installed:
                    python = Path(installed["voice_python"])
                elif "--voice-python" in args:
                    python = Path(args[args.index("--voice-python") + 1])
                sources = Path(installed.get("sources", self.root / "sources"))
                import os
                env = os.environ | {"PYTHONPATH": f"{release}:{sources / 'prism_client'}"}
                self.background(lambda: subprocess.check_output(
                    [str(python), "-m", "sophon_harness.prism", "--root", str(self.root), "--check"],
                    cwd=release, env=env, text=True, stderr=subprocess.STDOUT, timeout=15,
                ), lambda result, error: detail.set_text(
                    "Prism accepted the authenticated connection." if not error else
                    "Prism could not be reached or did not accept the configured token."
                ) if not handle.closed else None)
            test.connect("clicked", run)
            handle.show()
            return
        handle.add("Phosphor · Local")

        def show(devices, error):
            if error:
                self.show_text("GPU information unavailable", error)
                handle.window.destroy()
                return
            prefs = read_preferences(self.root)
            installed = read_json(self.root / "installed.json", {}).get("args", [])
            original = installed[installed.index("--gpu") + 1] if "--gpu" in installed else ""
            original_device = next((item for item in devices if item[0] == original), devices[0] if devices else None)
            compatible = [item for item in devices if item[3] == original_device[3]] if original_device else []
            choice = prefs.get("gpu", "")
            gpus = dropdown([("", "Auto"), *((uuid, name) for uuid, name, _, _ in compatible)], choice)
            handle.add("GPU", gpus)
            profile = handle.add("")
            def describe(_widget=None):
                gpu = gpus.get_active_id() or original
                available = next((item for item in devices if item[0] == gpu), None)
                available = available or (devices[0] if devices else None)
                if available:
                    _, name, memory, _ = available
                    profile.set_text(f"{name} · {memory / 1024:g} GiB")
                else:
                    profile.set_text("GPU selected by the service")
            describe()
            gpus.connect("changed", describe)
            unified = shared_memory(self.root)
            limits = resource_limits(prefs.get("resources", {"mode": "auto"}), unified)
            mode = dropdown([("auto", "Automatic"), ("manual", "Manual")], limits.mode)
            handle.add("Resource limits", mode)
            reserve = number(limits.reserve_mib, (3584 if unified else 1024, 65536), 256)
            threads = number(limits.cpu_threads, (1, 256), 1)
            sizes = (64, 128) if unified else (64, 128, 256, 512)
            batch = dropdown([(str(n), str(n)) for n in sizes], str(limits.microbatch))
            cache = number(limits.cache_mib, (0, 8192), 256)
            handle.add("Shared memory reserve (MiB)" if unified else "Free VRAM target (MiB)", reserve)
            handle.add("Backplane CPU threads", threads)
            handle.add("GPU microbatch (tokens)", batch)
            if not unified:
                handle.add("Host prompt cache (MiB)", cache)
            detail = handle.add("")

            def update_mode(_widget=None):
                manual = mode.get_active_id() == "manual"
                for widget in (reserve, threads, batch, cache):
                    widget.set_sensitive(manual)
                detail.set_text("Smaller batches reduce peak GPU workspace. A larger reserve can slow replies."
                                if manual else "Phosphor chooses limits for this device at startup.")

            mode.connect("changed", update_mode)
            update_mode()

            def save():
                resources = {"mode": mode.get_active_id()}
                if resources["mode"] == "manual":
                    resources.update(reserve_mib=reserve.get_value_as_int(), cpu_threads=threads.get_value_as_int(),
                                     microbatch=int(batch.get_active_id()), cache_mib=cache.get_value_as_int())
                self.apply(save_preferences, self.root, {"gpu": gpus.get_active_id() or "", "resources": resources})

            handle.show(save)

        self.background(gpu_devices, show)

    def memory_settings(self):
        prefs = memory_preferences(self.root)
        prism = settings(self.root).get("model") == "prism"
        local_memory = not prism or prism_system_message(self.root) is not None
        handle = SettingsDialog("Memory and dreaming", active=self.running)
        handle.add("Local Phosphor can save conversation text and build a source-linked memory during idle periods.")
        enabled = toggle(prefs["memory"])
        policy = dropdown(POWER_MODES.items(), prefs.get("dream_power", "plugged_in"))
        minutes = number(prefs.get("idle_seconds", 60), (15, 3600), 15)
        handle.add("Remember conversations", enabled)
        perception = toggle(prefs["perception_memory"])
        handle.add("Remember enrolled people and observed scenes", perception)
        automatic_camera = toggle(prefs.get("automatic_camera_identity", False))
        handle.add("Use the camera during speech to recognize enrolled people", automatic_camera)
        neural = toggle(prefs["neural_memory"])
        handle.add("Learn compact model-bound memories during idle time", neural)
        handle.add("Dreaming power policy", policy)
        handle.add("Idle time before dreaming (seconds)", minutes)
        handle.add("Battery-aware mode pauses below 50% charge and resumes as charge recovers.")

        def describe_apply(_widget=None):
            restart = self.running and enabled.get_active() != prefs["memory"]
            handle.save_button.set_label("Apply" if restart and prism else "Apply and restart voice" if restart else "Save")

        describe_apply()
        enabled.connect("toggled", describe_apply)
        status = handle.add("")
        if self.running and local_memory:
            pending = False

            def refresh():
                nonlocal pending
                if pending:
                    return
                pending = True

                def report(snapshot, error):
                    nonlocal pending
                    pending = False
                    if handle.closed:
                        return
                    if error or not snapshot.get("enabled"):
                        status.set_text("Memory is off or the voice service is still starting.")
                        return
                    power = snapshot["idle_power"]
                    phase = "Consolidating" if snapshot["encoding_active"] else power.get("status", "Idle")
                    battery = power.get("battery_percent")
                    charge = f" · {battery:g}% battery" if battery is not None and not power.get("external_power") else ""
                    learned = snapshot.get("learned_memory", {})
                    suffix = (f'\n{learned.get("ready", 0)} learned readouts · {learned.get("pending", 0)} pending learning') if learned.get("available") else ""
                    status.set_text(f'{phase}{charge} · {snapshot["pending"]} pending · {snapshot["episodes"]} episodes\n'
                                    f'{snapshot["active_facts"]} active facts · {snapshot["entities"]} linked entities' + suffix)
                self.background(lambda: request_memory(self.root), report)

            handle.poll(3, refresh)
        else:
            status.set_text("Resume local Phosphor to see the live memory status.")
        query = Gtk.SearchEntry(placeholder_text="Search saved conversations")
        handle.add("Recall", query)
        query.set_sensitive(self.running and local_memory)

        def search(_entry):
            terms = query.get_text().strip()[:500]
            def show(snapshot, error):
                if error:
                    self.show_text("Memory recall", error)
                    return
                facts = [f'{item["subject"]} · {item["predicate"]} · {item["object"]}'
                         for item in snapshot.get("facts", ())]
                sources = [item.get("text", "")[:400] for item in snapshot.get("results", ())]
                self.show_text("Memory recall", "\n\n".join(facts + sources) or "No saved memories matched.")
            self.background(lambda: request_memory(self.root, terms), show)

        query.connect("activate", search)

        def save():
            changed = enabled.get_active() != prefs["memory"]
            self.apply(save_preferences, self.root, {
                "memory": enabled.get_active(), "perception_memory": perception.get_active(),
                "automatic_camera_identity": automatic_camera.get_active(),
                "neural_memory": neural.get_active(), "dream_power": policy.get_active_id(),
                "idle_seconds": minutes.get_value_as_int(),
            }, restart=changed)

        handle.show(save)

    def personality_settings(self):
        profile = manual_profile(self.root)
        learned = learned_profile(self.root)
        value, traits = effective_personality(profile)
        mood_value = effective_mood(profile)
        handle = SettingsDialog("Personality")
        handle.window.set_default_size(620, 680)
        handle.window.set_resizable(True)
        content = handle.window.get_content_area()
        content.remove(handle.grid)
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_vexpand(True)
        scroll.add(handle.grid)
        content.pack_start(scroll, True, True, 0)
        def add_spectrum(label, value, anchors, anchor_at):
            scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, -100, 100, 1)
            scale.set_hexpand(True)
            scale.set_size_request(350, -1)
            scale.set_digits(0)
            scale.set_value(value)
            scale.get_accessible().set_name(label)
            for position, name, *_ in anchors:
                scale.add_mark(position, Gtk.PositionType.BOTTOM, name if position in (-100, 0, 100) else None)
            handle.add(label, scale).set_mnemonic_widget(scale)
            selected = handle.add("")

            def update_selection(widget):
                _, name, description, *_ = anchor_at(round(widget.get_value()))
                selected.set_text(f"{name} · {description}")

            update_selection(scale)
            scale.connect("value-changed", update_selection)
            return scale

        spectrum = add_spectrum("Interpersonal demeanor", value, SPECTRUM, demeanor_anchor)
        mood = add_spectrum("Emotional mood", mood_value, MOOD, mood_anchor)
        controls = {}
        for trait in TRAITS:
            slider = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 100, 1)
            slider.set_hexpand(True)
            slider.set_digits(0)
            slider.set_value(traits[trait])
            handle.add(trait.capitalize(), slider)
            controls[trait] = slider

        def spectrum_changed(scale):
            current = round(scale.get_value())
            for name, level in spectrum_traits(current).items():
                controls[name].set_value(level)

        spectrum.connect("value-changed", spectrum_changed)
        reset = Gtk.Button(label="Reset traits to spectrum")
        reset.connect("clicked", lambda *_: spectrum_changed(spectrum))
        handle.add("Fine tuning", reset)
        custom = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR)
        custom.set_size_request(300, 86)
        custom.get_buffer().set_text(profile.get("custom", ""))
        custom_scroll = Gtk.ScrolledWindow()
        custom_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        custom_scroll.add(custom)
        custom_scroll.set_min_content_height(90)
        handle.add("Additional personality direction", custom_scroll)
        learn = toggle(profile.get("learn", True))
        handle.add("Learn from explicit feedback during dreaming", learn)
        widgets = {}
        for key, values in STYLE.items():
            current = learned.get(key, {})
            auto = f'Automatic · {current["value"].capitalize()}' if current.get("value") else "Automatic"
            widgets[key] = dropdown([("", auto), *((value, value.capitalize()) for value in values)],
                                    profile.get("overrides", {}).get(key, ""))
            handle.add(key.capitalize(), widgets[key])
            if current.get("quote"):
                handle.add(f'Learned from “{current["quote"]}”')

        def save():
            buffer = custom.get_buffer()
            text = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True)
            self.apply(save_personality, self.root, learn.get_active(),
                       {key: widget.get_active_id() for key, widget in widgets.items() if widget.get_active_id()},
                       round(spectrum.get_value()), {key: round(widget.get_value()) for key, widget in controls.items()},
                       text, mood=round(mood.get_value()))

        handle.show(save)
