import unittest
from unittest.mock import call, patch

from sophon_harness.pulse_audio import AudioRouteChanged, echo_cancel, restore_capture, select_devices, select_input


class PulseAudioTests(unittest.TestCase):
    def test_respeaker_is_preferred_without_overriding_an_explicit_device(self):
        preferred = "alsa_input.usb-ReSpeaker.multichannel-input"
        other = "alsa_input.platform-default.analog-stereo"
        sources = [{"name": name} for name in (other, "nx_remapped_out", preferred, preferred + ".monitor")]
        self.assertEqual(select_input(sources, None, "nx_remapped_out"), preferred)
        self.assertEqual(select_input(sources, other, preferred), other)
        self.assertEqual(select_input(sources[:2], None, "nx_remapped_out"), other)
        self.assertIsNone(select_input(sources[:2], preferred, other))

    def test_usb_profile_change_stays_on_the_configured_card(self):
        card = "usb-Array-00"
        old = f"alsa_input.{card}.analog-surround-21"
        current = f"alsa_input.{card}.analog-surround-51"
        speaker = f"alsa_output.{card}.iec958-stereo"
        sources = [{"name": current}, {"name": "alsa_input.usb-Other-00.analog-stereo"}]
        defaults = '{"default_source_name": "alsa_input.usb-Other-00.analog-stereo", "default_sink_name": "other"}'
        with patch("sophon_harness.pulse_audio._pactl", return_value=defaults), \
                patch("sophon_harness.pulse_audio._inventory", return_value=[{"name": speaker + ".2"}]):
            self.assertEqual(select_devices(old, speaker, sources), (current, speaker + ".2"))
            self.assertEqual(select_devices(current, speaker + ".1", sources), (current, speaker + ".2"))
            with self.assertRaises(AudioRouteChanged):
                select_devices(old, speaker, sources + [{"name": f"alsa_input.{card}.analog-stereo"}])
            with self.assertRaises(AudioRouteChanged):
                select_devices(old, speaker, sources[1:])

    def test_auto_route_ignores_monitor_or_disappeared_defaults(self):
        microphone = "alsa_input.platform-default.analog-stereo"
        speaker = "bluez_output.example.a2dp"
        sources = [{"name": microphone}, {"name": speaker + ".monitor"}]
        for default in (speaker + ".monitor", "alsa_input.usb-disconnected"):
            with self.subTest(default=default), patch(
                "sophon_harness.pulse_audio._pactl",
                return_value='{"default_source_name": "%s", "default_sink_name": "%s"}' % (default, speaker),
            ):
                self.assertEqual(select_devices(None, None, sources, prefer_default=True), (microphone, speaker))
                with self.assertRaises(AudioRouteChanged):
                    select_devices("alsa_input.usb-disconnected", None, sources, prefer_default=True)

    def test_usb_reconnect_accepts_unique_same_card_playback_profile_and_renumbered_input(self):
        card = "usb-SEEED_ReSpeaker_4_Mic_Array__UAC1.0_-00"
        microphone = f"alsa_input.{card}.analog-surround-51"
        digital = f"alsa_output.{card}.iec958-stereo.2"
        analog = f"alsa_output.{card}.analog-stereo.3"
        unrelated = "alsa_output.usb-Other-00.analog-stereo"
        sources = [{"name": microphone + ".2"}, {"name": analog + ".monitor"}]
        defaults = '{"default_source_name": "other", "default_sink_name": "%s"}' % analog
        with patch("sophon_harness.pulse_audio._pactl", return_value=defaults), \
                patch("sophon_harness.pulse_audio._inventory") as inventory:
            inventory.return_value = [{"name": analog}, {"name": unrelated}]
            self.assertEqual(select_devices(microphone, digital, sources), (microphone + ".2", analog))
            inventory.return_value.append({"name": f"alsa_output.{card}.analog-surround-51.4"})
            with self.assertRaises(AudioRouteChanged):
                select_devices(microphone, digital, sources)
            inventory.return_value = [{"name": unrelated}]
            with self.assertRaises(AudioRouteChanged):
                select_devices(microphone, digital, sources)

    def test_only_the_harness_capture_is_moved_back(self):
        sources = [{"index": 9, "name": "phosphor_input"}]
        streams = [
            {"index": 11, "source": 1, "properties": {"application.process.id": "100"}},
            {"index": 12, "source": 1, "properties": {"application.process.id": "200"}},
        ]
        with patch("sophon_harness.pulse_audio._inventory", return_value=streams), \
                patch("sophon_harness.pulse_audio._pactl") as pactl:
            self.assertTrue(restore_capture(100, "phosphor_input", sources))
            pactl.assert_called_once_with("move-source-output", "11", "phosphor_input")
            with self.assertRaises(AudioRouteChanged):
                restore_capture(100, "phosphor_input", [])

    def test_echo_cancellation_receives_only_the_selected_hardware_channel(self):
        sources = [{"name": "physical", "channel_map": "front-left,front-right,rear-left"}]
        with patch("sophon_harness.pulse_audio._inventory", return_value=sources), \
                patch("sophon_harness.pulse_audio._new_route_name", return_value="phosphor_duplex_123"), \
                patch("sophon_harness.pulse_audio.reap_stale_echo_routes"), \
                patch("sophon_harness.pulse_audio._pactl", side_effect=["30\n", "31\n", "", ""]) as pactl:
            with echo_cancel("physical", "speaker", True, channel=2) as route:
                self.assertEqual(route, ("phosphor_duplex_123_input", "phosphor_duplex_123_output"))
            self.assertEqual(pactl.call_args_list, [
                call("load-module", "module-remap-source", "master=physical",
                     "source_name=phosphor_duplex_123_selected_input", "channels=1",
                     "master_channel_map=rear-left", "channel_map=mono", "remix=no"),
                call("load-module", "module-echo-cancel", "source_master=phosphor_duplex_123_selected_input",
                     "sink_master=speaker", "source_name=phosphor_duplex_123_input",
                     "sink_name=phosphor_duplex_123_output", "aec_method=webrtc",
                     "use_master_format=0", "rate=16000", "channels=1"),
                call("unload-module", "31"),
                call("unload-module", "30"),
            ])

    def test_failed_echo_cancellation_cleans_up_the_channel_mapping(self):
        sources = [{"name": "physical", "channel_map": "front-left,front-right"}]
        with patch("sophon_harness.pulse_audio._inventory", return_value=sources), \
                patch("sophon_harness.pulse_audio.reap_stale_echo_routes"), \
                patch("sophon_harness.pulse_audio._pactl", side_effect=["30", AudioRouteChanged("AEC"), ""]) as pactl:
            with self.assertRaisesRegex(AudioRouteChanged, "AEC"):
                with echo_cancel("physical", "speaker", True):
                    self.fail("failed module load yielded a route")
            self.assertEqual(pactl.call_args_list[-1], call("unload-module", "30"))

    def test_pipewire_reference_uses_the_full_speaker_mix_and_keeps_channel_selection(self):
        from unittest.mock import MagicMock

        physical = {"name": "physical", "channel_map": "front-left,front-right"}
        output = {"name": "phosphor_duplex_123_input"}
        process = MagicMock()
        process.poll.return_value = None
        with patch("sophon_harness.pulse_audio._inventory", side_effect=[[physical], [output]]), \
                patch("sophon_harness.pulse_audio._new_route_name", return_value="phosphor_duplex_123"), \
                patch("sophon_harness.pulse_audio.reap_stale_echo_routes"), \
                patch("sophon_harness.pulse_audio.shutil.which", return_value="/usr/bin/pw-cli"), \
                patch("sophon_harness.pulse_audio.subprocess.Popen", return_value=process), \
                patch("sophon_harness.pulse_audio._pactl", side_effect=["30", '{"server_name":"PipeWire"}', ""]) as pactl:
            with echo_cancel("physical", "speaker", True, channel=1, full_mix=True) as route:
                self.assertEqual(route, ("phosphor_duplex_123_input", "speaker"))
                self.assertIn("master_channel_map=front-right", pactl.call_args_list[0].args)
                command = process.stdin.write.call_args.args[0]
                self.assertIn("monitor.mode = true", command)
                self.assertIn('target.object = "phosphor_duplex_123_selected_input"', command)
                self.assertIn('target.object = "speaker"', command)
                self.assertIn('sink.props = { node.name = phosphor_duplex_123_reference', command)
            process.terminate.assert_called_once()
            self.assertEqual(pactl.call_args_list[-1], call("unload-module", "30"))

    def test_mono_microphone_is_used_directly_and_invalid_channel_is_reported(self):
        sources = [{"name": "physical", "channel_map": "mono"}]
        with patch("sophon_harness.pulse_audio._inventory", return_value=sources), \
                patch("sophon_harness.pulse_audio.reap_stale_echo_routes"), \
                patch("sophon_harness.pulse_audio._pactl", side_effect=["31", ""]) as pactl:
            with echo_cancel("physical", "speaker", True):
                self.assertIn("source_master=physical", pactl.call_args.args)
            with self.assertRaisesRegex(AudioRouteChanged, "has no channel 1"):
                with echo_cancel("physical", "speaker", True, channel=1):
                    self.fail("invalid input channel yielded a route")
            self.assertEqual(pactl.call_count, 2)


def test_independent_microphone_prefers_available_bluetooth_playback_profile():
    from sophon_harness.pulse_audio import prefer_high_fidelity_output

    inventory = {
        "cards": [{"name": "bluez_card.AA_BB", "active_profile": "headset-head-unit-cvsd",
                   "profiles": {"a2dp-sink": {"available": True, "priority": 18}}}],
        "sources": [{"index": 5, "name": "bluez_input.AA_BB.0"}],
        "sinks": [{"index": 6, "name": "bluez_output.AA_BB.1"}],
        "source-outputs": [{"source": 4, "corked": False}], "sink-inputs": [],
    }
    with patch("sophon_harness.pulse_audio._inventory", side_effect=lambda name: inventory[name]), \
         patch("sophon_harness.pulse_audio._pactl") as command:
        assert prefer_high_fidelity_output("alsa_input.usb", "bluez_output.AA_BB.1") == (
            "alsa_input.usb", "bluez_output.AA_BB.1")
        command.assert_called_once_with("set-card-profile", "bluez_card.AA_BB", "a2dp-sink")
        command.reset_mock()
        inventory["source-outputs"] = [{"source": 5, "corked": False}]
        prefer_high_fidelity_output("alsa_input.usb", "bluez_output.AA_BB.1")
        command.assert_not_called()


def test_wireless_playback_has_reserve_without_changing_wired_latency():
    from sophon_harness.pulse_audio import playback_latency_ms

    assert playback_latency_ms("bluez_output.12_34_56_78_90_00.1") == 160
    assert playback_latency_ms("alsa_output.pci.analog-stereo") == 40


def test_wireless_preparation_sends_only_pcm_silence_and_closes_on_cancel():
    import asyncio
    from unittest.mock import AsyncMock, Mock
    from sophon_harness.pulse_audio import prepare_wireless_output

    async def check():
        process = Mock()
        process.returncode = None
        process.stdin.drain = AsyncMock()
        process.wait = AsyncMock(return_value=0)
        reports = []
        with patch("sophon_harness.pulse_audio.asyncio.create_subprocess_exec", new=AsyncMock(return_value=process)) as launch:
            task = asyncio.create_task(prepare_wireless_output("bluez_output.test.1", lambda event, **_: reports.append(event)))
            await asyncio.sleep(.02)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert reports == ["wireless_output_preparing"]
        assert "--device=bluez_output.test.1" in launch.call_args.args
        process.stdin.write.assert_called_with(bytes(4800))
        process.kill.assert_called_once()
        process.wait.assert_awaited_once()

    asyncio.run(check())


def test_reaper_releases_only_dead_owned_routes_in_dependency_order():
    from sophon_harness.pulse_audio import reap_stale_echo_routes

    active = ['12\tmodule-remap-source\tmaster=device source_name=phosphor_duplex_20_100_200_selected_input',
              '13\tmodule-echo-cancel\tsource_name=phosphor_duplex_20_100_200_input sink_name=phosphor_duplex_20_100_200_output',
              '14\tmodule-echo-cancel\tsource_name=other_input sink_name=other_output']
    stale = ['4\tmodule-remap-source\tmaster=device source_name=phosphor_duplex_10_selected_input',
             '5\tmodule-echo-cancel\tsource_name=phosphor_duplex_10_input sink_name=phosphor_duplex_10_output']
    modules = [*stale, *active]
    removed = []

    def command(*args):
        if args == ('list', 'short', 'modules'):
            return '\n'.join(modules)
        assert args[0] == 'unload-module'
        removed.append(args[1])
        modules[:] = [row for row in modules if not row.startswith(args[1]+'\t')]
        return ''

    with patch('sophon_harness.pulse_audio._pactl', side_effect=command), \
            patch('sophon_harness.pulse_audio._route_alive', side_effect=lambda route, pid, birth: pid == 20):
        assert reap_stale_echo_routes() == 2
        assert reap_stale_echo_routes() == 0
    assert removed == ['5', '4']
    assert modules == active


def test_versioned_route_owner_accounts_for_pid_reuse():
    from sophon_harness.pulse_audio import _route_alive

    with patch('sophon_harness.pulse_audio.os.kill'), \
            patch('sophon_harness.pulse_audio.os.getpid', return_value=99), \
            patch('sophon_harness.pulse_audio.process_start', return_value=201):
        assert _route_alive('phosphor_duplex_20_201_500', 20, 201)
        assert not _route_alive('phosphor_duplex_20_100_500', 20, 100)
        assert _route_alive('phosphor_duplex_20', 20, None)


def test_direct_usb_output_uses_the_selected_card_and_mirrors_exact_pcm():
    from io import BufferedReader, BytesIO
    from sophon_harness.alsa_playback import _copy, direct_device

    sinks = [{"name": "alsa_output.usb-first", "properties": {"alsa.id": "First", "alsa.device": "0"}},
             {"name": "alsa_output.usb-second", "properties": {"alsa.id": "Second", "alsa.device": "1"}}]
    with patch("sophon_harness.pulse_audio._inventory", return_value=sinks), \
            patch("sophon_harness.alsa_playback.shutil.which", return_value="/usr/bin/aplay"):
        assert direct_device("alsa_output.usb-second") == "plughw:CARD=Second,DEV=1"
        with unittest.TestCase().assertRaises(AudioRouteChanged):
            direct_device("alsa_output.usb-missing")
    data = b"\x00\x40\x00\xc0" * 1500
    for gain, expected in ((1.0, data), (0.5, b"\x00\x20\x00\xe0" * 1500)):
        hardware, reference = BytesIO(), BytesIO()
        _copy(BufferedReader(BytesIO(data)), hardware, reference, gain)
        assert hardware.getvalue() == reference.getvalue() == expected


def test_direct_output_reserves_and_releases_a_private_echo_sink():
    from contextlib import contextmanager

    modules = []
    @contextmanager
    def module(*args):
        modules.append(args)
        try:
            yield
        finally:
            modules.remove(args)

    with patch("sophon_harness.pulse_audio._inventory", return_value=[{"name": "physical", "channel_map": "mono"}]), \
            patch("sophon_harness.pulse_audio.reap_stale_echo_routes"), \
            patch("sophon_harness.pulse_audio._temporary_module", side_effect=module), \
            patch("sophon_harness.pulse_audio._new_route_name", return_value="phosphor_duplex_123"):
        with echo_cancel("physical", "usb", True, direct_output=True) as route:
            assert route == ("phosphor_duplex_123_input", "phosphor_duplex_123_output")
            assert "sink_name=phosphor_duplex_123_reference" in modules[0]
            assert "sink_master=phosphor_duplex_123_reference" in modules[1]
        assert not modules


def test_reference_congestion_cannot_block_direct_speech():
    from io import BufferedReader, BytesIO
    from sophon_harness.alsa_playback import _copy

    class BusyReference:
        def write(self, block):
            raise BlockingIOError()

    data = b"\x00\x40\x00\xc0" * 3000
    hardware = BytesIO()
    _copy(BufferedReader(BytesIO(data)), hardware, BusyReference(), 1.0)
    assert hardware.getvalue() == data


def test_paired_usb_card_is_reserved_and_restored_on_capture_failure(tmp_path, monkeypatch):
    from sophon_harness import alsa_duplex, alsa_echo, desktop_audio

    source = "alsa_input.usb-ReSpeaker.analog-surround-51"
    sink = "alsa_output.usb-ReSpeaker.iec958-stereo"
    device = "plughw:CARD=Array,DEV=0"
    card = {"name": "alsa_card.usb-ReSpeaker", "active_profile": "duplex", "profiles": {"off": {}, "duplex": {}}}
    props = {"device.name": card["name"], "alsa.id": "Array", "alsa.device": "0"}
    devices = {"cards": [card], "sources": [{"name": source, "properties": props}],
               "sinks": [{"name": sink, "properties": props.copy()}]}
    monkeypatch.setattr(alsa_duplex, "_inventory", devices.get)
    monkeypatch.setattr(alsa_duplex.shutil, "which", lambda _: "/usr/bin/arecord")
    echo = unittest.mock.Mock()
    monkeypatch.setattr(alsa_echo, "HardwareEcho", lambda: echo)

    def switch(command, name, value):
        assert command == "set-card-profile" and name == card["name"]
        card["active_profile"] = value

    monkeypatch.setattr(alsa_duplex, "_pactl", switch)
    assert alsa_duplex.duplex_card(source, sink, 6, 0) == card
    assert alsa_duplex.duplex_card(source, sink, 2, 0) is None
    assert alsa_duplex.duplex_card(source, sink, 6, 1) is None
    devices["sinks"][0]["properties"]["alsa.id"] = "Other"
    assert alsa_duplex.duplex_card(source, sink, 6, 0) is None
    with unittest.TestCase().assertRaises(AudioRouteChanged):
        with alsa_duplex.reserve_card(tmp_path, card, source, sink, device):
            assert card["active_profile"] == "off"
            (tmp_path / "state" / "voice.ready").touch()
            assert alsa_duplex.installed_route(tmp_path, source, sink + ".2") == (source, sink, 6)
            assert alsa_duplex.installed_route(tmp_path, source, "alsa_output.usb-other") is None
            monkeypatch.setattr(desktop_audio, "_inventory", lambda _: [])
            inputs, outputs = desktop_audio.audio_devices(tmp_path)
            assert source in dict(inputs) and sink in dict(outputs)
            raise AudioRouteChanged("capture ended")
    assert card["active_profile"] == "duplex"
    assert not alsa_duplex.profile_record(tmp_path).exists()
    assert alsa_duplex.installed_route(tmp_path, source, sink) is None
    echo.close.assert_called_once()


def test_upgrade_recovers_the_live_reserved_card_from_old_audio_arguments(tmp_path, monkeypatch):
    import json
    from sophon_harness import alsa_duplex

    device = "usb-SEEED_ReSpeaker_4_Mic_Array__UAC1.0_-00"
    card = {"name": f"alsa_card.{device}", "active_profile": "off"}
    microphone = f"alsa_input.{device}.analog-surround-51"
    speaker = f"alsa_output.{device}.iec958-stereo.2"
    active_microphone = microphone + ".2"
    active_speaker = f"alsa_output.{device}.analog-stereo.3"
    record = alsa_duplex.profile_record(tmp_path)
    record.parent.mkdir()
    record.write_text(json.dumps({"card": card["name"], "source": active_microphone, "sink": active_speaker}))
    ready = record.parent / "voice.ready"
    ready.touch()
    monkeypatch.setattr(alsa_duplex, "_inventory", lambda _: [card])

    assert alsa_duplex.installed_route(tmp_path, microphone, speaker) == (active_microphone, active_speaker, 6)
    assert alsa_duplex.installed_route(tmp_path, microphone, "alsa_output.usb-Other.analog-stereo") is None
    assert alsa_duplex.installed_route(tmp_path, "alsa_input.usb-Other.analog-stereo", speaker) is None
    card["active_profile"] = "duplex"
    assert alsa_duplex.installed_route(tmp_path, microphone, speaker) is None


def test_upgrade_preserves_reserved_card_after_desktop_loses_its_capture_profile(tmp_path, monkeypatch):
    import json
    from sophon_harness import alsa_duplex

    source = "alsa_input.usb-Array.analog-surround-51"
    sink = "alsa_output.usb-Array.analog-stereo"
    card = {"name": "alsa_card.usb-Array", "active_profile": "output-only", "profiles": {"duplex": {}}}
    devices = {"cards": [card], "sources": [], "sinks": [{"name": sink, "state": "SUSPENDED"}]}
    record = alsa_duplex.profile_record(tmp_path)
    record.parent.mkdir()
    reservation = {"card": card["name"], "profile": "duplex", "source": source, "sink": sink}
    record.write_text(json.dumps(reservation))
    (record.parent / "voice.ready").touch()
    monkeypatch.setattr(alsa_duplex, "_inventory", devices.get)
    switch = unittest.mock.Mock()
    monkeypatch.setattr(alsa_duplex, "_pactl", switch)

    assert alsa_duplex.installed_route(tmp_path, source, sink) == (source, sink, 6)
    alsa_duplex.restore_profile(tmp_path, source=source, sink=sink)
    switch.assert_called_once_with("set-card-profile", card["name"], "duplex")

    record.write_text(json.dumps(reservation))
    devices["sinks"][0]["state"] = "RUNNING"
    alsa_duplex.restore_profile(tmp_path, source=source, sink=sink)
    switch.assert_called_once()
    assert record.is_file()


def test_hardware_echo_keeps_the_selected_mic_during_silence():
    import numpy as np
    import pytest
    from sophon_harness.alsa_echo import HardwareEcho

    try:
        echo = HardwareEcho()
    except OSError:
        pytest.skip("libspeexdsp is unavailable")
    try:
        frame = np.zeros((320, 6), dtype=np.int16)
        frame[:, 0] = np.arange(320)
        assert echo.process(frame) == frame[:, 0].tobytes()
        frame[:, 5] = 4000
        assert echo.process(frame) == bytes(640)
    finally:
        echo.close()
