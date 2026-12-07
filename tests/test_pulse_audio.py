import unittest
from unittest.mock import patch

from sophon_harness.pulse_audio import CAPTURE_ID_PROPERTY, AudioRouteChanged, restore_capture, select_input


class PulseAudioTests(unittest.TestCase):
    def test_respeaker_is_preferred_without_overriding_an_explicit_device(self):
        preferred = "alsa_input.usb-ReSpeaker.multichannel-input"
        other = "alsa_input.platform-default.analog-stereo"
        sources = [{"name": name} for name in (other, "nx_remapped_out", preferred, preferred + ".monitor")]
        self.assertEqual(select_input(sources, None, "nx_remapped_out"), preferred)
        self.assertEqual(select_input(sources, other, preferred), other)
        self.assertEqual(select_input(sources[:2], None, "nx_remapped_out"), other)
        self.assertIsNone(select_input(sources[:2], preferred, other))

    def test_route_restore_distinguishes_capture_streams_with_the_same_pid(self):
        sources = [{"index": 9, "name": "phosphor_input"}]
        streams = [
            {"index": 11, "source": 1, "properties": {"application.process.id": "100", CAPTURE_ID_PROPERTY: "other"}},
            {"index": 12, "source": 1, "properties": {"application.process.id": "100", CAPTURE_ID_PROPERTY: "ours"}},
        ]
        with patch("sophon_harness.pulse_audio._inventory", return_value=streams), \
                patch("sophon_harness.pulse_audio._pactl") as pactl:
            self.assertTrue(restore_capture("ours", "phosphor_input", sources))
            pactl.assert_called_once_with("move-source-output", "12", "phosphor_input")
            streams[1]["source"] = 9
            self.assertFalse(restore_capture("ours", "phosphor_input", sources))
            with self.assertRaises(AudioRouteChanged):
                restore_capture("closed", "phosphor_input", sources)
            with self.assertRaises(AudioRouteChanged):
                restore_capture("ours", "phosphor_input", [])
            streams[0]["properties"][CAPTURE_ID_PROPERTY] = "ours"
            with self.assertRaises(AudioRouteChanged):
                restore_capture("ours", "phosphor_input", sources)
            self.assertEqual(pactl.call_count, 1)
