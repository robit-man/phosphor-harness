import unittest
from unittest.mock import patch

from sophon_harness.pulse_audio import AudioRouteChanged, restore_capture, select_input


class PulseAudioTests(unittest.TestCase):
    def test_respeaker_is_preferred_without_overriding_an_explicit_device(self):
        preferred = "alsa_input.usb-ReSpeaker.multichannel-input"
        other = "alsa_input.platform-default.analog-stereo"
        sources = [{"name": name} for name in (other, "nx_remapped_out", preferred, preferred + ".monitor")]
        self.assertEqual(select_input(sources, None, "nx_remapped_out"), preferred)
        self.assertEqual(select_input(sources, other, preferred), other)
        self.assertEqual(select_input(sources[:2], None, "nx_remapped_out"), other)
        self.assertIsNone(select_input(sources[:2], preferred, other))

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
