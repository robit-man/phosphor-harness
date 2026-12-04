import unittest

from sophon_harness.playback_rearm import PlaybackRearm


class PlaybackRearmTest(unittest.TestCase):
    def test_waits_for_settle_and_quiet_after_a_playback_tail(self):
        gate = PlaybackRearm(settle_frames=2, quiet_frames=3)
        probabilities = [0.0, 0.0, 0.86, 0.5, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0]
        self.assertEqual([gate.advance(score) for score in probabilities],
                         [False] * 9 + [True])

    def test_silence_rearms_after_the_minimum_delay(self):
        gate = PlaybackRearm()
        self.assertEqual([gate.advance(0.0) for _ in range(14)], [False] * 13 + [True])


if __name__ == "__main__":
    unittest.main()
