"""Require a quiet microphone interval after the speaker has drained."""

from dataclasses import dataclass


@dataclass
class PlaybackRearm:
    """Ignore the playback tail, then wait for consecutive quiet frames."""

    settle_frames: int = 8
    quiet_frames: int = 6
    quiet_threshold: float = 0.38
    frames_seen: int = 0
    consecutive_quiet: int = 0

    def advance(self, probability: float) -> bool:
        self.frames_seen += 1
        if self.frames_seen <= self.settle_frames:
            return False
        self.consecutive_quiet = self.consecutive_quiet + 1 if probability < self.quiet_threshold else 0
        return self.consecutive_quiet >= self.quiet_frames
