"""Publish voice phases for the tray and the background inference worker."""

import json
import time

from .control import write_file


PHASES = {
    "listening": "listening",
    "turn_complete": "listening",
    "turn_ignored": "listening",
    "turn_failed": "listening",
    "microphone_reconnecting": "waiting",
    "speech_detected": "hearing",
    "client.speech_detected": "hearing",
    "draft_started": "thinking",
    "turn_committed": "thinking",
    "interruption_captured": "thinking",
    "interruption_assessment_started": "thinking",
    "input.committed": "thinking",
    "first_non_silent_pcm": "speaking",
    "progress_voice": "speaking",
    "reasoning_audio_stopped": "thinking",
    "client.playback_opened": "speaking",
    "client.playback_drained": "listening",
    "client.playback_aborted": "hearing",
}


class TurnAdmission:
    """Reserve memory once per turn, including any speech resumed during it."""

    def __init__(self, state):
        self.state = state
        self.active = False

    def check(self, event):
        from scripts.context_size import backplane_sleeping, check_turn_memory

        if PHASES.get(event) == "listening":
            self.active = False
        if event == "listening":
            return {"available_bytes": check_turn_memory(event, state=self.state)}
        if event != "speech_detected" or self.active:
            return {}
        try:
            sleeping = backplane_sleeping()
        except (OSError, ValueError, AttributeError):
            # The live memory watchdog remains active while the server wakes.
            sleeping = False
        available = check_turn_memory(event, state=self.state, sleeping=sleeping)
        self.active = True
        return {"available_bytes": available, "sleeping": sleeping}


def publish_activity(root, event, *, available_bytes=None, sleeping=False):
    phase = PHASES.get(event)
    if root is not None and phase is not None:
        activity = {"phase": phase, "since": time.monotonic(), "event": event}
        if available_bytes is not None:
            activity["available_bytes"] = available_bytes
            if sleeping:
                activity["sleeping"] = True
        write_file(root / "state/voice-activity.json", json.dumps(activity) + "\n")
