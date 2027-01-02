from collections import deque
from contextlib import nullcontext
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    from sophon_harness.duplex_voice import DuplexVoice
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime
    from training_suite.sophon_vad import SpeechBoundary
except ModuleNotFoundError as error:
    if error.name != "training_suite":
        raise
    DuplexVoice = None


def frame(value):
    return bytes([value]) * INPUT_FRAME_BYTES


class _Backplane:
    tool_rounds = 2

    def __init__(self, with_tool):
        self.with_tool = with_tool
        self.inputs = []
        self.staged = Event()

    def interruptible(self, _cancelled):
        return nullcontext()

    def complete_turn(self, messages, *, media, tools, audio_index, max_new_tokens, cancelled):
        if self.with_tool and messages[-1]["role"] == "user":
            self.inputs.append(media.pcm)
            self.staged.set()
            return NativeAssistantTurn("", (NativeToolCall("clock", "clock", {}),))
        self.inputs.append(media.pcm)
        self.staged.set()
        return NativeAssistantTurn("An audible answer.", ())


class _Speech:
    def __init__(self):
        self.cancelled = Event()
        self.more = None

    def frames(self, text, language, *, cancelled):
        try:
            yield b"\x11\x11" * 960
            if self.more is not None and self.more.wait(1):
                yield b"\x11\x11" * 12_000
            cancelled.wait(2)
        finally:
            if cancelled.is_set():
                self.cancelled.set()


class _Tools:
    password_request = None

    def __init__(self):
        self.dispatches = []

    def run_committed_turn(self, runtime, messages, **options):
        schema = {"type": "function", "function": {"name": "clock", "parameters": {"type": "object"}}}

        def dispatch(call, _cancelled):
            self.dispatches.append(call.id)
            return NativeToolResult(call, "ok", {"hour": 12})

        yield from runtime.run_committed_turn(messages, tools=[schema], dispatch=dispatch, **options)


@unittest.skipIf(DuplexVoice is None, "requires the pinned Fine-Tuning Suite source")
class DuplexVoiceTests(unittest.TestCase):
    def make_loop(self, boundaries, *, with_tool, prebuffer_ms=0):
        backplane, speech, tools = _Backplane(with_tool), _Speech(), _Tools()
        runtime = NativeTurnRuntime(backplane, speech)
        events = []
        detector = SimpleNamespace(feed=lambda seq, _pcm: boundaries.get(seq, ()))
        loop = DuplexVoice(
            {"max_new_tokens": 64, "language": "en", "system_prompt": "Reply briefly.",
             "playback_prebuffer_ms": prebuffer_ms},
            runtime, lambda pcm, _cancelled: SimpleNamespace(pcm=pcm, user_text="Audible input."),
            tools, detector, lambda: subprocess.Popen(["cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL),
            password_reply=lambda *_: self.fail("unexpected password turn"), log=lambda **fields: events.append(fields),
        )
        self.addCleanup(loop.close)
        return loop, backplane, speech, tools, events

    def test_native_backchannel_preserves_the_paused_generation(self):
        loop, _, _, _, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("draft", 1, 1), SpeechBoundary("commit", 1, 1)],
            2: [SpeechBoundary("interruption_pending", 2)],
            3: [SpeechBoundary("backchannel", 3, 2)],
        }, with_tool=False)
        loop.feed(0, frame(1))
        loop.feed(1, frame(2))
        self.play_until(loop, lambda: loop.turn is not None and loop.turn.first_pcm)
        prior = loop.turn
        loop.boundary.interruption_pending = True
        loop.feed(2, frame(3))
        loop.play()
        self.assertIs(loop.turn, prior)
        loop.boundary.interruption_pending = False
        loop.feed(3, frame(4))
        self.assertIs(loop.turn, prior)
        self.assertFalse(loop.speaking)
        self.assertFalse(any(e["event"] == "barge_in" for e in events))
        self.assertTrue(any(e["event"] == "backchannel" for e in events))

    def test_resource_inventory_is_prefetched_and_reused_during_resumed_speech(self):
        loop, _, _, tools, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("speech_resumed", 1)],
        }, with_tool=False)
        calls = []
        snapshot = ({"audio_output": 1}, {}, None, {})
        def inventory():
            calls.append(True)
            return snapshot
        tools.current_resources = inventory
        loop.feed(0, frame(1))
        pending = loop.resource_future
        self.assertEqual(pending.result(timeout=2), snapshot)
        loop.feed(1, frame(1))
        self.assertIs(loop.resource_future, pending)
        self.assertEqual(calls, [True])
        self.assertEqual([row["event"] for row in events if row["event"].startswith("resource_inventory")],
                         ["resource_inventory_started", "resource_inventory_finished"])

    def play_until(self, loop, predicate):
        deadline = time.monotonic() + 1.0
        while not predicate() and time.monotonic() < deadline:
            loop.play()
            time.sleep(0.005)
        self.assertTrue(predicate())

    def test_pending_reply_survives_model_classified_background_speech(self):
        loop, backplane, _, _, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("draft", 1, 1), SpeechBoundary("commit", 1, 1)],
            25: [SpeechBoundary("speech_started", 25)],
            28: [SpeechBoundary("draft", 28, 28), SpeechBoundary("commit", 28, 28)],
        }, with_tool=False)
        release = Event()
        started = Event()
        captured = []
        previous_requests = []
        original = backplane.complete_turn

        def complete(*args, **kwargs):
            started.set()
            release.wait(2)
            return original(*args, **kwargs)

        def classify(pcm, **kwargs):
            captured.append(pcm)
            previous_requests.append(kwargs["previous_request"])
            return "background"

        backplane.complete_turn = complete
        backplane.classify_interruption_audio = classify
        self.addCleanup(release.set)
        loop.feed(0, frame(1))
        loop.feed(1, frame(2))
        self.assertTrue(started.wait(1))
        prior = loop.turn
        for seq in range(2, 29):
            loop.feed(seq, frame(seq + 1))
        self.play_until(loop, lambda: any(e["event"] == "interruption_disposition" for e in events))
        self.assertIs(loop.turn, prior)
        self.assertEqual(captured, [b"".join(frame(seq + 1) for seq in range(6, 29))])
        self.assertEqual(previous_requests, ["Audible input."])
        self.assertFalse(any(e["event"] == "barge_in" for e in events))
        release.set()
        self.play_until(loop, lambda: loop.player is not None)

    def test_late_continuation_assessment_revises_unheard_request(self):
        loop, backplane, _, _, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("draft", 1, 1), SpeechBoundary("commit", 1, 1)],
            25: [SpeechBoundary("speech_started", 25)],
            28: [SpeechBoundary("draft", 28, 28), SpeechBoundary("commit", 28, 28)],
        }, with_tool=False)
        started, release = Event(), Event()
        original = backplane.complete_turn

        def complete(*args, **kwargs):
            started.set()
            release.wait(2)
            return original(*args, **kwargs)

        backplane.complete_turn = complete
        backplane.classify_interruption_audio = lambda pcm, **kwargs: "continue"
        self.addCleanup(release.set)
        loop.feed(0, frame(1))
        loop.feed(1, frame(2))
        self.assertTrue(started.wait(1))
        prior = loop.turn
        for seq in range(2, 29):
            loop.feed(seq, frame(seq + 1))
        prior.media.request_complete = True
        self.play_until(loop, lambda: any(e["event"] == "interruption_disposition" for e in events))
        self.assertIsNot(loop.turn, prior)
        self.assertTrue(next(e["merged"] for e in events if e["event"] == "barge_in"))
        self.assertEqual(next(e["decision"] for e in events if e["event"] == "interruption_disposition"), "continue")
        release.set()
        self.play_until(loop, lambda: loop.player is not None)

    def test_pending_reply_is_replaced_by_model_admitted_new_request(self):
        loop, backplane, _, _, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("draft", 1, 1), SpeechBoundary("commit", 1, 1)],
            25: [SpeechBoundary("speech_started", 25)],
            28: [SpeechBoundary("draft", 28, 28), SpeechBoundary("commit", 28, 28)],
        }, with_tool=False)
        started = Event()
        original = backplane.complete_turn

        def complete(*args, **kwargs):
            if not started.is_set():
                started.set()
                kwargs["cancelled"].wait(2)
                return None
            return original(*args, **kwargs)

        backplane.complete_turn = complete
        backplane.classify_interruption_audio = lambda pcm, **kwargs: "interrupt"
        loop.feed(0, frame(1))
        loop.feed(1, frame(2))
        self.assertTrue(started.wait(1))
        prior = loop.turn.generation
        for seq in range(2, 29):
            loop.feed(seq, frame(seq + 1))
        self.play_until(loop, lambda: loop.player is not None)
        self.assertGreater(loop.turn.generation, prior)
        self.assertEqual(backplane.inputs[-1], b"".join(frame(seq + 1) for seq in range(6, 29)))
        self.assertTrue(any(e["event"] == "barge_in" and e["generation"] == prior for e in events))

    def test_native_speech_failure_reports_real_error_and_retains_interrupted_history(self):
        from sophon_harness.duplex_voice import _Turn
        from training_suite.sophon_runtime import NativeSpeechFailure

        loop, _, _, _, events = self.make_loop({}, with_tool=False)
        turn = _Turn(1, generation=2, heard="Describe a garden.", received=32000, submitted=16000)
        loop._event(turn, NativeSpeechFailure("Synthesis deadline exceeded", "SophonSpeechDeadlineExceeded"))
        self.assertTrue(turn.failed)
        self.assertEqual(turn.failure_type, "SophonSpeechDeadlineExceeded")
        self.assertEqual(turn.history(interrupted=True, now=1.0)[0]["_phosphor_interrupted"], turn.failure_type)
        event = events[-1]
        self.assertEqual(event["event"], "voice_speech_failed")
        self.assertEqual(event["detail"], "Synthesis deadline exceeded")
        self.assertEqual(event["received_pcm_bytes"], 32000)
        self.assertEqual(event["submitted_pcm_bytes"], 16000)

    def test_close_records_completed_tool_receipts_from_unfinished_playback(self):
        from sophon_harness.duplex_voice import _Turn

        loop, _, _, _, _ = self.make_loop({}, with_tool=False)
        recorded = []
        loop.recorder = SimpleNamespace(record=recorded.append)
        turn = loop.turn = _Turn(1, generation=2, heard="Inspect a file.", committed_at=time.monotonic())
        call = NativeToolCall("check", "inspect", {})
        loop._event(turn, NativeAssistantTurn("", (call,)))
        loop._event(turn, NativeToolResult(call, "ok", {"count": 2}))
        loop._event(turn, NativeAssistantTurn("Verification complete.", ()))
        loop.close()
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0][0]["_phosphor_interrupted"], True)
        self.assertEqual(recorded[0][-1]["role"], "tool")
        self.assertNotIn("Verification complete.", str(recorded[0]))
        loop.close()
        self.assertEqual(len(recorded), 1)

    def test_short_progress_segment_releases_prebuffer_while_tool_is_waiting(self):
        from sophon_harness.duplex_voice import _Turn
        from training_suite.sophon_runtime import NativeSpeechFrame, NativeSpeechSegmentDone

        loop, _, _, _, events = self.make_loop({}, with_tool=False)
        turn = _Turn(1, generation=2, heard="Inspect a file.", committed_at=time.monotonic())
        call = NativeToolCall("check", "inspect", {})
        loop._event(turn, NativeAssistantTurn("Checking.", (call,)))
        loop._event(turn, NativeSpeechFrame(b"\x01\x00" * 20))
        self.assertFalse(turn.segment_complete)
        loop._event(turn, NativeSpeechSegmentDone())
        self.assertTrue(turn.segment_complete)
        self.assertFalse(turn.ended)
        self.assertEqual(turn.speech[-1].end, 40)
        self.assertEqual(events[-1]["event"], "voice_progress_segment_done")

    def test_direct_player_drains_each_completed_segment_during_tool_wait(self):
        from sophon_harness.duplex_voice import _Turn
        from training_suite.sophon_runtime import NativeSpeechFrame, NativeSpeechSegmentDone

        loop, _, _, _, _ = self.make_loop({}, with_tool=False)
        loop.direct_playback = True
        turn = loop.turn = _Turn(1, generation=2, committed_at=time.monotonic())
        call = NativeToolCall("check", "inspect", {})
        loop._event(turn, NativeAssistantTurn("Checking.", (call,)))
        loop._event(turn, NativeSpeechFrame(b"\x11\x11" * 1000))
        loop._event(turn, NativeSpeechSegmentDone())
        loop.play()
        self.assertTrue(loop.player.stdin.closed)
        self.play_until(loop, lambda: loop.player is None)
        self.assertIs(loop.turn, turn)
        self.assertFalse(turn.ended)
        loop._event(turn, NativeAssistantTurn("Finished.", ()))
        loop._event(turn, NativeSpeechFrame(b"\x22\x22" * 1000))
        loop._event(turn, NativeSpeechSegmentDone())
        loop.play()
        self.assertEqual(turn.submitted, 4000)
        self.assertTrue(loop.player.stdin.closed)

    def test_resuming_a_draft_keeps_audio_and_prevents_speculative_tool_execution(self):
        loop, backplane, speech, tools, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("draft", 1, 1)],
            2: [SpeechBoundary("speech_resumed", 2)],
            3: [SpeechBoundary("draft", 3, 3)],
            4: [SpeechBoundary("commit", 4, 3)],
            5: [SpeechBoundary("speech_started", 5)],
        }, with_tool=True)
        loop.feed(0, frame(1))
        loop.feed(1, frame(2))
        self.assertTrue(backplane.staged.wait(1))
        self.assertEqual(tools.dispatches, [])
        self.assertIsNone(loop.player)
        backplane.staged.clear()
        loop.feed(2, frame(3))
        loop.feed(3, frame(4))
        self.assertTrue(backplane.staged.wait(1))
        self.assertEqual(backplane.inputs[-1], frame(1) + frame(2) + frame(3) + frame(4))
        self.assertEqual(tools.dispatches, [])
        loop.feed(4, frame(0))
        self.play_until(loop, lambda: loop.player is not None)
        player = loop.player
        self.assertEqual(tools.dispatches, ["clock"])
        loop.feed(5, frame(5))
        self.assertIsNotNone(player.poll())
        self.assertTrue(speech.cancelled.wait(1))
        self.assertIn("draft_revised", [event["event"] for event in events])
        interruption = next(event for event in events if event["event"] == "barge_in")
        self.assertFalse(interruption["merged"])

    def test_continuous_microphone_input_does_not_terminate_the_capture_loop(self):
        loop, backplane, _, tools, _ = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1501: [SpeechBoundary("draft", 1501, 1501)],
            1502: [SpeechBoundary("commit", 1502, 1501)],
        }, with_tool=True)
        for seq in range(1502):
            loop.feed(seq, frame(seq % 256))
        self.assertTrue(backplane.staged.wait(1))
        self.assertEqual(backplane.inputs[-1], b"".join(frame(seq % 256) for seq in range(2, 1502)))
        self.assertEqual(tools.dispatches, [])
        loop.feed(1502, frame(0))
        self.play_until(loop, lambda: loop.player is not None)
        self.assertEqual(tools.dispatches, ["clock"])

    def test_early_barge_in_merges_audio_before_any_tool_dispatch(self):
        loop, backplane, _, _, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0)],
            1: [SpeechBoundary("draft", 1, 1), SpeechBoundary("commit", 1, 1)],
            2: [SpeechBoundary("speech_started", 2)],
            3: [SpeechBoundary("draft", 3, 3)],
        }, with_tool=False)
        loop.feed(0, frame(1))
        loop.feed(1, frame(2))
        self.play_until(loop, lambda: loop.player is not None)
        backplane.staged.clear()
        loop.feed(2, frame(3))
        loop.feed(3, frame(4))
        self.assertTrue(backplane.staged.wait(1))
        self.assertEqual(backplane.inputs[-1], frame(1) + frame(2) + frame(3) + frame(4))
        self.assertTrue(next(event for event in events if event["event"] == "barge_in")["merged"])

    def test_playback_accumulates_short_chunks_before_starting(self):
        loop, _, speech, _, events = self.make_loop({
            0: [SpeechBoundary("speech_started", 0), SpeechBoundary("draft", 0, 0), SpeechBoundary("commit", 0, 0)],
        }, with_tool=False, prebuffer_ms=500)
        speech.more = Event()
        loop.feed(0, frame(1))
        self.play_until(loop, lambda: bool(loop.pending_audio))
        self.assertIsNone(loop.player)
        speech.more.set()
        self.play_until(loop, lambda: loop.player is not None)
        self.assertIn("first_non_silent_pcm", [event["event"] for event in events])

    def test_local_observatory_records_recognized_and_drained_speech(self):
        from sophon_harness.runtime_observatory import read_events

        loop, backplane, speech, _, journal = self.make_loop({
            0: [SpeechBoundary("speech_started", 0), SpeechBoundary("draft", 0, 0), SpeechBoundary("commit", 0, 0)],
        }, with_tool=False)
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        loop.preferences_root = Path(root.name)
        loop.embed = lambda pcm, _cancelled: SimpleNamespace(pcm=pcm, user_text="")
        complete = backplane.complete_turn

        def frames(*_args, **_options):
            yield b"\x11\x11" * 960

        def recognize(*args, media, **kwargs):
            media.reference_transcript = "Words recognized after encoding."
            return complete(*args, media=media, **kwargs)

        backplane.complete_turn = recognize
        speech.frames = frames
        loop.feed(0, frame(1))
        self.play_until(loop, lambda: any(event["event"] == "turn_complete" for event in journal))
        packets = read_events(loop.preferences_root, include_details=True)
        self.assertEqual([(packet["event"], packet["detail"]) for packet in packets], [
            ("voice_transcript", "Words recognized after encoding."), ("voice_played", "An audible answer."),
        ])
        self.assertFalse(any("detail" in event or "transcript" in event for event in journal))

    def test_slow_synthesis_waits_for_contiguous_pcm_without_stalling_capture(self):
        from sophon_harness.duplex_voice import _Turn
        from training_suite.sophon_runtime import NativeSpeechFrame, NativeSpeechSegmentDone

        for streaming in ("0", "1"):
            with self.subTest(streaming=streaming), patch.dict("os.environ", {
                "PHOSPHOR_UNIFIED_MEMORY": "1",
                "PHOSPHOR_TEST_MODEL_FLOOR": "phosphor",
                "PHOSPHOR_STREAMING_PLAYBACK": streaming,
            }):
                loop, _, _, _, _ = self.make_loop({}, with_tool=False, prebuffer_ms=200)
                turn = _Turn(1, generation=1, committed_at=0)
                loop._event(turn, NativeAssistantTurn("An audible answer.", ()))
                frame = NativeSpeechFrame(b"\x11\x11" * 12000)
                with patch("sophon_harness.duplex_voice.time.monotonic", side_effect=[0.2, 0.2, 0.9, 1.6, 2.3]):
                    for _ in range(4):
                        loop._event(turn, frame)
                self.assertFalse(loop._playback_ready(turn))
                loop._event(turn, NativeSpeechSegmentDone())
                self.assertTrue(loop._playback_ready(turn))
                self.assertEqual(loop.pending_audio, frame.pcm * 4)

    def test_native_stream_releases_approved_frames_on_refill(self):
        from sophon_harness.duplex_voice import _Turn
        from training_suite.sophon_runtime import NativeSpeechFrame

        with patch.dict("os.environ", {"PHOSPHOR_UNIFIED_MEMORY": "1",
                                       "PHOSPHOR_TEST_MODEL_FLOOR": "phosphor",
                                       "PHOSPHOR_STREAMING_PLAYBACK": "1"}):
            loop, _, _, _, _ = self.make_loop({}, with_tool=False, prebuffer_ms=200)
        turn = _Turn(1, generation=1, committed_at=0)
        loop._event(turn, NativeSpeechFrame(b"\x11\x11" * 7680))
        self.assertFalse(loop._playback_ready(turn))
        loop._event(turn, NativeSpeechFrame(b"\x11\x11" * 3840))
        self.assertTrue(loop._playback_ready(turn))
        turn.submitted = turn.received
        turn.first_pcm = True
        loop.pending_audio.clear()
        loop._event(turn, NativeSpeechFrame(b"\x11\x11" * 7680))
        self.assertTrue(loop._playback_ready(turn))

    def test_native_stream_uses_the_same_lead_with_both_hardware_drivers(self):
        from sophon_harness.duplex_voice import _Turn
        from training_suite.sophon_runtime import NativeSpeechFrame

        with patch.dict("os.environ", {"PHOSPHOR_UNIFIED_MEMORY": "1", "PHOSPHOR_TEST_MODEL_FLOOR": "phosphor",
                                       "PHOSPHOR_STREAMING_PLAYBACK": "1"}):
            for direct in (False, True):
                loop, _, _, _, _ = self.make_loop({}, with_tool=False, prebuffer_ms=200)
                loop.direct_playback = direct
                turn = _Turn(1, generation=1, committed_at=0)
                with patch("sophon_harness.duplex_voice.time.monotonic", side_effect=[0.1, 0.1, 0.22]):
                    loop._event(turn, NativeSpeechFrame(b"\x11\x11" * 3840))
                    self.assertFalse(loop._playback_ready(turn))
                    loop._event(turn, NativeSpeechFrame(b"\x11\x11" * 7680))
                    self.assertTrue(loop._playback_ready(turn))

    def test_fast_synthesis_streams_and_rebuffer_waits_for_segment_end(self):
        from sophon_harness.duplex_voice import _Turn
        from training_suite.sophon_runtime import NativeSpeechFrame, NativeSpeechSegmentDone

        with patch.dict("os.environ", {"PHOSPHOR_UNIFIED_MEMORY": "1"}):
            loop, _, _, _, _ = self.make_loop({}, with_tool=False, prebuffer_ms=900)
        turn = _Turn(1, generation=1, committed_at=0)
        frame = NativeSpeechFrame(b"\x11\x11" * 12000)
        with patch("sophon_harness.duplex_voice.time.monotonic", side_effect=[0.2, 0.2, 0.6, 1.0]):
            for _ in range(3):
                loop._event(turn, frame)
        self.assertTrue(loop._playback_ready(turn))
        turn.submitted = turn.received
        self.assertFalse(loop._playback_ready(turn))
        loop._event(turn, NativeSpeechSegmentDone())
        self.assertTrue(loop._playback_ready(turn))

    def test_discrete_playback_keeps_slow_pcm_contiguous_and_fast_onset(self):
        from sophon_harness.duplex_voice import _Turn
        from training_suite.sophon_runtime import NativeSpeechFrame, NativeSpeechSegmentDone

        frames = [NativeSpeechFrame(bytes([value, value]) * 7680) for value in range(1, 5)]
        for fast_start in (False, True):
            with self.subTest(fast_start=fast_start), patch.dict("os.environ", {"PHOSPHOR_UNIFIED_MEMORY": "0"}):
                loop, _, _, _, events = self.make_loop({}, with_tool=False, prebuffer_ms=200)
                loop.turn = _Turn(1, generation=1, committed_at=0)
                player = Mock()
                player.stdin.closed = False
                player.poll.return_value = 0
                loop.start_player = lambda: player
                pending = deque()
                writes = []
                rendered = bytearray()
                now = 0.0

                def receive(timeout):
                    return SimpleNamespace(generation=1, event=pending.popleft()) if pending else None

                def write(_fd, pcm):
                    writes.append((now, len(pcm)))
                    rendered.extend(pcm)
                    return len(pcm)

                def tick(at, *arrivals):
                    nonlocal now
                    now = at
                    pending.extend(arrivals)
                    loop.play()

                with (patch.object(loop.session, "receive", receive),
                      patch("sophon_harness.duplex_voice.time.monotonic", side_effect=lambda: now),
                      patch("sophon_harness.duplex_voice.os.set_blocking"),
                      patch("sophon_harness.duplex_voice.os.write", side_effect=write)):
                    tick(1.0, frames[0])
                    self.assertEqual(writes, [])
                    if fast_start:
                        tick(1.2, frames[1])
                        onset = [(1.2, len(frames[0].pcm) + len(frames[1].pcm))]
                        tail = frames[2:]
                        tick(1.82)
                        self.assertFalse(any(e["event"] == "voice_playback_refill_requested" for e in events))
                        # The next poll sees a new packet after the previous queue ran dry.
                        tick(1.90, frames[2])
                    else:
                        tick(1.6, frames[1])
                        tick(2.2, frames[2])
                        onset = []
                        tail = frames
                    self.assertEqual(writes, onset)
                    tick(2.8, frames[3])
                    self.assertEqual(writes, onset)
                    tick(2.9, NativeSpeechSegmentDone())
                    self.assertEqual(writes, onset + [(2.9, sum(len(frame.pcm) for frame in tail))])
                self.assertTrue(rendered == b"".join(frame.pcm for frame in frames), "PCM arrived missing or out of order")
                self.assertEqual(sum(e["event"] == "voice_playback_refill_requested" for e in events), int(fast_start))
                self.assertEqual(loop.turn.submitted, loop.turn.received)


    def test_discrete_followup_waits_for_new_cadence_after_slow_segment(self):
        from sophon_harness.duplex_voice import _Turn
        from training_suite.sophon_runtime import NativeSpeechFrame, NativeSpeechSegmentDone

        with patch.dict("os.environ", {"PHOSPHOR_UNIFIED_MEMORY": "0"}):
            loop, _, _, _, _ = self.make_loop({}, with_tool=False, prebuffer_ms=200)
        turn = _Turn(1, generation=1, committed_at=0)
        frame = NativeSpeechFrame(b"\x11\x11" * 11520)
        with patch("sophon_harness.duplex_voice.time.monotonic", side_effect=[0.1, 0.1, 1.0, 2.0, 2.00004, 2.2]):
            loop._event(turn, NativeAssistantTurn("Checking.", ()))
            loop._event(turn, frame)
            loop._event(turn, frame)
            self.assertFalse(loop._playback_ready(turn))
            loop._event(turn, NativeSpeechSegmentDone())
            self.assertTrue(loop._playback_ready(turn))
            loop.pending_audio.clear()
            turn.submitted = turn.received

            loop._event(turn, NativeAssistantTurn("Here is what I found.", ()))
            loop._event(turn, frame)
            self.assertFalse(loop._playback_ready(turn))
            loop._event(turn, frame)
            self.assertFalse(loop._playback_ready(turn))
            loop._event(turn, frame)
            self.assertTrue(loop._playback_ready(turn))


def test_learned_duplex_activation_checks_the_encoder_qualification(tmp_path, monkeypatch):
    import json
    from sophon_harness.learned_duplex import load_turn_policy

    root = tmp_path / "component"
    root.mkdir()
    monkeypatch.setenv("PHOSPHOR_DUPLEX_COMPONENT", str(root))
    monkeypatch.setenv("PHOSPHOR_DUPLEX_UPSTREAM", str(tmp_path))
    events = []
    log = lambda **fields: events.append(fields)
    assert load_turn_policy(log) is None
    (root / "readout.json").write_text(json.dumps({"readout_sha256": "selected-head"}))
    (root / "qualification.json").write_text(json.dumps({"checkpoint_sha256": "selected-head",
        "encoder_sha256": "different-encoder", "gates": {"within_pause_false_release": True,
        "backchannel_false_release": True, "handoff_teacher_retention": True}}))
    (root / "encoder.json").write_text(json.dumps({"files": {"encoder.safetensors": {"sha256": "active-encoder"}}}))
    assert load_turn_policy(log) is None
    assert events[-1]["event"] == "duplex_turn_policy_unavailable"
