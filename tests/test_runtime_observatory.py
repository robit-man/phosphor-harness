from sophon_harness.runtime_observatory import event_packet, publish_runtime_event, read_events


def test_native_recall_observatory_retains_bounded_provenance():
    packet = event_packet({"event": "neural_memory_recalled", "status": "ok", "fact_id": "a13b",
                           "source_event_ids": [42, 7, -1, "private", True], "text": "private content"})
    assert packet["fact_id"] == "a13b"
    assert packet["source_event_ids"] == [42, 7]
    assert "text" not in packet


def test_runtime_scope_records_measured_timing_without_private_content(tmp_path):
    publish_runtime_event(tmp_path, {"event": "voice_model_timing", "generation": 4, "stage": "native",
                                    "elapsed_s": 2.34, "prompt_tokens": 500, "completion_tokens": 24,
                                    "thinking_enabled": True, "reasoning_budget_tokens": 64,
                                    "prefill_ms": 180.0, "decode_ms": 2000.0,
                                    "transcript": "private words", "authorization": "secret"})
    publish_runtime_event(tmp_path, {"event": "tool_result", "name": "web_search", "status": "ok",
                                    "data": {"private": "result"}})
    events = read_events(tmp_path)
    assert [event["channel"] for event in events] == ["INFERENCE", "TOOLS"]
    assert events[0]["elapsed_s"] == 2.34
    assert events[0]["completion_tokens"] == 24
    assert events[0]["thinking_enabled"] is True
    assert events[0]["reasoning_budget_tokens"] == 64
    assert events[0]["prefill_ms"] == 180.0
    assert events[0]["decode_ms"] == 2000.0
    assert events[1]["name"] == "web_search"
    assert "transcript" not in events[0] and "authorization" not in events[0]
    assert "data" not in events[1]
    assert (tmp_path / "state/runtime-observatory.jsonl").stat().st_mode & 0o077 == 0


def test_new_runtime_activity_is_retained_without_private_payload():
    packet = event_packet({"event": "new_runtime_operation", "elapsed_s": 1.25,
                           "status": "ok", "transcript": "private"})
    assert packet["channel"] == "SYSTEM"
    assert packet["elapsed_s"] == 1.25
    assert "transcript" not in packet
    assert event_packet({"event": None}) is None


def test_only_the_local_scope_reads_bounded_voice_and_memory_details(tmp_path):
    for kind, detail in (("voice_transcript", "What did you hear?\n"), ("voice_played", "I heard your question."),
                         ("memory_consolidation_finished", "Stored episode."), ("tool_result", "private tool data")):
        publish_runtime_event(tmp_path, {"event": kind, "detail": "untrusted payload", "event_id": 42}, detail=detail)
    assert all("detail" not in row for row in read_events(tmp_path))
    records = read_events(tmp_path, include_details=True)
    assert [record.get("detail") for record in records] == [
        "What did you hear?", "I heard your question.", "Stored episode.", None,
    ]
    assert records[2]["event_id"] == 42
    assert "detail" not in event_packet({"event": "voice_transcript", "detail": "journal payload"})


def test_background_decode_keeps_its_task_identity():
    packet = event_packet({"event": "background_task_decode", "task_id": "task-abc",
                           "stop_reason": "eos", "prompt_tokens": 800, "text": "private"})
    assert packet["task_id"] == "task-abc"
    assert packet["stop_reason"] == "eos"
    assert packet["prompt_tokens"] == 800
    assert "text" not in packet


def test_conversation_activity_context_uses_completed_and_open_observations(tmp_path):
    from sophon_harness.runtime_observatory import activity_context
    from sophon_harness.voice_activity import publish_activity

    publish_activity(tmp_path, "turn_committed")
    publish_runtime_event(tmp_path, {"event": "memory_consolidation_started", "activity_id": "memory-a", "phase": "start"})
    publish_runtime_event(tmp_path, {"event": "memory_consolidation_finished", "activity_id": "memory-a", "phase": "end", "status": "ok"})
    publish_runtime_event(tmp_path, {"event": "voice_model_started", "request_id": "model-a", "stage": "native", "phase": "start"})
    context = activity_context(tmp_path)
    assert context["voice_phase"] == "thinking"
    assert any(row["channel"] == "MEMORY" and row["status"] == "ok" and "ended_seconds_ago" in row
               for row in context["latest_completed_by_channel"])
    assert any(row["channel"] == "INFERENCE" and row["stage"] == "native" and "ended_seconds_ago" not in row
               for row in context["open_in_observed_trace"])


def test_scope_compresses_old_time_and_retires_recent_callouts():
    from sophon_harness.runtime_observatory import annotation_life, time_position

    assert time_position(0, 300) == 1
    assert time_position(300, 300) == 0
    assert time_position(0, 300) - time_position(10, 300) > time_position(120, 300) - time_position(130, 300)
    assert annotation_life(1) == (1, 1)
    assert annotation_life(6)[0] == 0
    assert annotation_life(13) == (0, 0)


def test_scope_keeps_stream_open_until_its_actual_return():
    from sophon_harness.runtime_observatory import event_intervals

    started = event_packet({"event": "voice_model_started", "stage": "native", "request_id": "one", "generation": 2}, 100)
    returned = event_packet({"event": "voice_model_timing", "stage": "native", "request_id": "one", "generation": 2,
                             "elapsed_s": 3.5}, 103.5)
    assert event_intervals([started])[0]["end"] is None
    assert event_intervals([started, returned])[0]["start"] == 100
    assert event_intervals([started, returned])[0]["end"] == 103.5


def test_managed_prism_observatory_reads_actual_backend_clock_intervals(tmp_path):
    import json
    import time
    from sophon_harness.runtime_observatory import prism_backend_events, event_intervals

    directory = tmp_path / "prism-managed-backend"
    directory.mkdir()
    now = time.monotonic_ns()
    rows = [
        {"type": "trace.turn.timing", "session": "test-session", "generation": 3,
         "phase": "encode_start", "monotonic_ns": now - 4_000_000_000},
        {"type": "trace.turn.timing", "session": "test-session", "generation": 3,
         "phase": "encode_end", "monotonic_ns": now - 3_900_000_000},
        {"type": "trace.turn.decode", "session": "test-session", "generation": 3, "round": 0,
         "prefill_started_ns": now - 3_000_000_000, "first_token_ns": now - 2_000_000_000,
         "decode_finished_ns": now - 1_000_000_000, "prompt_tokens": 123, "generated_tokens": 10,
         "content": "private speech"},
    ]
    (directory / "model.log").write_text("\n".join(json.dumps(row) for row in rows))
    events = prism_backend_events(tmp_path)
    assert len(events) == 6
    assert all(event["origin"] == "prism_backend" and "content" not in event for event in events)
    assert [event["elapsed_s"] for event in events if event.get("phase") == "end"] == [.1, 1., 1.]
    assert len(event_intervals(events)) == 3


def test_speech_failure_packet_exposes_measured_pcm_and_error_category():
    packet = event_packet({"event": "voice_speech_failed", "generation": 2,
                           "error_type": "SophonSpeechError", "received_pcm_bytes": 2880000,
                           "submitted_pcm_bytes": 2880000}, 100)
    assert packet["channel"] == "SAID"
    assert packet["error_type"] == "SophonSpeechError"
    assert packet["received_pcm_bytes"] == packet["submitted_pcm_bytes"] == 2880000


def test_memory_scope_records_real_consolidation_start_and_completion(tmp_path):
    from sophon_harness.runtime_observatory import event_intervals

    publish_runtime_event(tmp_path, {"event": "memory_consolidation_started", "activity_id": "encode-one", "phase": "start"})
    events = read_events(tmp_path)
    assert events[0]["channel"] == "MEMORY"
    assert event_intervals(events)[0]["end"] is None
    publish_runtime_event(tmp_path, {"event": "memory_consolidation_finished", "activity_id": "encode-one",
                                    "phase": "end", "status": "ok", "facts": 4})
    interval, = event_intervals(read_events(tmp_path))
    assert interval["end"] >= interval["start"]
    assert interval["packet"]["facts"] == 4


def test_observatory_hue_keeps_default_and_rotates_all_colored_surfaces():
    import colorsys
    import pytest
    from sophon_harness.runtime_observatory import scope_color, DEFAULT_HUE

    base = (1, .74, .24)
    assert scope_color(base, DEFAULT_HUE) == pytest.approx(base)
    rotated = scope_color(base, (DEFAULT_HUE + 120) % 360)
    orig_h, orig_l, orig_s = colorsys.rgb_to_hls(*base)
    hue, lightness, saturation = colorsys.rgb_to_hls(*rotated)
    assert hue == pytest.approx((orig_h + 1/3) % 1)
    assert (lightness, saturation) == pytest.approx((orig_l, orig_s))


def test_prism_speech_worker_packets_use_observed_clocks_without_spoken_text(tmp_path):
    import time
    import json
    from sophon_harness.runtime_observatory import prism_speech_events, event_intervals
    folder = tmp_path / "prism-managed-backend"
    folder.mkdir()
    (folder / "speech-trace.jsonl").write_text(json.dumps({
        "t": time.time(), "rx": ["private words"], "cancelled": False,
        "stats": {"t0": time.monotonic() - 1, "sec": 4.3, "t_first_audio": .15, "nf_mel1": 8},
    }) + "\n")
    events = prism_speech_events(tmp_path)
    assert len(events) == 2
    assert all("rx" not in event and event["channel"] == "SAID" for event in events)
    interval, = event_intervals(events)
    assert interval["packet"]["audio_seconds"] == 4.3
    assert interval["end"] > interval["start"]


def test_interruption_capture_closes_hearing_during_an_existing_reply(tmp_path):
    from sophon_harness.runtime_observatory import event_intervals
    from sophon_harness.voice_activity import publish_activity
    from sophon_harness.control import read_json

    packets = [event_packet({"event": "turn_committed", "generation": 1}, 1),
               event_packet({"event": "speech_detected"}, 2),
               event_packet({"event": "interruption_captured", "generation": 1}, 3)]
    for packet in packets:
        publish_activity(tmp_path, packet["event"])
    intervals = event_intervals(packets)
    assert read_json(tmp_path / "state/voice-activity.json", {})["phase"] == "thinking"
    assert next(row for row in intervals if row["channel"] == "INPUT")["end"] == 3
    assert next(row for row in intervals if row["channel"] == "TASKS")["end"] is None
