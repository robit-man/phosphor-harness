from sophon_harness.runtime_observatory import event_packet, publish_runtime_event, read_events


def test_runtime_scope_records_measured_timing_without_private_content(tmp_path):
    publish_runtime_event(tmp_path, {"event": "voice_model_timing", "generation": 4, "stage": "native",
                                    "elapsed_s": 2.34, "prompt_tokens": 500, "completion_tokens": 24,
                                    "transcript": "private words", "authorization": "secret"})
    publish_runtime_event(tmp_path, {"event": "tool_result", "name": "web_search", "status": "ok",
                                    "data": {"private": "result"}})
    events = read_events(tmp_path)
    assert [event["channel"] for event in events] == ["INFERENCE", "TOOLS"]
    assert events[0]["elapsed_s"] == 2.34
    assert events[0]["completion_tokens"] == 24
    assert events[1]["name"] == "web_search"
    assert "transcript" not in events[0] and "authorization" not in events[0]
    assert "data" not in events[1]
    assert (tmp_path / "state/runtime-observatory.jsonl").stat().st_mode & 0o077 == 0


def test_unrecognized_event_type_is_not_a_fake_activity_packet():
    assert event_packet({"event": "untracked"}) is None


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
