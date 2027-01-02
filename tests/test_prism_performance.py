import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
import tempfile
import unittest

from scripts.run_prism_backend import candidate_profile, ready_message, run


class PrismPerformanceTests(unittest.TestCase):
    def setUp(self):
        self.profile = {"schema": "robit.sophon-native-server.v1",
                        "model": "../checkpoints/qwen", "connector": "./connector",
                        "donor_config": "./donor", "speech_worker_url": "http://127.0.0.1:18213",
                        "qwen4": {"attention": "eager", "host_expert_layers": 12,
                                  "tokenizer_sha256": "a"*64, "encoder_sha256": "b"*64,
                                  "adapter": {"path": "adapter.safetensors", "sha256": "c"*64}},
                        "phosphor_harness": {"token_file": "portal.token"}}

    def test_only_native_performance_fields_change(self):
        changed = candidate_profile(self.profile, "accelerated")
        self.assertEqual(changed["qwen4"]["attention"], "sdpa")
        self.assertTrue(changed["qwen4"]["single_token_host_experts"])
        changed["qwen4"].pop("single_token_host_experts")
        changed["qwen4"]["attention"] = "eager"
        self.assertEqual(changed, self.profile)
        self.assertNotIn("single_token_host_experts", self.profile["qwen4"])

    def test_auto_and_balanced_and_zero_host_layers(self):
        self.assertEqual(candidate_profile(self.profile, "balanced"), self.profile)
        self.assertNotIn("single_token_host_experts", candidate_profile(self.profile, "auto")["qwen4"])
        self.profile["qwen4"]["host_expert_layers"] = 0
        self.assertNotIn("single_token_host_experts", candidate_profile(self.profile, "accelerated")["qwen4"])
        self.assertEqual(candidate_profile({"model": "other"}, "accelerated"), {"model": "other"})

    def test_startup_retry_preserves_original_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prism.json"
            path.write_text(json.dumps(self.profile))
            flags = ["--cuda-memory-limit-mib", "12000", "--port", "8765"]
            calls = []
            def runner(candidate, args):
                self.assertEqual(candidate.parent, path.parent)
                self.assertEqual(args, flags)
                calls.append(candidate)
                if candidate != path:
                    self.assertEqual(candidate.stat().st_mode & 0o777, 0o600)
                    self.assertEqual(json.loads(candidate.read_text())["model"], "../checkpoints/qwen")
                    return 1, False, False
                return 0, True, False
            self.assertEqual(run(path, "accelerated", flags, runner), 0)
            self.assertEqual(len(calls), 2)
            self.assertFalse(calls[0].exists())
            self.assertEqual(json.loads(path.read_text()), self.profile)

    def test_never_restarts_after_readiness_or_user_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prism.json"
            path.write_text(json.dumps(self.profile))
            for outcome in ((1, True, False), (-15, False, True)):
                calls = []
                def runner(candidate, args):
                    calls.append(candidate)
                    return outcome
                self.assertEqual(run(path, "accelerated", [], runner), outcome[0])
                self.assertEqual(len(calls), 1)
                self.assertFalse(calls[0].exists())

    def test_real_wrapper_child_retries_pinned_native_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "training_suite"
            native.mkdir()
            (native / "__init__.py").touch()
            # A fake native backend follows the actual add_arguments/run_cli
            # contract; no actual weights, CUDA device, speech or tools.
            (native / "sophon_native_server.py").write_text(textwrap.dedent("""
                import json
                def load_acoustic_stack(*args, **kwargs):
                    raise AssertionError("The startup retry fixture does not load weights")
                def add_arguments(parser):
                    parser.add_argument("--profile", required=True)
                    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
                    parser.add_argument("--port", type=int, required=True)
                def run_cli(args):
                    with open(args.profile) as source:
                        profile = json.load(source)
                    assert args.cuda_memory_limit_mib == 12000 and args.port == 8765
                    assert profile["model"] == "../checkpoints/qwen"
                    if profile["qwen4"]["attention"] == "sdpa":
                        raise SystemExit(1)
                    print(json.dumps({"status": "ready", "attention": "eager"}), flush=True)
            """))
            path = root / "prism.json"
            path.write_text(json.dumps(self.profile))
            wrapper = Path(__file__).resolve().parents[1] / "scripts" / "run_prism_backend.py"
            result = subprocess.run([sys.executable, str(wrapper), "--profile", str(path),
                                     "--performance-profile", "accelerated", "--cuda-memory-limit-mib",
                                     "12000", "--port", "8765"], capture_output=True, text=True,
                                    env=dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), str(wrapper.parents[1])))),
                                    timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("retrying the unmodified profile", result.stderr)
            self.assertTrue(any(ready_message(line) for line in result.stdout.splitlines()))
            self.assertEqual(list(root.glob(".prism-perf-*")), [])
            self.assertEqual(json.loads(path.read_text()), self.profile)

    def test_ready_message_is_structured(self):
        self.assertTrue(ready_message('{"status": "ready"}'))
        self.assertFalse(ready_message("not ready"))
        self.assertFalse(ready_message('{"status": "loading"}'))


if __name__ == "__main__":
    unittest.main()


def test_configured_speech_language_guidance_does_not_change_profile_or_other_fields(tmp_path):
    from scripts.run_prism_backend import run_with_language_guidance, speech_language_profile

    profile = {"system_prompt": "Talk to the operator.", "language": "ja", "model": "../native"}
    changed = speech_language_profile(profile)
    assert "renderer uses Japanese" in changed["system_prompt"]
    assert "foreign words explicitly requested" in changed["system_prompt"]
    assert speech_language_profile(changed) == changed
    assert profile["system_prompt"] == "Talk to the operator."
    assert speech_language_profile({"system_prompt": "Talk."})["system_prompt"].endswith(
        "Preserve foreign words explicitly requested by the speaker.")
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    calls = []

    def runner(candidate, args):
        calls.append(candidate)
        assert candidate.parent == path.parent and args == ["--port", "19695"]
        assert json.loads(candidate.read_text()) == changed
        return 0, True, False

    assert run_with_language_guidance(path, "balanced", ["--port", "19695"], runner) == 0
    assert not calls[0].exists()
    assert json.loads(path.read_text()) == profile


def test_delivery_protocol_uses_one_valid_affect_and_preserves_spoken_words():
    from scripts.run_prism_backend import canonicalize_delivery

    def normalize(text, enabled=True):
        return canonicalize_delivery(text, allow_affect=enabled,
                                     styles={"joy", "fear", "sadness"}, grades={"light", "strong"})

    words = "The rain has stopped. <strong>Open the window.</strong>"
    assert normalize(f"<affect=joy:light>{words}</affect>") == f"[affect=joy:light] {words}"
    assert normalize(f"[affect=fear:strong] {words}") == f"[affect=fear:strong] {words}"
    assert normalize(f"[affect=fear:strong] {words}", enabled=False) == words
    assert normalize(f"<affect=unknown:strong>{words}</affect>") == words
    assert normalize(f"[affect=joy:extreme] {words}") == words
    assert normalize(f"[affect=joy:light] [affect=sadness:light] {words}") == f"[affect=joy:light] {words}"
    assert normalize(words) == words
    assert normalize("Read [affect=joy:light] from the instructions.") == "Read [affect=joy:light] from the instructions."


def test_spoken_formatting_preserves_words_and_native_affect_control():
    from scripts.run_prism_backend import plain_spoken_formatting

    text = '[affect=joy:light] A **warm** welcome.\n- <strong>One</strong> good thing.\n- Two good things.'
    assert plain_spoken_formatting(text) == '[affect=joy:light] A warm welcome.\nOne good thing.\nTwo good things.'


def test_known_static_default_migrates_to_live_capabilities():
    from scripts.run_prism_backend import LEGACY_PRISM_DEFAULT, compact_live_prompt

    result = compact_live_prompt(LEGACY_PRISM_DEFAULT + '\n\nKeep my delivery controls.')
    assert 'To operate this computer' not in result
    assert 'Keep my delivery controls.' in result
    assert 'You are Phosphor Prism.' in result
    assert compact_live_prompt('My own operator instructions.').endswith('My own operator instructions.')


def test_live_speech_progress_uses_existing_synthesis_deadline_controls(monkeypatch):
    from training_suite.sophon_speech import SophonSpeech
    from scripts.run_prism_backend import install_delivery_normalizer
    from sophon_harness.voice import ManagedSpeech

    monkeypatch.setattr(SophonSpeech, "__init__", SophonSpeech.__init__)
    monkeypatch.setattr(SophonSpeech, "_prepare_text", SophonSpeech._prepare_text)
    install_delivery_normalizer()
    worker = SophonSpeech("ws://127.0.0.1:18213/tts")
    assert worker.refresh_on_pcm and worker.exclude_consumer_wait
    assert worker.max_audio_bytes is None
    managed = ManagedSpeech("ws://127.0.0.1:18213/tts", None, Path("/tmp"))
    assert managed.refresh_on_pcm and managed.exclude_consumer_wait
    assert managed.max_audio_bytes == worker.max_audio_bytes
    explicit = SophonSpeech("ws://127.0.0.1:18213/tts", refresh_on_pcm=False)
    assert not explicit.refresh_on_pcm and explicit.exclude_consumer_wait


def test_managed_voice_forwards_incremental_words_on_the_selected_voice(tmp_path, monkeypatch):
    from concurrent.futures import Future
    from queue import SimpleQueue
    from threading import Event

    from training_suite.sophon_speech import SophonSpeech
    from sophon_harness.voice import ManagedSpeech

    updates = SimpleQueue()
    updates.put("The leaves change color")
    final = Future()
    final.set_result("The leaves change color in autumn.")
    captured = []

    def stream(worker, text, language, cancelled, *, final_text=None, updates=None):
        captured.append((worker.voice, text, language, final_text, updates))
        yield b"\x01\x00"

    monkeypatch.setattr(SophonSpeech, "_stream_frames", stream)
    managed = ManagedSpeech("ws://127.0.0.1:18213/tts", None, tmp_path)
    monkeypatch.setattr(managed.sources, "selected", lambda: "omni-male")
    assert list(managed.continuing_frames("The leaves", final, "en", cancelled=Event(), updates=updates)) == [b"\x01\x00"]
    assert captured == [("omni-male", "The leaves", "en", final, updates)]


def test_stable_native_prefix_keeps_progress_in_the_current_tool_message():
    from scripts.run_prism_backend import compact_round_prompt
    from training_suite.sophon_runtime import with_tool_round_context

    messages = [
        {"role": "system", "content": "Speak naturally."},
        {"role": "user", "content": ""},
        {"role": "tool", "name": "inspect", "tool_call_id": "one",
         "content": json.dumps({"status": "ok", "data": {"value": 123}})},
    ]
    prompt = compact_round_prompt(messages, [], 1, stable_native_prefix=True)
    prompt = with_tool_round_context(prompt, "One receipt.")
    assert prompt[:-1] == messages[:-1]
    assert prompt[-1]["tool_call_id"] == "one"
    payload = json.loads(prompt[-1]["content"])
    assert payload["data"] == {"value": 123}
    assert "Review the actual current request" in payload["runtime_guidance"]
    assert payload["runtime_guidance"].endswith("One receipt.")
    assert "runtime_guidance" not in messages[-1]["content"]


def test_prism_listener_reconnects_after_an_orderly_backend_close(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace

    from sophon_harness import prism

    ready = tmp_path / "voice.ready"
    args = SimpleNamespace(root=tmp_path, ready=ready, source=None, sink=None)
    routes, starts, waits = [], [], []

    async def route_session(_args, _config, _token, _prefs, route):
        assert not ready.exists()
        routes.append(route)
        if len(routes) == 2:
            raise asyncio.CancelledError
        ready.touch()

    async def sleep(seconds):
        assert not ready.exists()
        waits.append(seconds)

    monkeypatch.setattr(prism, "read_preferences", lambda _: {})
    monkeypatch.setattr(prism, "select_devices", lambda *_args, **_kwargs: ("mic", "speaker"))
    monkeypatch.setattr(prism, "prefer_high_fidelity_output", lambda *devices: devices)
    monkeypatch.setattr(prism, "listen_route", route_session)
    monkeypatch.setattr(prism, "manage_prism_backend", lambda *args: starts.append(args))
    monkeypatch.setattr(prism, "log_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(prism.asyncio, "sleep", sleep)

    asyncio.run(prism.listen(args, {}, "fixture-token"))

    assert routes == [("mic", "speaker"), ("mic", "speaker")]
    assert starts == [(tmp_path, "start")]
    assert waits == [3]
    assert not ready.exists()


def test_device_clock_is_observed_in_the_current_acoustic_prompt():
    from scripts.run_prism_backend import compact_round_prompt

    history = [{"role": "system", "content": "Speak naturally."},
               {"role": "user", "content": "An earlier request."},
               {"role": "assistant", "content": "An earlier reply."},
               {"role": "user", "content": "Current recognition."}]
    observation = "Friday, 2027-01-01 20:00:00 PST (-0800)"
    prompt = compact_round_prompt(history, [], 3, stable_native_prefix=True, device_clock=lambda: observation)
    assert prompt[:3] == history[:3]
    assert prompt[3]["content"] == (
        f"Current recognition.\n<device_clock_observation>Local device clock: {observation}</device_clock_observation>"
    )
    assert history[3]["content"] == "Current recognition."


def test_prism_bounds_receipt_bodies_without_moving_the_active_audio(monkeypatch, tmp_path):
    from scripts.run_prism_backend import compact_round_prompt

    monkeypatch.setenv("PHOSPHOR_TOOL_OUTPUT_DIR", str(tmp_path))
    request = {"role": "user", "content": "Inspect the earlier and current reports."}
    large = {"role": "tool", "name": "read", "tool_call_id": "old", "content": json.dumps({
        "status": "ok", "data": {"content": "Observed detail. " * 500},
    })}
    latest = {"role": "tool", "name": "read", "tool_call_id": "current", "content": json.dumps({
        "status": "ok", "data": {"content": "Current result"},
    })}
    def call(identifier):
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": identifier, "type": "function", "function": {"name": "read", "arguments": {"id": identifier}}},
        ]}

    messages = [{"role": "system", "content": "Speak naturally."}, request,
                call("old"), large, call("current"), latest]
    prompt = compact_round_prompt(messages, [], 1, stable_native_prefix=True, receipt_prompt_budget=1_600)
    assert prompt[1:3] == messages[1:3]
    assert prompt[3]["tool_call_id"] == large["tool_call_id"]
    preview = json.loads(prompt[3]["content"])
    assert preview["status"] == "ok"
    assert json.loads(Path(preview["data"]["full_receipt"]).read_text()) == [large]
    assert json.loads(prompt[5]["content"])["data"] == {"content": "Current result"}
    assert "full_receipt" not in large["content"]
    compact_round_prompt(messages, [], 1, stable_native_prefix=True, receipt_prompt_budget=1_600)
    assert len(list(tmp_path.glob("context-receipt-*.json"))) == 1


def test_managed_prism_reloads_personality_on_each_native_round(tmp_path):
    from sophon_harness.personality import save_personality
    from scripts.run_prism_backend import compact_round_prompt

    base = [{"role": "system", "content": "Base voice instructions."}, {"role": "user", "content": ""}]
    assert compact_round_prompt(base, [], 1, personality_root=tmp_path, affect_available=True) == base
    save_personality(tmp_path, False, {}, -100)
    first = compact_round_prompt(base, [], 1, personality_root=tmp_path, affect_available=True)
    assert "Evil" in first[0]["content"] and "anger" in first[0]["content"]
    assert first[0]["content"].startswith(base[0]["content"])
    save_personality(tmp_path, False, {}, 100, mood=100)
    second = compact_round_prompt(base, [], 1, personality_root=tmp_path, affect_available=True)
    assert all(label in second[0]["content"] for label in ("Loving", "Horny", "sultry"))
    assert base[0]["content"] == "Base voice instructions."
    assert first[1:] == second[1:] == base[1:]
