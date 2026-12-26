import io
import json
import unittest

from scripts.benchmark_backplane import parse_stream, sample
from scripts.context_size import MIB, ModelMemory, desktop_plans
from scripts.performance_profile import launch_args


HELP = """
-lzm, --lazy-mode MODE
-b, --batch-size N
-ub, --ubatch-size N
--metrics
--spec-type [none|ngram-mod]
--spec-ngram-mod-n-match N
--spec-ngram-mod-n-min N
--spec-ngram-mod-n-max N
"""


class ProfileTests(unittest.TestCase):
    def test_balanced_and_cpu_paths_are_unchanged(self):
        self.assertEqual(launch_args("balanced", "gpu", HELP), [])
        for placement in ("host-kv", "fit", "cpu-mmap"):
            self.assertEqual(launch_args("accelerated", placement, HELP), [])
        self.assertEqual(launch_args("balanced", "gpu", HELP, unified_memory=True), [])
        self.assertEqual(launch_args("accelerated", "cpu-mmap", HELP, unified_memory=True), [])

    def test_auto_uses_residency_batch_without_unqualified_speculation(self):
        args = launch_args("auto", "gpu", HELP)
        self.assertIn("--lazy-mode", args)
        self.assertIn("--batch-size", args)
        self.assertNotIn("--spec-type", args)

    def test_accelerated_dense_model_draft_is_short_and_verified(self):
        args = launch_args("accelerated", "gpu", HELP)
        opts = {}
        for flag in ("--spec-type", "--spec-ngram-mod-n-match",
                     "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max"):
            opts[flag] = args[args.index(flag) + 1]
        self.assertEqual(opts["--spec-type"], "ngram-mod")
        self.assertEqual(opts["--spec-ngram-mod-n-match"], "24")
        self.assertLessEqual(int(opts["--spec-ngram-mod-n-min"]), int(opts["--spec-ngram-mod-n-max"]))
        for flag in ("--spec-synth-len", "--spec-synth-rates", "--spec-draft-model"):
            self.assertNotIn(flag, args)

    def test_hardware_profiles_bound_batch_and_draft(self):
        for memory, unified, batch, ubatch, n_min, n_max in (
            (15982, False, 1024, 256, 8, 24),
            (81920, False, 2048, 512, 8, 24),
            (0, True, 512, 128, 4, 12),
        ):
            with self.subTest(memory=memory, unified=unified):
                args = launch_args("accelerated", "gpu", HELP, unified_memory=unified, gpu_memory_mib=memory)
                if unified:
                    self.assertNotIn("--batch-size", args)
                else:
                    self.assertEqual(args[args.index("--batch-size") + 1], str(batch))
                    self.assertEqual(args[args.index("--ubatch-size") + 1], str(ubatch))
                for flag, value in (("--spec-ngram-mod-n-min", n_min), ("--spec-ngram-mod-n-max", n_max)):
                    self.assertEqual(args[args.index(flag)+1], str(value))
                self.assertEqual("--lazy-mode" in args, not unified)
        self.assertNotIn("--spec-type", launch_args("auto", "gpu", HELP, unified_memory=True))

    def test_missing_flags_or_type_are_not_passed(self):
        self.assertEqual(launch_args("accelerated", "gpu", ""), [])
        for text in (HELP.replace("--spec-ngram-mod-n-max N", ""),
                     HELP.replace("[none|ngram-mod]", "[none|draft-mtp]")):
            self.assertNotIn("--spec-type", launch_args("accelerated", "gpu", text))
        self.assertNotIn("--batch-size", launch_args("accelerated", "gpu", HELP.replace("--ubatch-size N", "")))
        self.assertNotIn("--lazy-mode", launch_args("accelerated", "fit-kv", HELP))

    def test_gpu_first_prioritizes_resident_context(self):
        model = ModelMemory(6900 * MIB, 1600 * MIB, 69632, 262144)
        baseline = desktop_plans(13400 * MIB, 8400 * MIB, model)
        candidate = desktop_plans(13400 * MIB, 8400 * MIB, model, prefer_gpu=True)
        self.assertEqual(baseline[0], (65536, "host-kv"))
        self.assertEqual(candidate[0][1], "gpu")
        self.assertIn((65536, "host-kv"), candidate)
        self.assertIn((65536, "fit-kv"), candidate)
        self.assertTrue(all(t <= model.training_context for t, _ in candidate))

    def test_explicit_context_and_low_memory_preserved(self):
        model = ModelMemory(6900 * MIB, 1600 * MIB, 69632, 262144)
        self.assertTrue(all(t == 8192 for t, _ in desktop_plans(13400 * MIB, 8400 * MIB, model, 8192, prefer_gpu=True)))
        self.assertEqual(desktop_plans(1000 * MIB, 2000 * MIB, model, prefer_gpu=True), [])


class TimingTests(unittest.TestCase):
    @staticmethod
    def events():
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "a"}}]},
            {"choices": [{"delta": {"content": "b"}, "finish_reason": "stop"}],
             "timings": {"predicted_per_second": 81.5, "prompt_per_second": 432.1}},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 2}},
        ]
        return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events) + b"data: [DONE]\n"

    def test_stream_does_not_count_role_chunks_as_tokens(self):
        clock = iter((1.0, 2.0)).__next__
        first, last, timings, usage, finish = parse_stream(io.BytesIO(self.events()), clock)
        self.assertEqual((first, last, finish), (1.0, 2.0, "stop"))
        self.assertEqual(timings["predicted_per_second"], 81.5)
        self.assertEqual(usage["completion_tokens"], 2)

    def test_explicit_server_error(self):
        with self.assertRaisesRegex(RuntimeError, "broken"):
            parse_stream([b'data: {"error":{"message":"broken"}}'])

    def test_sample_reports_actual_backend_metrics(self):
        class Opener:
            def open(self, request, timeout):
                body = json.loads(request.data)
                assert body["cache_prompt"] is False
                assert body["stream"] is True
                assert "tools" not in body
                return io.BytesIO(TimingTests.events())
        result = sample(Opener(), 160, clock=iter((0.0, 1.0, 2.0, 3.0)).__next__)
        self.assertEqual(result["first_output_delta_ms"], 1000)
        self.assertEqual(result["backend_decode_tps"], 81.5)
        self.assertEqual(result["completion_tokens"], 2)
        self.assertEqual(result["finish_reason"], "stop")

    def test_no_backend_timing_remains_unknown(self):
        class Opener:
            def open(self, request, timeout):
                return io.BytesIO(b'data: {"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}\n')
        result = sample(Opener(), 160, clock=iter((0.0, 1.0, 2.0)).__next__)
        self.assertIsNone(result["backend_decode_tps"])
        self.assertIsNone(result["completion_tokens"])


if __name__ == "__main__":
    unittest.main()
