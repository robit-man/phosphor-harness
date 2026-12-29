"""Exercise the service's real startup and retry control flow with fake workers."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_service.sh"


class ServiceProfileTests(unittest.TestCase):
    def test_failed_speculative_launch_retries_original_args(self):
        self.check_service(False)

    def test_orin_speculation_retries_original_args(self):
        self.check_service(True)

    def test_jetson_hybrid_placement_keeps_the_projector_and_bounds_shutdown(self):
        self.check_service(True, hybrid=True)

    def test_manual_limits_survive_retry_on_both_placements(self):
        for unified in (False, True):
            with self.subTest(unified=unified):
                self.check_service(unified, manual=True)

    def test_post_load_vram_shortfall_enters_pressure_recovery(self):
        self.check_service(False, manual=True, shortfall=True)

    def check_service(self, unified, hybrid=False, manual=False, shortfall=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bindir = root / "bin"
            bindir.mkdir()
            state = root / "state"
            state.mkdir()

            def executable(name, source):
                path = bindir / name
                path.write_text(textwrap.dedent(source).lstrip())
                path.chmod(0o755)
                return path

            python = executable("fake-python", r"""
                #!/usr/bin/env python3
                import os
                import sys
                import time
                args = sys.argv[1:]
                if args[0] == "-":
                    sys.stdin.read()
                elif args[0] == "-c":
                    exec(args[1])
                elif args[:2] == ["-m", "sophon_harness.preferences"]:
                    print("-\n-\nGPU-test\nno")
                    print(os.environ["TEST_LIMITS"])
                elif args[:2] == ["-m", "sophon_harness.control"]:
                    print("phosphor")
                elif args[:2] == ["-m", "sophon_harness.cli"]:
                    time.sleep(0.1)
                elif args[0].endswith("context_size.py") and "--unified-flags" in args:
                    os.execv(sys.executable, [sys.executable, *args])
                elif args[0].endswith("context_size.py") and "--measure" in args:
                    print(16000000000, 1000000000)
                elif args[0].endswith("context_size.py") and "--loaded" in args:
                    pass
                elif args[0].endswith("context_size.py") and "--describe-model" in args:
                    print("7268736000 1640239200 17408 262144 52690944")
                elif args[0].endswith("context_size.py") and ("--model" in args or "--dimensions" in args):
                    if os.environ.get("TEST_HYBRID"):
                        print("32768 hybrid-14 10000000000")
                    else:
                        print("32768 gpu 12000000000" if "--plan-costs" in args else "32768 gpu")
                elif args[0].endswith("context_size.py") and "--talker-preflight" in args:
                    pass
                elif args[0].endswith("performance_profile.py"):
                    os.execv(sys.executable, [sys.executable, *args])
                else:
                    time.sleep(60)
            """)
            executable("nvidia-smi", '#!/bin/sh\necho "${TEST_VRAM:-8192}"\n')
            llama = executable("fake-llama", r"""
                #!/usr/bin/env python3
                import json
                import os
                from pathlib import Path
                import sys
                import time
                args = sys.argv[1:]
                if args == ["--help"]:
                    print("--lazy-mode MODE\n--batch-size N\n--ubatch-size N\n--metrics\n"
                          "--spec-type [none|ngram-mod]\n--spec-ngram-mod-n-match N\n"
                          "--spec-ngram-mod-n-min N\n--spec-ngram-mod-n-max N")
                    sys.exit(0)
                root = Path(os.environ["TEST_ROOT"])
                with (root / "launches.jsonl").open("a") as f:
                    f.write(json.dumps(args) + "\n")
                if "--spec-type" in args:
                    sys.exit(1)
                if os.environ.get("TEST_HYBRID"):
                    import signal
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                (root / "backplane.ready").touch()
                time.sleep(60)
            """)
            executable("curl", r"""
                #!/usr/bin/env python3
                import json
                import os
                from pathlib import Path
                import sys
                args = sys.argv[1:]
                url = args[-1]
                if url.endswith("/props"):
                    print(json.dumps({"default_generation_settings": {"n_ctx": 32768}}))
                elif ":18215/" in url:
                    print("200" if (Path(os.environ["TEST_ROOT"]) / "backplane.ready").exists() else "503", end="")
                elif ":18214/" in url:
                    print("401", end="")
                else:
                    print("200", end="")
            """)
            config = root / "service.env"
            import shlex
            values = {
                "code": str(root), "state": str(state), "profile": "unused",
                "microphone": "", "speaker": "", "channels": "1", "channel": "0",
                "context": "auto", "gpu": "GPU-test", "use_broker": "no",
                "llama": str(llama), "tools_python": str(python),
                "talker_python": str(python), "voice_python": str(python),
                "weights": str(root / "weights"), "sources": str(root / "sources"),
                "performance_profile": "accelerated",
            }
            config.write_text("\n".join(f"{key}={shlex.quote(value)}" for key, value in values.items())
                              + ("\njetson_args=(--unified-memory)\n" if unified else "\njetson_args=()\n")
                              + "camera=()\n")
            env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"], TEST_ROOT=str(root))
            env["TEST_LIMITS"] = ("manual 4096 3 0 64" if unified else "manual 2048 3 512 64") if manual else (
                "auto 3584 6 0 128" if unified else "auto 1024 8 1024 256")
            if hybrid:
                env["TEST_HYBRID"] = "1"
            if shortfall:
                env["TEST_VRAM"] = "1500"
            # Workers and HTTP calls are mocked, including port preflight. No
            # real GPU, audio device, tools, or localhost service is touched.
            result = subprocess.run(["bash", str(SCRIPT), str(config)], env=env,
                                    capture_output=True, text=True, timeout=20)
            launches = [json.loads(line) for line in (root / "launches.jsonl").read_text().splitlines()]
            if shortfall:
                self.assertEqual(result.returncode, 75, result.stdout + result.stderr)
                self.assertIn("need 2048 MiB", result.stderr)
                return
            if hybrid:
                self.assertEqual(len(launches), 1, result.stdout + result.stderr)
                args = launches[0]
                self.assertEqual(args[args.index("--gpu-layers") + 1], "14")
                self.assertIn("--mmproj", args)
                self.assertIn("--no-mmproj-offload", args)
                self.assertIn("forcing shutdown", result.stderr)
                self.assertIn("placement hybrid-14", result.stdout)
                self.assertEqual(result.returncode, 1)
                return
            self.assertEqual(len(launches), 2, result.stdout + result.stderr)
            self.assertIn("--spec-type", launches[0])
            if unified:
                self.assertNotIn("--lazy-mode", launches[0])
            self.assertNotIn("--spec-type", launches[1])
            self.assertNotIn("--lazy-mode", launches[1])
            for invocation in launches:
                expected = {"--threads": "3" if manual else "6" if unified else "8",
                            "--threads-batch": "3" if manual else "6" if unified else "8",
                            "--cache-ram": "0" if unified else "512" if manual else "1024",
                            "--ubatch-size": "64" if manual else "128" if unified else "256"}
                for flag, value in expected.items():
                    self.assertEqual(invocation.count(flag), 1)
                    self.assertEqual(invocation[invocation.index(flag) + 1], value)
                if unified:
                    for flag, value in (("--ctx-checkpoints", "4"), ("--batch-size", "512")):
                        self.assertEqual(invocation.count(flag), 1)
                        self.assertEqual(invocation[invocation.index(flag) + 1], value)
                self.assertIn("--mmproj", invocation)
                self.assertIn("--jinja", invocation)
                self.assertEqual(invocation[invocation.index("--ctx-size") + 1], "32768")
            self.assertIn("retrying without them", result.stderr)
            self.assertIn("performance profile balanced", result.stdout)
            self.assertEqual(result.returncode, 1)  # fake voice worker finishes instead of staying resident


if __name__ == "__main__":
    unittest.main()
