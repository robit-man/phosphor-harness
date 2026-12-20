"""Opt-in native Prism server acceleration without changing the acoustic interface.

This wrapper must run in the existing native Prism environment and broker CUDA
scope. Its profile is independent of llama.cpp; it never changes model pins,
expert placement, voice, token file, tools, or allocator limits.
"""
import argparse
import copy
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

if __package__:
    from .performance_profile import PROFILES
else:
    from performance_profile import PROFILES


def candidate_profile(profile, performance):
    if performance not in PROFILES:
        raise ValueError("unknown performance profile")
    if not isinstance(profile, dict):
        raise ValueError("native Prism profile must be a JSON object")
    candidate = copy.deepcopy(profile)
    if performance == "balanced" or not isinstance(candidate.get("qwen4"), dict):
        return candidate
    qwen = candidate["qwen4"]
    # These options already exist in the pinned native Prism server. SDPA may
    # choose a different attention kernel; only live qualification can establish
    # parity. Never add host expert layers just to fit a different checkpoint.
    if qwen.get("attention", "eager") == "eager":
        qwen["attention"] = "sdpa"
    if performance == "accelerated" and type(qwen.get("host_expert_layers")) is int and qwen["host_expert_layers"] > 0:
        qwen["single_token_host_experts"] = True
    return candidate


def ready_message(line):
    try:
        event = json.loads(line)
    except ValueError:
        return False
    return isinstance(event, dict) and event.get("status") == "ready"


def launch(profile_path, native_args):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--_native",
               "--profile", str(profile_path), *native_args]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, bufsize=1)
    stopping = False

    def forward(signum, _frame):
        nonlocal stopping
        stopping = True
        if child.poll() is None:
            child.send_signal(signum)

    previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    ready = False
    try:
        with child.stdout:
            for line in child.stdout:
                ready |= ready_message(line)
                print(line, end="", flush=True)
        return child.wait(), ready, stopping
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if child.poll() is None:
            child.terminate()
            child.wait()


def run(profile_path, performance, native_args, runner=launch):
    profile_path = profile_path.resolve(strict=True)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    candidate = candidate_profile(profile, performance)
    if candidate == profile:
        print("Prism: using the original native profile (no optional changes).", file=sys.stderr, flush=True)
        return runner(profile_path, native_args)[0]

    # All original native relative paths remain relative to the original profile
    # directory. No persistent edits and no copied token contents.
    try:
        handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".prism-perf-",
                                             suffix=".json", dir=profile_path.parent, delete=False)
    except OSError as error:
        print(f"Prism: cannot stage an accelerated profile ({error}); using the unmodified profile.",
              file=sys.stderr, flush=True)
        return runner(profile_path, native_args)[0]
    with handle:
        alternate = Path(handle.name)
        try:
            json.dump(candidate, handle)
        except BaseException:
            alternate.unlink(missing_ok=True)
            raise
    try:
        print(f"Prism: testing native {performance} profile (SDPA and eligible host expert dispatch).",
              file=sys.stderr, flush=True)
        result, ready, stopping = runner(alternate, native_args)
    finally:
        alternate.unlink(missing_ok=True)
    if result != 0 and not ready and not stopping:
        print("Prism: accelerated native startup failed; retrying the unmodified profile.",
              file=sys.stderr, flush=True)
        result, _, _ = runner(profile_path, native_args)
    return result


def speech_language_profile(profile):
    """Keep generated speech aligned with the configured native Talker language."""
    candidate = copy.deepcopy(profile)
    language = {"en": "English", "zh": "Mandarin Chinese", "ja": "Japanese"}.get(candidate.get("language", "en"))
    prompt = candidate.get("system_prompt")
    if language is None or not isinstance(prompt, str):
        return candidate
    guidance = (f"This session's speech renderer uses {language}. Speak in {language} for ordinary conversation "
                f"and clarify unintelligible speech briefly in {language}. Preserve foreign words explicitly requested by the speaker.")
    if guidance not in prompt:
        candidate["system_prompt"] = f"{prompt.rstrip()}\n\n{guidance}"
    return candidate


def run_with_language_guidance(profile_path, performance, native_args, runner=launch):
    profile_path = profile_path.resolve(strict=True)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    candidate = speech_language_profile(profile)
    if candidate == profile:
        return run(profile_path, performance, native_args, runner)
    # Keep all relative checkpoint and token paths in the original directory.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".prism-language-",
                                     suffix=".json", dir=profile_path.parent, delete=False) as handle:
        alternate = Path(handle.name)
        try:
            json.dump(candidate, handle)
        except BaseException:
            alternate.unlink(missing_ok=True)
            raise
    try:
        return run(alternate, performance, native_args, runner)
    finally:
        alternate.unlink(missing_ok=True)


def main():
    if sys.argv[1:2] == ["--_native"]:
        from training_suite.sophon_native_server import add_arguments, run_cli
        parser = argparse.ArgumentParser(description="Pinned Prism acoustic server")
        add_arguments(parser)
        run_cli(parser.parse_args(sys.argv[2:]))
        return 0

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--speech-language-guidance", action="store_true")
    parser.add_argument("--performance-profile", choices=PROFILES, default="balanced")
    args, native_args = parser.parse_known_args()
    # Native CLI owns the remaining settings, including the required allocator
    # limit, broker CUDA UUID, speech worker and authenticated loopback endpoint.
    try:
        serve = run_with_language_guidance if args.speech_language_guidance else run
        return serve(args.profile, args.performance_profile, native_args)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Prism performance setup failed: {error}\n")


if __name__ == "__main__":
    status = main()
    raise SystemExit(128 - status if status < 0 else status)
