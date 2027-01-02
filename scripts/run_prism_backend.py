"""Opt-in native Prism server acceleration without changing the acoustic interface.

This wrapper must run in the existing native Prism environment and broker CUDA
scope. Its profile is independent of llama.cpp; it never changes model pins,
expert placement, voice, token file, tools, or allocator limits.
"""
import argparse
import copy
from functools import wraps
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

if not __package__:
    # Direct script invocation must resolve its installed harness package even
    # when the managed native runtime supplies a separate PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if __package__:
    from .performance_profile import PROFILES
else:
    from performance_profile import PROFILES


def apply_managed_graft(profile_path, profile, native_args):
    """Overlay only verified model components on the local service configuration."""
    root = profile_path.parent.parent
    if not (root / "state/managed-prism-backend.json").is_file():
        return
    if __package__:
        from .fetch_phosphor import PRISM_PREFIX, SPEECH_BASE_REPO, file_digest, managed_graft, managed_public_speech
    else:
        from fetch_phosphor import PRISM_PREFIX, SPEECH_BASE_REPO, file_digest, managed_graft, managed_public_speech

    weights = root / "weights"
    graft = managed_graft(weights, SPEECH_BASE_REPO)
    if not graft:
        return
    bundle = weights / PRISM_PREFIX
    portable = json.loads((bundle / "profile.json").read_text())
    target = profile["qwen4"]
    settings = portable["qwen4"]
    model = profile_path.parent / profile["model"]
    if (file_digest(model / "model.safetensors.index.json") != graft["trunk_sha256"]
            or any(target[name] != settings[name] for name in ("tokenizer_sha256", "encoder_sha256"))
            or portable["donor_safetensors"] != profile["donor_safetensors"]):
        raise ValueError("The managed Prism trunk or donor differs from the graft")
    adapter = "adapters/duplex-attention.safetensors"
    if settings["adapter"] != {"path": adapter, "sha256": graft["files"][adapter]}:
        raise ValueError("The Prism profile does not bind the verified adapter")
    profile["connector"] = str(bundle / "connector")
    target.update(adapter={"path": str(bundle / adapter), "sha256": graft["files"][adapter]},
                  native_direct_stream=True, incremental_speech=True, stable_native_prefix=True)
    # The workstation can elect the measured placement with its own broker budget.
    if os.environ.get("PHOSPHOR_PRISM_RESIDENT") == "1":
        limit = int(native_args[native_args.index("--cuda-memory-limit-mib") + 1])
        if limit < 66000:
            raise ValueError("The resident Prism profile requires 66000 MiB of decoder memory")
        target.update(host_expert_layers=0, host_expert_cache_mib=0, host_expert_cpu_threads=0,
                      host_expert_cpu_prefill=False, single_token_host_experts=False,
                      int8_expert_layers=list(range(29, 40)), fused_int8_decode=True, fused_int8_prefill=True,
                      fused_bf16_decode=True, fused_bf16_prefill=True, reference_recurrent_kernels=True)
    os.environ.update(PHOSPHOR_TEST_MODEL_FLOOR="prism", PHOSPHOR_NATIVE_DUPLEX_TIMING="1")
    speech_models = managed_public_speech(weights, SPEECH_BASE_REPO)
    if speech_models is not None:
        os.environ.update(PHOSPHOR_ADDRESSEE_MODEL_DIR=str(speech_models / "address"),
                          PHOSPHOR_ADDRESSEE_CHECK_DIR=str(speech_models / "check"),
                          PHOSPHOR_ADDRESSEE_DELIVERY_DIR=str(speech_models / "delivery"),
                          PHOSPHOR_QUOTATION_MODEL_DIR=str(speech_models / "quotation"))
    print("Prism native duplex graft", graft["files"][adapter], flush=True)
    return True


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


def canonicalize_delivery(text, *, allow_affect, styles, grades):
    """Translate leading affect metadata into the pinned speech protocol.

    Models can emit delivery directives using either the bracket control or a
    span wrapper, like other speech controls. Preserve every speakable part.
    Unknown or unsupported affect metadata yields neutral speech.
    """
    if not isinstance(text, str):
        return text
    remaining = text.lstrip()
    if not remaining.startswith(("[affect=", "<affect=")):
        return text
    selected = None
    wrapped = False
    while remaining.startswith(("[affect=", "<affect=")):
        xml = remaining[0] == "<"
        end = remaining.find(">" if xml else "]", len("<affect="), 80)
        if end < 0:
            break
        directive = remaining[len("<affect="):end]
        style, separator, grade = directive.partition(":")
        if selected is None and separator and style in styles and grade in grades:
            selected = (style, grade)
        wrapped |= xml
        remaining = remaining[end + 1:].lstrip()
    # A closing span is metadata only when an opening affect wrapper occurred.
    if wrapped and remaining.rstrip().endswith("</affect>"):
        remaining = remaining.rstrip()[:-len("</affect>")].rstrip()
    if not remaining.strip():
        return text
    if selected is not None and allow_affect:
        return f"[affect={selected[0]}:{selected[1]}] {remaining}"
    return remaining


def plain_spoken_formatting(text):
    """Preserve the words while removing display-only emphasis and list markup."""
    text = re.sub(r"</?(?:strong|em|b|i|u|mark)>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?m)^[ \t]*(?:[-*+] |#{1,6} )(?=\S)", "", text)
    text = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)
    return text


def install_delivery_normalizer():
    """Keep the pinned Talker's strict validator after protocol normalization."""
    try:
        from training_suite.sophon_affect import STYLES, GRADES
        from training_suite.sophon_speech import SophonSpeech
    except ImportError:
        # Pre-affect native servers have no equivalent delivery protocol.
        return
    prepare = SophonSpeech._prepare_text
    initialize = SophonSpeech.__init__

    @wraps(initialize)
    def initialize_live_stream(self, *args, **kwargs):
        # Speaker backpressure is time spent playing already produced PCM.
        # Refresh the synthesis idle deadline as new PCM arrives, preserving
        # frame validation and cancellation. Live utterances continue as long
        # as the renderer produces PCM.
        kwargs.setdefault("refresh_on_pcm", True)
        kwargs.setdefault("exclude_consumer_wait", True)
        kwargs.setdefault("max_audio_seconds", None)
        initialize(self, *args, **kwargs)

    SophonSpeech.__init__ = initialize_live_stream

    def prepare_delivery(self, text, language):
        normalized = canonicalize_delivery(text, allow_affect=self.allow_affect and language == "en",
                                           styles=STYLES, grades=GRADES)
        return prepare(self, plain_spoken_formatting(normalized), language)

    SophonSpeech._prepare_text = prepare_delivery


LEGACY_PRISM_DEFAULT = (
    'You are Phosphor Prism. The current user message contains the user’s spoken words as native '
    'audio. Use your tools to verify requested actions. Use tool_search for typed discovery of file, '
    'shell, terminal, memory, and other tools. Use actual receipts to correct retryable failures. Use '
    'get_current_time for the local date and time and get_user_location for the session location. A '
    'native tool call is the action. Keep internal reasoning and tool syntax out of spoken replies. '
    'Call only tools needed to satisfy the user’s actual request. When a workspace file is named, '
    'keep subsequent inspection inside the workspace. Clarify ambiguous names after inspecting the '
    "workspace. Avoid broad searches outside the requested scope. To operate this computer's screen, "
    'use computer: read each returned screenshot, act on what you see, and keep going turn after turn '
    'until the task is done. Use find_text to click visible text such as headings and links, grid to '
    'zoom into small targets, keys such as Page_Down, End and ctrl+f to move through long pages, and '
    'steps to chain actions in one call. For long tasks, keep a short progress note in a workspace '
    'file and continue from it.'
)


def compact_live_prompt(instructions):
    from sophon_harness.conversation_recovery import NATURAL_CONVERSATION_GUIDANCE
    # Migrate only the previously generated default, preserving custom instructions
    # and the separate voice-expression and language controls.
    if instructions.startswith(LEGACY_PRISM_DEFAULT):
        instructions = 'You are Phosphor Prism.' + instructions[len(LEGACY_PRISM_DEFAULT):]
    return (
        "Participate naturally in the live conversation. Focus on the latest caller audio and its recognition hypothesis; "
        "the hypothesis may be imperfect, so use the original audio to resolve uncertainty. Earlier turns are conversation "
        "history. Resume an earlier task only when the latest caller asks to continue it. Use current task receipts as evidence. "
        "Earlier assistant claims may be mistaken. Answer in one or two short sentences when sufficient. "
        "Answer ordinary factual questions, creative requests and conversational remarks directly when your knowledge is sufficient. "
        "Use exposed tools for requested actions, current or local information, or unknown facts that require evidence. "
        "When a deliverable needs external facts, discover public sources and use URLs from actual results. "
        "Verify the created output through an appropriate tool, including its contents and any requested availability. "
        "Use Bash directly for local work. "
        "Discover further interfaces only when necessary. Keep local inspections within the requested scope. Inspect real results and adapt the approach on failure. "
        "Once the requested outcome is known or verified, speak the result immediately. Extra checks must resolve "
        "a specific remaining requirement. Keep uncertainty explicit and avoid unrelated work. "
        "Keep private reasoning and tool protocol out of speech. " + NATURAL_CONVERSATION_GUIDANCE + "\n\n" + instructions
    )


def compact_round_prompt(messages, visible_tools, audio_index, *, personality_root=None, affect_available=False,
                         stable_native_prefix=False, managed_system_message=None, receipt_prompt_budget=12_000,
                         device_clock=None):
    """Let the native model choose when its actual receipts satisfy the request."""
    from sophon_harness.context_compaction import compact_receipt_bodies
    from sophon_harness.tools import current_turn
    from sophon_harness.tool_workflows import receipt_progress

    if managed_system_message is not None:
        from sophon_harness.preferences import read_preferences
        system, *history = messages
        default, language = managed_system_message
        base = compact_live_prompt(default)
        override = read_preferences(personality_root).get("prism_system_prompt")
        if isinstance(override, str) and override and system["content"].startswith(base):
            profile = {"system_prompt": override, "language": language}
            prompt = speech_language_profile(profile)["system_prompt"] if language else override
            messages = [{**system, "content": compact_live_prompt(prompt) + system["content"][len(base):]}, *history]

    if personality_root is not None:
        from sophon_harness.personality import prompt_suffix
        suffix = prompt_suffix(personality_root, affect_available=affect_available)
        if suffix:
            system, *history = messages
            messages = [{**system, "content": system["content"] + suffix}, *history]
    if device_clock is not None and audio_index is not None:
        entry = messages[audio_index]
        if entry["role"] == "user" and isinstance(entry["content"], str):
            note = f"<device_clock_observation>Local device clock: {device_clock()}</device_clock_observation>"
            messages = [*messages[:audio_index], {**entry, "content": f"{entry['content']}\n{note}".lstrip("\n")},
                        *messages[audio_index + 1:]]
    turn = current_turn(messages, audio_index)
    if receipt_prompt_budget is not None:
        messages = compact_receipt_bodies(messages, visible_tools, receipt_prompt_budget)
    if not any(message.get("role") == "tool" for message in turn):
        return messages
    system, *history = messages
    guidance = ("Review the actual current request and tool receipts. If they establish the requested result, "
                "answer now. Otherwise resolve only the specific missing information or effect. "
                "Interpret each observation within its reported scope. An empty scoped list does not establish absence outside that scope. "
                "Use the tool menu and the reported failure details as needed. Do not repeat a completed check "
                "or expand the scope without a reason from the request.")
    progress = receipt_progress(turn)
    if progress['successful'] or progress['errors']:
        guidance += (f" Actual executor receipts in this request: {progress['successful']} ok, "
                     f"{progress['errors']} error. Read the returned evidence to establish the requested outcome.")
    if progress['unchanged_repeats']:
        guidance += (f" In this request, {progress['unchanged_repeats']} repeated calls returned the same observation. "
                     "Assess whether those observations established anything new before choosing the next action.")
    if stable_native_prefix and messages[-1]["role"] == "tool":
        from training_suite.sophon_runtime import with_tool_round_context

        return with_tool_round_context(messages, guidance)
    return [{**system, "content": f"{system['content']}\n\n{guidance}"}, *history]


def advertised_prism_system_message(root, profile, port, token_file):
    from sophon_harness.control import read_json, write_file
    managed = read_json(root / "state/managed-prism-backend.json", {})
    if managed.get("runtime_managed") is not True or port is None or token_file is None:
        return None
    default = profile.get("system_prompt")
    if not isinstance(default, str):
        return None
    language = profile.get("language", "en")
    # An already staged speech-language suffix is a native delivery control.
    # Carry it forward when the operator edits the customizable instructions.
    uses_guidance = speech_language_profile({"system_prompt": "", "language": language})["system_prompt"].strip()
    editable = default.removesuffix("\n\n" + uses_guidance) if uses_guidance else default
    try:
        write_file(root / "state/prism-system-message.json", json.dumps({
            "port": port, "token_file": str(Path(token_file).resolve()), "default": editable,
        }) + "\n")
    except OSError:
        return None
    return default, language if editable != default else None


def install_compact_voice_context(profile=None, *, port=None, token_file=None):
    from functools import partial
    try:
        from sophon_harness import tools
        from sophon_harness.acoustic_history import with_acoustic_history
        from training_suite import sophon_harness_session, sophon_native_server
    except ImportError:
        return

    tools.active_tools = partial(tools.active_tools, initial_core=tools.PRISM_CORE_TOOLS)
    sophon_harness_session.phosphor_live_prompt = compact_live_prompt
    from training_suite.sophon_public_delivery import local_clock_observation
    configured_root = os.environ.get("PHOSPHOR_PERSONALITY_ROOT")
    package = Path(__file__).resolve().parent.parent
    root = (Path(configured_root) if configured_root else package.parent.parent
            if package.parent.name == "releases" else
            Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share"))) / "phosphor-harness")
    managed = advertised_prism_system_message(root, profile or {}, port, token_file)
    if managed is not None:
        from sophon_harness.episode_recording import managed_prism_tools
        from sophon_harness.prism_tasks import PrismTaskService

        tools.PortalTools = managed_prism_tools(tools.PortalTools, root)
        sophon_native_server.managed_task_service = partial(PrismTaskService, root)
    sophon_harness_session.phosphor_round_prompt = partial(compact_round_prompt, personality_root=root,
                                                           affect_available=bool((profile or {}).get("speech_affect")),
                                                           stable_native_prefix=bool((profile or {}).get("qwen4", {}).get("stable_native_prefix")),
                                                           managed_system_message=managed, device_clock=local_clock_observation)
    native_stream = bool((profile or {}).get("qwen4", {}).get("native_direct_stream"))
    sophon_harness_session.PhosphorConversation = with_acoustic_history(
        sophon_harness_session.PhosphorConversation, attach_current=not native_stream,
    )


def main():
    if sys.argv[1:2] == ["--_native"]:
        install_delivery_normalizer()
        try:
            from training_suite.models.qwen4_audio_backplane import Qwen4AudioBackplane
        except ImportError:
            pass  # Other native backplanes have their own completion protocol.
        else:
            from sophon_harness.native_recovery import install_native_recovery
            install_native_recovery(Qwen4AudioBackplane)
        from training_suite.sophon_native_server import add_arguments, run_cli
        parser = argparse.ArgumentParser(description="Pinned Prism acoustic server")
        add_arguments(parser)
        native = parser.parse_args(sys.argv[2:])
        profile = json.loads(Path(native.profile).read_text(encoding="utf-8"))
        grafted = apply_managed_graft(Path(native.profile).resolve(), profile, sys.argv[2:])
        if profile.get("phosphor_harness"):
            token_path = profile["phosphor_harness"].get("token_file")
            install_compact_voice_context(
                profile, port=native.port,
                token_file=Path(native.profile).parent / token_path if token_path else None,
            )
            if __package__:
                from .prism_acoustic_reference import install_acoustic_reference
            else:
                from prism_acoustic_reference import install_acoustic_reference
            install_acoustic_reference(profile)
        if grafted:
            with tempfile.NamedTemporaryFile(mode="w", dir=Path(native.profile).parent, suffix=".json") as handle:
                json.dump(profile, handle)
                handle.flush()
                native.profile = Path(handle.name)
                run_cli(native)
        else:
            run_cli(native)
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
