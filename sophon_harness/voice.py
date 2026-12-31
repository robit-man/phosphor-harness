"""Feed microphone turns into a structured backplane and the original Talker."""

from __future__ import annotations

from collections import deque
from copy import copy
import sys
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Event
import time

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf
import torch
from jsonschema import ValidationError
from training_suite.models.backplane import NativeAudioBackplane
from training_suite.models.native_turn import NativeAssistantTurn, decode_native_turn
from training_suite.sophon_native_server import load_acoustic_stack, read_profile
import training_suite.sophon_native_server as native_server
from training_suite.sophon_runtime import NativeSpeechFailure, NativeSpeechFrame, NativeToolResult, NativeTurnRuntime
from training_suite.sophon_speech import SophonSpeech
from training_suite.training.omni_encoder_bridge import PackedLanguageInputs

from .playback_rearm import PlaybackRearm
from .preferences import read_preferences, voice_profile
from .speak_thinking import start_reasoning_player
from .terminal_input import PASSWORD_REQUEST, TERMINAL_HANDLE, spoken_password
from .tools import VOICE_TOOL_ROUNDS, PortalTools, active_tools
from .voice_activity import TurnAdmission, publish_activity
from .runtime_observatory import publish_runtime_event
from .personality import prompt_suffix
from .voice_sources import DEFAULT, VoiceSources

RATE = 16_000
FRAME = 512
SOPHON_VAD_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
_MARKER = re.compile(r"\ufdd0([0-9]+)\ufdd1")


def log(**fields):
    print(json.dumps(fields) + "\n", end="", flush=True)


class SpeechDetector:
    def __init__(self, model: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(64, dtype=np.float32)
        self.pending = bytearray()

    def probability(self, audio) -> float:
        signal = np.concatenate((self.context, audio))[None, :]
        score, self.state = self.session.run(None, {
            "input": signal, "state": self.state, "sr": np.array(RATE, dtype=np.int64),
        })
        self.context = audio[-64:].copy()
        return float(score[0, 0])

    def stream_probabilities(self, pcm: bytes) -> list[float]:
        self.pending.extend(pcm)
        values = []
        while len(self.pending) >= FRAME * 2:
            frame = np.frombuffer(self.pending[:FRAME * 2], dtype="<i2").astype(np.float32) / 32768
            del self.pending[:FRAME * 2]
            values.append(self.probability(frame))
        return values


def capture_turn(source: str, vad: SpeechDetector, channels: int, channel: int, *, after_playback=False,
                 ready=None):
    command = [
        "parec", "--raw", "--device", source, "--format=s16le", f"--rate={RATE}",
        f"--channels={channels}", "--latency-msec=35",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as capture:
        try:
            vad.reset()
            rearm = PlaybackRearm() if after_playback else None
            lead = deque(maxlen=10)
            speech = []
            voiced = quiet = 0
            frame_size = FRAME * channels * 2
            while raw := capture.stdout.read(frame_size):
                if len(raw) != frame_size:
                    break
                if ready is not None:
                    ready()
                    ready = None
                mono = np.frombuffer(raw, dtype="<i2").reshape(FRAME, channels)[:, channel]
                audio = mono.astype(np.float32) / 32768
                probability = vad.probability(audio)
                if rearm is not None:
                    if rearm.advance(probability):
                        log(event="microphone_rearmed", delay_ms=rearm.frames_seen * FRAME * 1000 // RATE)
                        rearm = None
                    continue
                if not speech:
                    lead.append(audio)
                    voiced = voiced + 1 if probability >= 0.6 else 0
                    if voiced >= 5:
                        speech.extend(lead)
                        log(event="speech_detected")
                    continue
                speech.append(audio)
                quiet = quiet + 1 if probability < 0.38 else 0
                if quiet >= 15 or len(speech) >= 625:
                    return np.concatenate(speech)
        finally:
            capture.terminate()
            capture.wait(timeout=4)
    raise RuntimeError("microphone capture ended")


def configure_orin(memory_limit_mib: int):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 7):
        raise RuntimeError("the Orin profile requires one SM87 CUDA device")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < memory_limit_mib * 1024**2 <= capacity:
        raise ValueError("invalid Orin CUDA memory limit")
    torch.cuda.set_per_process_memory_fraction(memory_limit_mib * 1024**2 / capacity, device=0)


def configure_encoder_compatibility():
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

    forward = Qwen3OmniMoeAudioEncoder.forward
    parameters = inspect.signature(forward).parameters
    if "return_dict" not in parameters and not any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    ):
        def compatible_forward(self, *args, return_dict=None, **kwargs):
            return forward(self, *args, **kwargs)
        Qwen3OmniMoeAudioEncoder.forward = compatible_forward


class VoiceBackplane(NativeAudioBackplane):
    """Retain bounded acoustic spans and render only the active tool schemas."""

    prior_audio = ()

    def pack(self, messages, media=None, *, tools=None, audio_index=None):
        if not self.prior_audio or media is None:
            return super().pack(messages, media, tools=tools, audio_index=audio_index)
        positions = {**dict(self.prior_audio), audio_index: media}
        rendered_messages = [
            {**message, "content": f"\ufdd0{index}\ufdd1\n" + message["content"]}
            if index in positions else message
            for index, message in enumerate(messages)
        ]
        text = self.tokenizer.apply_chat_template(
            rendered_messages, tools=tools, tokenize=False, add_generation_prompt=True,
        )
        markers = list(_MARKER.finditer(text))
        if [int(marker.group(1)) for marker in markers] != sorted(positions):
            raise ValueError("the native chat template moved an audio span")
        table = self.model.get_input_embeddings()
        device = table.weight.device
        embedding_parts, mask_parts = [], []

        def append_text(segment):
            ids = self.tokenizer.encode(segment, add_special_tokens=False, return_tensors="pt").to(device)
            embedding_parts.append(table(ids))
            mask_parts.append(torch.ones_like(ids, dtype=torch.bool))

        offset = 0
        for marker in markers:
            append_text(text[offset:marker.start()])
            span = positions[int(marker.group(1))]
            embedding_parts.append(span.embeddings.to(device=device, dtype=table.weight.dtype))
            mask_parts.append(span.attention_mask.to(device=device, dtype=torch.bool))
            offset = marker.end()
        append_text(text[offset:])
        return PackedLanguageInputs(torch.cat(embedding_parts, dim=1), torch.cat(mask_parts, dim=1), None)

    def complete_turn(self, messages, *, media=None, tools=None, audio_index=None,
                      max_new_tokens, cancelled):
        allowed = active_tools(tools or [], messages, audio_index)
        with torch.inference_mode():
            packed = self.pack(messages, media, tools=allowed, audio_index=audio_index)
            ids = self.generate(packed, max_new_tokens=max_new_tokens, cancelled=cancelled)
            raw = self.tokenizer.decode(ids[0], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if cancelled.is_set():
            return None
        turn = decode_native_turn(self.signature.architecture, raw)
        names = {item["function"]["name"] for item in allowed}
        if any(call.name not in names for call in turn.calls):
            raise ValueError("the model requested a tool outside its current catalog")
        return turn


def read_wave(path: Path):
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim != 1:
        raise ValueError("use a mono WAV for replay")
    return resample_poly(audio, RATE, rate).astype(np.float32)


def pcm16(audio):
    return (np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()


def start_player(sink, volume=None):
    return subprocess.Popen(
        ["pacat", "--raw", "--playback", "--device", sink, "--format=s16le",
         "--rate=24000", "--channels=1", "--latency-msec=65", "--client-name=Sophon standalone",
         *([f"--volume={round(volume * 65536 / 100)}"] if volume is not None else [])],
        stdin=subprocess.PIPE,
    )


def password_status(pcm, pending, runtime, tools):
    handle, deadline = pending
    if time.monotonic() > deadline:
        status = "The password input expired. Ask me to check the terminal again."
    else:
        try:
            password = spoken_password(runtime.backplane.recognize_password(pcm))
            if password is None:
                status = "Password entry cancelled."
            elif tools.submit_password(handle, password):
                status = "I sent the password to the terminal. Ask me to check what happened next."
            else:
                status = "I couldn't confirm password submission. Ask me to check the terminal."
        except (RuntimeError, OSError, ValueError):
            status = "I couldn't transcribe the password. Ask me to check the terminal again."
    return status


def respond_to_password(audio, pending, runtime, tools, language, sink):
    status = password_status(pcm16(audio), pending, runtime, tools)
    player = start_player(sink)
    try:
        for frame in runtime.speech.frames(status, language):
            player.stdin.write(frame)
    finally:
        player.stdin.close()
        if player.wait(timeout=12) != 0:
            raise RuntimeError("speaker playback failed")


def conduct_turn(audio, history, profile, runtime, embed, tools, *, sink=None, fixture=None, preferences_root=None):
    start = time.monotonic()
    cancel = Event()
    media = embed(pcm16(audio), cancel)
    messages = [{"role": "system", "content": profile["system_prompt"] + prompt_suffix(
        preferences_root, affect_available=os.environ.get("PHOSPHOR_AFFECT_AVAILABLE") == "1")}]
    prior_audio = []
    for earlier_audio, earlier_messages in history:
        prior_audio.append((len(messages), earlier_audio))
        messages.extend(earlier_messages)
    user = {"role": "user", "content": ""}
    messages.append(user)
    transcript = [user]
    runtime.backplane.prior_audio = prior_audio
    first = player = None
    reply = ""
    results = []
    password_prompts = set()
    tools.password_request = None
    try:
        for event in tools.run_committed_turn(
            runtime, messages, media=media, cancelled=cancel,
            max_new_tokens=profile["max_new_tokens"],
            max_tool_rounds=getattr(runtime.backplane, "tool_rounds", VOICE_TOOL_ROUNDS),
            language=profile["language"],
        ):
            if isinstance(event, NativeAssistantTurn):
                transcript.append(event.as_message())
                if event.calls:
                    log(event="tool_call", names=[call.name for call in event.calls], fixture=fixture)
                elif event.disposition != "progress":
                    reply = event.text
            elif isinstance(event, NativeToolResult):
                if event.call.name == "terminal_session" and event.status == "ok" and isinstance(event.data, dict):
                    handle = event.data.get("terminal_password_prompt")
                    if isinstance(handle, str) and TERMINAL_HANDLE.fullmatch(handle):
                        password_prompts.add(handle)
                transcript.append(event.as_message())
                results.append({"name": event.call.name, "status": event.status})
                error_code = event.data.get("error") if event.status == "error" and isinstance(event.data, dict) else None
                fields = {"error_code": error_code} if isinstance(error_code, str) and re.fullmatch(
                    r"[A-Za-z_]{1,64}", error_code,
                ) else {}
                log(event="tool_result", name=event.call.name, status=event.status, fixture=fixture, **fields)
            elif isinstance(event, NativeSpeechFailure):
                raise RuntimeError(event.message)
            elif isinstance(event, NativeSpeechFrame):
                payload = event.pcm
                if first is None and len(payload) and np.max(np.abs(np.frombuffer(payload, dtype="<i2").astype(np.int32))) > 30:
                    first = round(time.monotonic() - start, 3)
                    log(event="first_non_silent_pcm", after_turn_commit_s=first,
                        speaker_stream=bool(sink), fixture=fixture)
                if sink:
                    if player is None:
                        player = start_player(sink)
                    player.stdin.write(payload)
    finally:
        cancel.set()
        runtime.backplane.prior_audio = ()
        if player is not None:
            player.stdin.close()
            if player.wait(timeout=12) != 0:
                raise RuntimeError("speaker playback failed")
    if not reply.strip() or first is None:
        raise RuntimeError("turn produced no audible final response")
    if reply == PASSWORD_REQUEST and len(password_prompts) == 1:
        tools.password_request = next(iter(password_prompts)), time.monotonic() + 75
    history.append((media, transcript))
    return reply, results


def start(args):
    if args.ornith_url:
        from .ornith import AudioTurn, OrnithBackplane, image_part

        profile = json.loads(args.profile.read_text(encoding="utf-8"))

        def embed(pcm, _cancel):
            return AudioTurn(pcm, image=image_part(args.image) if args.image is not None else None)

        transcription_url = profile.get("transcription_url")
        reference = None
        if not transcription_url and profile.get("acoustic_reference", True):
            try:
                from scripts.prism_acoustic_reference import AcousticReference, cached_reference_model
                model = cached_reference_model()
                if model is not None:
                    reference = AcousticReference(model, sys.executable, profile.get("language", "en"))
                    reference.start(wait=0.2)
            except (ImportError, OSError, ValueError):
                pass
        with OrnithBackplane(args.ornith_url, args.ornith_model, transcription_url=transcription_url, reference=reference,
                             learning_root=getattr(args, "preferences_root", None)) as backplane:
            run_voice(args, profile, backplane, embed, {
                "backplane": args.ornith_model,
                "audio_path": "configured_transcription_worker" if transcription_url else "trained_transcript_bridge",
                "image_attached": args.image is not None,
            })
        return
    if args.orin:
        native_server.configure_scoped_cuda = configure_orin
        configure_encoder_compatibility()
    torch.set_num_threads(2)
    profile = read_profile(args.profile)
    backplane, embed, metadata = load_acoustic_stack(profile, args.memory_mib)
    if backplane.signature.architecture != "qwen3":
        raise ValueError("the acoustic history profile requires a Qwen3 backplane")
    backplane = VoiceBackplane(backplane.model, backplane.tokenizer)
    run_voice(args, profile, backplane, embed, metadata)


class ManagedSpeech(SophonSpeech):
    """Take a consistent voice selection before opening each speech stream."""

    def __init__(self, url, voice, state):
        super().__init__(url, voice=voice, allow_affect=os.environ.get("PHOSPHOR_AFFECT_AVAILABLE") == "1",
                         refresh_on_pcm=True, exclude_consumer_wait=True, max_audio_seconds=None)
        self.sources = VoiceSources(state)

    def for_language(self, language):
        stream = copy(self)
        selected = self.sources.selected()
        if selected != DEFAULT and language.lower().split("-")[0] == "en":
            stream.voice = selected
        return stream

    def _stream_frames(self, text, language, cancelled, *, final_text=None, updates=None):
        stream = self.for_language(language)
        options = {"updates": updates} if updates is not None else {}
        return super(ManagedSpeech, stream)._stream_frames(text, language, cancelled, final_text=final_text, **options)


def run_voice(args, profile, backplane, embed, metadata):
    from training_suite.sophon_addressee import configured_addressee

    root = getattr(args, "preferences_root", None)
    native = os.environ.get("PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE") == "native"
    profile = voice_profile(root, profile, native=native)
    if native:
        backplane.live_system_message = profile["system_prompt"]
    speech = (ManagedSpeech(profile["speech_worker_url"], profile.get("voice"), root / "state")
              if root is not None else SophonSpeech(profile["speech_worker_url"], voice=profile.get("voice"),
                                                 allow_affect=os.environ.get("PHOSPHOR_AFFECT_AVAILABLE") == "1",
                                                 refresh_on_pcm=True, exclude_consumer_wait=True, max_audio_seconds=None))
    runtime = NativeTurnRuntime(backplane, speech, addressee=configured_addressee())
    replay_history = deque(maxlen=6)
    with PortalTools(args.tools_url, args.token_file, tool_timeout_s=profile.get("tool_timeout_s", 20)) as tools:
        log(event="voice_ready", catalog_size=len(tools.definitions), **metadata)
        for path in args.probe:
            try:
                history = replay_history if args.probe_history else deque(maxlen=6)
                reply, results = conduct_turn(read_wave(path), history, profile, runtime,
                                              embed, tools, fixture=path.name)
            except (RuntimeError, OSError, ValueError, ValidationError) as error:
                log(event="fixture_failed", fixture=path.name, error_type=type(error).__name__)
                continue
            log(event="fixture_complete", fixture=path.name, reply=reply, tools=results)
        if args.probe_only:
            return
        ready_file = getattr(args, "ready_file", None)

        admission = None
        if os.environ.get("PHOSPHOR_UNIFIED_MEMORY") == "1":
            admission = TurnAdmission(root / "state" if root else None)

        def activity_log(**fields):
            log(**fields)
            memory = admission.check(fields["event"]) if admission is not None else {}
            if fields["event"] == "microphone_reconnecting" and ready_file is not None:
                ready_file.unlink(missing_ok=True)
            try:
                publish_activity(root, fields["event"], **memory)
                publish_runtime_event(root, fields)
            except OSError as error:
                log(event="activity_status_failed", error_type=type(error).__name__)

        def listening(capture_source, playback_sink):
            activity_log(event="listening", source=capture_source, sink=playback_sink)
            if ready_file is not None:
                ready_file.touch()

        if args.ornith_url and (args.duplex or profile.get("duplex", False)):
            from .duplex_voice import run_microphone

            if hashlib.sha256(args.vad.read_bytes()).hexdigest() != SOPHON_VAD_SHA256:
                raise ValueError("duplex capture requires the pinned Sophon Silero model")
            vad = SpeechDetector(args.vad)
            preferences = read_preferences(root) if root is not None else {}
            volume = profile.get("playback_volume")
            run_microphone(args.source, args.sink, args.channels, args.channel, vad, profile, runtime, embed, tools,
                           lambda sink: start_player(sink, volume),
                           lambda pcm, pending: password_status(pcm, pending, runtime, tools),
                           activity_log, listening, reasoning_player=lambda sink: start_reasoning_player(sink, volume),
                           with_aec=not args.echo_cancelled_input and profile.get("echo_cancel", True),
                           preferences_root=root, prefer_default=preferences.get("microphone") == "")
            return
        source = args.source or subprocess.check_output(["pactl", "get-default-source"], text=True).strip()
        sink = args.sink or subprocess.check_output(["pactl", "get-default-sink"], text=True).strip()
        if ready_file is not None:
            with start_player(sink) as player:
                player.communicate(input=bytes(960), timeout=10)
                if player.returncode:
                    raise RuntimeError("speaker playback could not start")
        vad = SpeechDetector(args.vad)
        history = deque(maxlen=6)
        after_playback = False
        first_capture = lambda: listening(source, sink)
        while True:
            audio = capture_turn(source, vad, args.channels, args.channel, after_playback=after_playback,
                                 ready=first_capture)
            first_capture = None
            after_playback = True
            try:
                if tools.password_request is not None:
                    pending, tools.password_request = tools.password_request, None
                    respond_to_password(audio, pending, runtime, tools, profile["language"], sink)
                    continue
                conduct_turn(audio, history, profile, runtime, embed, tools, sink=sink, preferences_root=root)
            except (RuntimeError, OSError, ValueError, ValidationError) as error:
                log(event="turn_failed", error_type=type(error).__name__)
                continue
            log(event="turn_complete", retained_turns=len(history))
