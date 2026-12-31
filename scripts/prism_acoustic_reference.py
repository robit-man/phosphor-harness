"""Optional CPU speech-recognition evidence for the native acoustic turn."""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import time


REFERENCE_REPO = "Systran/faster-whisper-base"
REFERENCE_REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"


def cached_reference_model():
    from huggingface_hub import try_to_load_from_cache

    model = try_to_load_from_cache(REFERENCE_REPO, "model.bin", revision=REFERENCE_REVISION)
    if not isinstance(model, str) or not Path(model).is_file():
        return None
    directory = Path(model).parent
    return directory if all((directory / name).is_file() for name in ("config.json", "tokenizer.json")) else None


def prepare_reference_model():
    from huggingface_hub import snapshot_download

    if cached := cached_reference_model():
        return str(cached)
    return snapshot_download(REFERENCE_REPO, revision=REFERENCE_REVISION,
                             allow_patterns=["model.bin", "config.json", "tokenizer.json", "vocabulary.*"])


class AcousticReference:
    """Keep the optional recognizer isolated from the native CUDA environment."""

    def __init__(self, model: Path, python: str, language: str):
        self.model = model
        self.python = python
        self.language = language
        self.process = None
        self.ready = False
        self.started = 0.0
        self.lock = Lock()
        atexit.register(self.close)

    def _read(self, timeout):
        if self.process is None or self.process.stdout is None:
            return None
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            return None
        try:
            return json.loads(self.process.stdout.readline())
        except (ValueError, OSError):
            return None

    def start(self, wait=30):
        if self.process is not None and self.process.poll() is None:
            if self.ready:
                return True
            if time.monotonic() - self.started > 90:
                self.close()
        else:
            self.close()
        try:
            if self.process is None:
                environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
                for key in ("PYTHONPATH", "PYTHONNOUSERSITE", "VIRTUAL_ENV"):
                    environment.pop(key, None)
                self.process = subprocess.Popen(
                    [self.python, str(Path(__file__).resolve()), "--worker", str(self.model), "--language", self.language],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=environment,
                )
                self.started = time.monotonic()
            ready = self._read(wait)
            if isinstance(ready, dict) and ready.get("ready") is True:
                self.ready = True
                return True
            # A cold CPU recognizer can take longer than the startup wait on
            # a busy machine. Leave the worker loading and check it next turn.
            if self.process.poll() is None:
                return False
        except OSError:
            pass
        self.close()
        return False

    def close(self):
        process, self.process = self.process, None
        self.ready = False
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()

    def recognize(self, pcm, cancelled):
        if cancelled.is_set() or not self.lock.acquire(blocking=False):
            return None
        try:
            if not self.start(wait=0.2):
                return None
            with TemporaryDirectory(prefix="phosphor-acoustic-reference-") as temporary:
                path = Path(temporary) / "input.pcm"
                path.write_bytes(pcm)
                process = self.process
                assert process is not None and process.stdin is not None
                process.stdin.write((json.dumps({"pcm": str(path)}) + "\n").encode())
                process.stdin.flush()
                seconds = len(pcm) / 32000
                reply = self._read(max(4, min(30, 2 + seconds)))
                if not isinstance(reply, dict):
                    self.close()
                    return None
                text = reply.get("text")
                if cancelled.is_set() or not isinstance(text, str) or not text.strip():
                    return None
                return text.strip()[:4096]
        except (OSError, ValueError):
            self.close()
            return None
        finally:
            self.lock.release()


def worker(model, language):
    import numpy as np
    from faster_whisper import WhisperModel

    recognizer = WhisperModel(str(model), device="cpu", compute_type="int8", cpu_threads=4,
                              local_files_only=True)
    vocabulary = os.environ.get("PHOSPHOR_ASR_HOTWORDS", "").strip() or None
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            path = Path(request["pcm"])
            raw = path.read_bytes()
            if not raw or len(raw) % 2 or len(raw) > 2 * 1024 * 1024:
                raise ValueError("invalid acoustic input")
            audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            segments, _ = recognizer.transcribe(audio, language=language, beam_size=1,
                                                vad_filter=False, condition_on_previous_text=False,
                                                **({"hotwords": vocabulary} if vocabulary else {}))
            segments = list(segments)
            # Do not promote an uncertain or speech-free hypothesis into evidence.
            words = [segment.text.strip() for segment in segments
                     if segment.avg_logprob >= -1.2 and segment.no_speech_prob <= .6]
            print(json.dumps({"text": " ".join(words)}, ensure_ascii=False), flush=True)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            print(json.dumps({"error": type(error).__name__}), flush=True)


def install_acoustic_reference(profile):
    model_path = os.environ.get("PHOSPHOR_PRISM_REFERENCE_MODEL")
    model = Path(model_path) if model_path else None
    language = profile.get("language", "en")
    from training_suite import sophon_native_server
    from sophon_harness.preferences import read_preferences

    token = Path(profile["phosphor_harness"]["token_file"])
    root = next((parent for parent in token.parents if (parent / "perception-models").is_dir()), token.parent.parent)
    reference = None
    if model is not None and model.is_dir() and language in {"en", "ja", "zh"}:
        reference = AcousticReference(model, os.environ.get("PHOSPHOR_PRISM_REFERENCE_PYTHON", "/usr/bin/python3"), language)
        if not reference.start():
            print("Prism: CPU acoustic reference is not ready; will retry on later turns.", file=sys.stderr, flush=True)
    # One recognizer owns the CPU worker. Queue replacement committed spans
    # so an interrupted recognition cannot drop the next turn's evidence.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prism-acoustic-reference") if reference else None
    original_load = sophon_native_server.load_acoustic_stack

    def load_with_reference(*args, **kwargs):
        backplane, embed, metadata = original_load(*args, **kwargs)

        def embed_with_reference(pcm, cancelled):
            from training_suite.sophon_runtime import ACOUSTIC_PREVIEW

            started = time.monotonic()
            _, preparing = ACOUSTIC_PREVIEW.get()
            future = (executor.submit(reference.recognize, pcm, cancelled)
                      if executor is not None and not preparing else None)
            media = embed(pcm, cancelled)
            if media is None or cancelled.is_set():
                if future is not None:
                    future.cancel()
                return media
            encoded = time.monotonic()
            if read_preferences(root).get("perception_memory", False):
                media.perception_pcm = pcm
            if future is None:
                return media
            if os.environ.get("PHOSPHOR_TEST_MODEL_FLOOR") == "prism":
                # The native audio projection is ready. Keep ASR evidence on
                # this turn without blocking the initial decoder on its worker.
                media.transcript_future = future
                def keep_reference(result):
                    if not cancelled.is_set() and not result.cancelled() and result.exception() is None:
                        if text := result.result():
                            media.transcript_evidence = text
                            media.user_text = text
                    print(json.dumps({"type": "trace.acoustic.reference", "elapsed_s": round(time.monotonic()-started, 3),
                                      "native_encoding_s": round(encoded-started, 3),
                                      "available": bool(getattr(media, "transcript_evidence", None)),
                                      "worker_ready": reference.ready}), flush=True)

                future.add_done_callback(keep_reference)
                return media
            while not future.done() and not cancelled.is_set():
                cancelled.wait(.02)
            if cancelled.is_set():
                future.cancel()
                return media
            text = future.result()
            if text and not cancelled.is_set():
                media.transcript_evidence = text
                media.user_text = text
            print(json.dumps({"type": "trace.acoustic.reference", "elapsed_s": round(time.monotonic()-started, 3),
                              "native_encoding_s": round(encoded-started, 3),
                              "available": bool(text), "worker_ready": reference.ready}), flush=True)
            return media

        embed_with_reference.floor_embed = embed
        return backplane, embed_with_reference, {**metadata, **({"acoustic_reference": "cpu"} if reference else {})}

    sophon_native_server.load_acoustic_stack = load_with_reference


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--language", required=True)
    args = parser.parse_args()
    worker(args.worker, args.language)
