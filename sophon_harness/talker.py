"""Launch the original Sophon streaming Talker on the local interface."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import runpy
import sys


def provide_triton_when_absent() -> bool:
    """Let the pinned Talker load where Triton is not installed, such as Jetson Orin.

    The Talker imports Triton at module load only for its optional FP8 row-quantize
    kernel. Without Triton that path is turned off (T32_F8TRI=0 selects the engine's
    PyTorch implementation and FP8 stays off by default), and a minimal stand-in
    module lets the kernel definition be read without ever being compiled or run.
    """
    import importlib.machinery
    import importlib.util
    import types

    if importlib.util.find_spec("triton") is not None:
        return False
    os.environ["T32_F8TRI"] = "0"
    if os.environ.get("T32_FP8") == "1":
        raise RuntimeError("the FP8 Talker path needs Triton, which is not installed")

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("Triton is not installed on this device")

    class Kernel:
        def __init__(self, function):
            self.function = function

        def __getitem__(self, _grid):
            return unavailable

        __call__ = unavailable

    language = types.ModuleType("triton.language")
    language.constexpr = object
    language.__getattr__ = lambda _name: unavailable
    triton = types.ModuleType("triton")
    triton.jit = lambda function=None, **_options: Kernel(function) if function else Kernel
    triton.language = language
    # Packages that probe with find_spec need a spec; with no installed distribution
    # metadata they still report Triton as unavailable.
    triton.__spec__ = importlib.machinery.ModuleSpec("triton", None)
    language.__spec__ = importlib.machinery.ModuleSpec("triton.language", None)
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = language
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned Sophon Realtime source")
    parser.add_argument("--speech-weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18213)
    parser.add_argument("--memory-mib", type=int)
    parser.add_argument("--orin", action="store_true")
    parser.add_argument("--unified-memory", action="store_true")
    parser.add_argument("--voice-state", type=Path, help="Use managed local voice presets")
    args = parser.parse_args()
    speech_weights = args.speech_weights.resolve()
    base_config = speech_weights / "base/config.json"
    if not base_config.is_file():
        parser.error(f"missing Sophon base config: {base_config}. Prepare the full Phosphor weights bundle.")
    source = args.source.resolve()
    entry = source / "sophon_expressive/talker220_server.py"
    if not entry.is_file():
        parser.error(f"missing Sophon Talker entry point: {entry}. Prepare the pinned Sophon source checkout.")

    from aiohttp import web
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("the Talker needs one scoped CUDA device")
    if args.orin and torch.cuda.get_device_capability(0) != (8, 7):
        raise RuntimeError("the Orin profile needs an SM87 CUDA device")
    device_bytes = torch.cuda.get_device_properties(0).total_memory
    memory_budget = min(device_bytes, args.memory_mib * 1024**2) if args.memory_mib else device_bytes
    if args.memory_mib:
        torch.cuda.set_per_process_memory_fraction(memory_budget / device_bytes)

    os.environ["SOPHON_MODEL_DIR"] = str(speech_weights)
    # A desktop Talker shares VRAM with the backplane. The default 16-slot
    # warmup can exhaust a 16 GiB device before microphone capture starts.
    unified_memory = args.orin or args.unified_memory
    if unified_memory or memory_budget <= 16 * 1024**3:
        single_session = {
            "S220_SLOTS": "1", "S220_PREP_WARM": "0", "S220_KVC_WARM": "0", "S220_AD_GRAPH": "0",
            "S220_HIFT_GRAPH": "0", "S220_E2B_ALL": "0", "E2V2_KVCG": "0",
        }
        if unified_memory:
            os.environ.update(single_session)
        else:
            for key, value in single_session.items():
                os.environ.setdefault(key, value)
    provide_triton_when_absent()
    sys.path.insert(0, str(source))
    run_app = web.run_app

    def start_on_loopback(*app_args, **app_kwargs):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        app_kwargs["host"] = "127.0.0.1"
        return run_app(*app_args, **app_kwargs)

    web.run_app = start_on_loopback
    if args.voice_state is not None or (speech_weights / "affect-controls.json").is_file():
        from training_suite.sophon_voice_profiles import _launch
        from .voice_sources import VoiceSources

        profiles = VoiceSources(args.voice_state) if args.voice_state is not None else {}
        _launch(entry.parent, speech_weights, profiles, args.port)
    else:
        sys.argv = [str(entry), "--port", str(args.port)]
        runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
