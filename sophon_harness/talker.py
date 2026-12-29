"""Launch the original Sophon streaming Talker on the local interface."""

from __future__ import annotations

import argparse
import gc
import json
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


def follow_selected_voice(session_factory):
    """Resolve the local default in the renderer, keeping stock wire acknowledgements.

    Explicit named requests and the stock non-English prompts remain unchanged.
    The original launcher still validates names, affect controls and voice tensors.
    """
    def factory(stock_session, profiles, prompt_kv=None, affect_profile=None):
        profile_session = session_factory(stock_session, profiles, prompt_kv, affect_profile)

        class LocalDefaultSession(profile_session):
            def __init__(self, core, lang, voice_key, emit):
                if lang == "en" and (voice_key is None or isinstance(voice_key, str)):
                    voice, delimiter, affect = (voice_key or "").partition("\x1f")
                    if voice in ("", "brand_en"):
                        selected = profiles.selected()
                        if selected in profiles:
                            voice_key = selected + delimiter + affect
                super().__init__(core, lang, voice_key, emit)

        return LocalDefaultSession

    return factory


def release_idle_cuda_cache(empty_cache):
    """Return unused allocator blocks after the final active synthesis session."""
    from aiohttp import web

    active = 0

    @web.middleware
    async def release(request, handler):
        nonlocal active
        if request.path not in {"/tts", "/voice"}:
            return await handler(request)
        active += 1
        try:
            return await handler(request)
        finally:
            active -= 1
            if active == 0:
                empty_cache()

    return release


def compact_native_talker(core):
    """Keep original lookup rows on disk and store graph matrices in their compute dtype."""
    import torch
    from safetensors.torch import load_file

    table = load_file(os.path.join(os.environ["SOPHON_MODEL_DIR"], "talker220", "embed.safetensors"))["emb"]
    device = core.m.emb.device
    if table.shape != core.m.emb.shape or table.dtype != core.m.emb.dtype:
        raise ValueError("Incompatible Sophon text table")

    class MappedTable:
        def __getitem__(self, ids):
            return table[ids.to("cpu")].to(device)

    del core.m.emb
    core.m.emb = MappedTable()
    # Engine.load uses FP32 cross-attention projections. The decoder's
    # self-attention and its linear operators already run in BF16.
    for stack in (core.m.dec, core.m.enc, core.m.ctx_enc):
        for layer in stack.layers:
            layer.self_attn.to(dtype=core.eng.dt)
    for module in core.m.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(dtype=core.eng.dt)

    def use_mixed_precision(module):
        if isinstance(module, (torch.nn.Linear, torch.nn.MultiheadAttention)):
            module.to(dtype=torch.bfloat16)
            compute = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)(module.forward)

            def forward(*args, **kwargs):
                output = compute(*args, **kwargs)
                if isinstance(output, tuple):
                    return output[0].float(), output[1]
                return output.float()

            module.forward = forward

    # Return FP32 activations to the existing E2 convolutions and vocoder.
    core.m2.apply(use_mixed_precision)
    core.dec.estimator.apply(use_mixed_precision)
    print("Phosphor native BF16 matrices and mapped text table", flush=True)


def enable_single_session_graphs(engine, graphs, *, capture=True):
    """Keep the compact weights even when recovery disables CUDA graph capture."""
    original = engine.Core.__init__

    def initialize(core):
        original(core)
        compact_native_talker(core)
        if capture:
            core.adg = graphs.GraphFn(lambda x: core.m2(x)[1], buckets=(1,), max_graphs=6)
            core.hg = graphs.HiftGraph(core.hift, max_b=1)
            print("Phosphor single-slot graphs enabled", flush=True)

    engine.Core.__init__ = initialize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned Sophon Realtime source")
    parser.add_argument("--speech-weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18213)
    parser.add_argument("--memory-mib", type=int)
    parser.add_argument("--orin", action="store_true")
    parser.add_argument("--unified-memory", action="store_true")
    parser.add_argument("--voice-state", type=Path, help="Use managed local voice presets")
    parser.add_argument("--managed-prism-url", help="Local Prism acoustic endpoint whose stock voice follows the active preset")
    args = parser.parse_args()
    if args.managed_prism_url and args.voice_state is None:
        parser.error("managed Prism voice selection requires --voice-state")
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
    optimize_native = unified_memory and os.environ.get("PHOSPHOR_TEST_MODEL_FLOOR") == "phosphor"
    recovering = os.environ.get("PHOSPHOR_MEMORY_RECOVERY") == "1"
    if unified_memory or memory_budget <= 16 * 1024**3:
        single_session = {
            "S220_SLOTS": "1", "S220_PREP_WARM": "0", "S220_KVC_WARM": "0", "S220_AD_GRAPH": "0",
            "S220_HIFT_GRAPH": "0", "S220_E2B_ALL": "0", "E2V2_KVCG": "0",
        }
        if unified_memory:
            os.environ.update(single_session)
            # Capture only the active single-slot DiT graph on demand. The
            # multi-batch warmup would reserve graph pools for unused slots.
            if not recovering:
                os.environ["E2V2_KVCG"] = "1"
        else:
            for key, value in single_session.items():
                os.environ.setdefault(key, value)
    provide_triton_when_absent()
    sys.path.insert(0, str(source))
    if optimize_native:
        if not recovering:
            os.environ.update(S220_AHEAD="0", S220_E2B_ALL="1", S220_START_TOK="3")
        sys.path.insert(0, str(entry.parent))
        import engine220
        import graphs220

        enable_single_session_graphs(engine220, graphs220, capture=not recovering)
    run_app = web.run_app
    ready = None

    def start_on_loopback(*app_args, **app_kwargs):
        nonlocal ready
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # Retain the live tensors and graph pools, but return idle synthesis
        # blocks to the shared pool before the next acoustic request.
        application = app_args[0] if app_args else app_kwargs["app"]

        def release_cache():
            reserved = torch.cuda.memory_reserved()
            torch.cuda.empty_cache()
            remaining = torch.cuda.memory_reserved()
            if remaining < reserved:
                print(json.dumps({"event": "voice_cuda_cache_released",
                                  "reserved_before_bytes": reserved, "reserved_after_bytes": remaining,
                                  "allocated_bytes": torch.cuda.memory_allocated()}), flush=True)

        application.middlewares.append(release_idle_cuda_cache(release_cache))
        app_kwargs["host"] = "127.0.0.1"
        if args.managed_prism_url:
            ready = profiles.advertise_prism(args.managed_prism_url)
        return run_app(*app_args, **app_kwargs)

    web.run_app = start_on_loopback
    if args.voice_state is not None or (speech_weights / "affect-controls.json").is_file():
        from training_suite import sophon_voice_profiles
        from .voice_sources import VoiceSources

        profiles = VoiceSources(args.voice_state) if args.voice_state is not None else {}
        session_factory = sophon_voice_profiles._session_class
        try:
            if args.managed_prism_url:
                sophon_voice_profiles._session_class = follow_selected_voice(session_factory)
            sophon_voice_profiles._launch(entry.parent, speech_weights, profiles, args.port)
        finally:
            sophon_voice_profiles._session_class = session_factory
            if ready is not None:
                ready.unlink(missing_ok=True)
    else:
        sys.argv = [str(entry), "--port", str(args.port)]
        runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
