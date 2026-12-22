#!/usr/bin/env python3
"""Plan Phosphor's context and KV placement from current host and GPU headroom."""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

MIB = 1024 * 1024
CONTEXT_TIERS = (65_536, 32_768, 16_384, 8_192, 4_096)
HOST_MEMORY_RESERVE = 1_536 * MIB
EMERGENCY_MEMORY_RESERVE = 512 * MIB
PRESSURE_SAMPLES = 8
GROW_IDLE_SECONDS = 120
MEMORY_UNAVAILABLE = 75


@dataclass(frozen=True)
class ModelMemory:
    weights: int
    projector: int
    kv_per_token: int
    training_context: int


def lower_context_tier(attempted):
    return next((tokens for tokens in CONTEXT_TIERS if tokens < attempted), CONTEXT_TIERS[-1])


def select_orin_context(available_kib):
    if available_kib >= 23_500_000:
        return 32_768
    if available_kib >= 21_500_000:
        return 16_384
    return 8_192


def read_available_kib(meminfo):
    for line in meminfo.read_text().splitlines():
        name, _, value = line.partition(":")
        if name == "MemAvailable":
            return int(value.split()[0])
    raise ValueError("the kernel did not report available system memory")


def available_host_bytes(meminfo, membership=Path("/proc/self/cgroup"), cgroups=Path("/sys/fs/cgroup")):
    available = read_available_kib(meminfo) * 1024
    try:
        unified = next(line[3:] for line in membership.read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return available
    group = cgroups / unified.lstrip("/")
    for directory in (group, *group.parents):
        if directory != cgroups and cgroups not in directory.parents:
            break
        try:
            limit = (directory / "memory.max").read_text().strip()
            if limit != "max":
                current = int((directory / "memory.current").read_text())
                inactive = 0
                try:
                    for line in (directory / "memory.stat").read_text().splitlines():
                        if line.startswith("inactive_file "):
                            inactive = int(line.split()[1])
                            break
                except (OSError, ValueError):
                    pass
                available = min(available, max(0, int(limit) - max(0, current - inactive)))
        except (OSError, ValueError):
            continue
    return available


def pressure_signature(model, projector, meminfo=Path("/proc/meminfo"),
                       membership=Path("/proc/self/cgroup"), cgroups=Path("/sys/fs/cgroup")):
    """Bind a measured pressure ceiling to the environment where it occurred."""
    total = next(line for line in meminfo.read_text().splitlines() if line.startswith("MemTotal:"))
    limits = []
    try:
        unified = next(line[3:] for line in membership.read_text().splitlines() if line.startswith("0::"))
        group = cgroups / unified.lstrip("/")
        for directory in (group, *group.parents):
            if directory != cgroups and cgroups not in directory.parents:
                break
            try:
                limits.append((directory / "memory.max").read_text().strip())
            except OSError:
                pass
    except (OSError, StopIteration):
        pass
    files = [(path.stat().st_size, path.stat().st_mtime_ns) for path in (model, projector)]
    effective_limit = min((int(limit) for limit in limits if limit.isdecimal()), default=None)
    return hashlib.sha256(json.dumps([total, effective_limit, files]).encode()).hexdigest()


def compile_jobs(available, maximum):
    # CUDA translation units can occupy several GiB during a parallel build.
    return min(maximum, max(0, available - HOST_MEMORY_RESERVE) // (3_072 * MIB))


def watch_host_memory(meminfo, supervisor):
    low = 0
    while os.getppid() == supervisor:
        try:
            available = available_host_bytes(meminfo)
        except (OSError, ValueError) as error:
            reason = f"cannot verify host memory: {error}"
        else:
            if available >= HOST_MEMORY_RESERVE:
                low = 0
                time.sleep(0.5)
                continue
            low += 1
            if available >= EMERGENCY_MEMORY_RESERVE and low < PRESSURE_SAMPLES:
                time.sleep(0.5)
                continue
            reason = (f"only {available // MIB} MiB of host or cgroup memory is available; "
                      f"Phosphor reserves {HOST_MEMORY_RESERVE // MIB} MiB")
        print(f"Phosphor stopping its workers: {reason}.", file=sys.stderr, flush=True)
        if os.getppid() == supervisor:
            os.kill(supervisor, signal.SIGUSR1)
        return


def next_context_tier(context, training_context):
    return next((tokens for tokens in reversed(CONTEXT_TIERS)
                 if context < tokens <= training_context), None)


def context_growth_headroom(current, next_context, model, placement):
    # A unified-memory growth trial must leave the live operating reserve,
    # room for the incremental KV allocation and an additional compute margin.
    multiplier = 2 if placement == "cpu-mmap" else 1
    growth = (next_context - current) * model.kv_per_token * multiplier
    return HOST_MEMORY_RESERVE + growth + 1024 * MIB


def backplane_idle(state):
    try:
        import fcntl
        activity = json.loads((state / "voice-activity.json").read_text())
        if (activity.get("phase") != "listening" or time.monotonic() - float(activity["since"]) < GROW_IDLE_SECONDS
                or not (state / "voice.ready").exists() or (state / "dreaming.active").exists()):
            return False
        lock = state / "neural-learning.lock"
        if lock.exists():
            with lock.open("r") as stream:
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:18215/props", timeout=2) as response:
            if json.load(response).get("is_sleeping"):
                return False
        with opener.open("http://127.0.0.1:18215/slots", timeout=2) as response:
            slots = json.load(response)
        return bool(slots) and all(slot.get("is_processing") is False for slot in slots)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def watch_context_growth(meminfo, supervisor, state, growth_file, context, model, placement):
    target = next_context_tier(context, model.training_context)
    stable_since = None
    while os.getppid() == supervisor:
        try:
            enough = target is not None and available_host_bytes(meminfo) >= context_growth_headroom(
                context, target, model, placement)
        except (OSError, ValueError):
            enough = False
        if enough and backplane_idle(state):
            if stable_since is None:
                stable_since = time.monotonic()
            elif time.monotonic() - stable_since >= GROW_IDLE_SECONDS:
                temporary = growth_file.with_name(growth_file.name + ".next")
                temporary.write_text(f"{target}\n")
                temporary.replace(growth_file)
                print(f"Phosphor has sustained idle memory for {target} tokens; expanding context.",
                      file=sys.stderr, flush=True)
                if os.getppid() == supervisor:
                    os.kill(supervisor, signal.SIGUSR2)
                return
        else:
            stable_since = None
        time.sleep(5)


def memory_unavailable(reason):
    print(reason, file=sys.stderr)
    sys.exit(MEMORY_UNAVAILABLE)


def free_gpu_bytes(selector):
    command = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    if selector:
        command += ["--id", selector]
    try:
        rows = subprocess.check_output(command, text=True, timeout=4, stderr=subprocess.DEVNULL).splitlines()
        if len(rows) == 1:
            return int(rows[0].strip()) * MIB
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    raise ValueError("could not identify free VRAM on the selected CUDA device")


def read_model_memory(model, projector, gguf_path):
    sys.path.insert(0, str(gguf_path))
    from gguf import GGUFReader

    fields = GGUFReader(model).fields
    architecture = fields["general.architecture"].contents()

    def number(key, default=None):
        field = fields.get(f"{architecture}.{key}")
        value = field.contents() if field else default
        if isinstance(value, list):
            value = max(value)
        if type(value) is not int or value <= 0:
            raise ValueError(f"invalid GGUF dimension {key}")
        return value

    layers = number("block_count")
    heads = number("attention.head_count")
    kv_heads = number("attention.head_count_kv", heads)
    width = number("embedding_length") // heads
    key = number("attention.key_length", width)
    value = number("attention.value_length", width)
    # q8_0 stores each block of 32 values in 34 bytes. Budget all layers, including hybrid models.
    kv_per_token = layers * (((key * kv_heads + 31) // 32) + ((value * kv_heads + 31) // 32)) * 34
    return ModelMemory(model.stat().st_size + projector.stat().st_size, projector.stat().st_size,
                       kv_per_token, number("context_length"))


def desktop_plans(host_free, gpu_free, model, requested=None, *, prefer_gpu=False):
    # Account for runtime compute buffers and the projector's short-lived
    # allocations in addition to model file and KV sizes. The separate Talker
    # may also need new scratch after its initial warm-up.
    gpu_reserve = max(1_024 * MIB, model.projector // 2, model.weights // 8)
    gpu_budget = max(0, gpu_free - gpu_reserve)
    host_budget = max(0, host_free - max(2_048 * MIB, host_free // 5))
    plans = []
    for tokens in ((requested,) if requested else CONTEXT_TIERS):
        if tokens > model.training_context:
            continue
        cache = tokens * model.kv_per_token
        if model.weights + cache <= gpu_budget:
            plans.append((tokens, "gpu"))
        if model.weights <= gpu_budget and cache <= host_budget:
            plans.append((tokens, "host-kv"))
        # Allow the server to keep KV on its compute devices in the opt-in
        # profile. Keep an intentionally conservative bound on host weights,
        # and retain the original host-KV fitted path as a fallback.
        if prefer_gpu and model.projector + cache <= gpu_budget and model.weights <= host_budget:
            plans.append((tokens, "fit-kv"))
        if model.projector < gpu_budget and model.weights + cache <= host_budget:
            plans.append((tokens, "fit"))
    if prefer_gpu:
        # A smaller fully resident window often decodes faster than a larger
        # CPU-KV window. Explicit context requests still have only one tier.
        priority = {"gpu": 0, "fit-kv": 1, "host-kv": 2, "fit": 3}
        plans.sort(key=lambda plan: (priority[plan[1]], -plan[0]))
    return plans


def jetson_plans(host_free, model, requested=None):
    """Use the remaining unified budget after the Talker has loaded once."""
    budget = max(0, host_free - HOST_MEMORY_RESERVE)
    contexts = [tokens for tokens in ((requested,) if requested else CONTEXT_TIERS)
                if tokens <= model.training_context]
    # CUDA model buffers remain resident. With CPU mmap, model pages can be reclaimed
    # under pressure. Keep a useful working set plus the projector and non-mapped KV.
    cuda_base = model.weights + 768 * MIB
    cpu_base = model.projector + max(2_048 * MIB, (model.weights - model.projector) // 2) + 768 * MIB
    return [(tokens, placement) for base, placement, kv_multiplier in ((cuda_base, "gpu", 1), (cpu_base, "cpu-mmap", 2))
            for tokens in contexts if base + tokens * model.kv_per_token * kv_multiplier <= budget]


def neural_sleep_seconds(host_free, model, tokens, placement):
    """Enable idle unloading only when concurrent CPU learning will not fit."""
    base = model.weights + 768 * MIB
    multiplier = 1
    if placement == "cpu-mmap":
        base = model.projector + max(2_048 * MIB, (model.weights - model.projector) // 2) + 768 * MIB
        multiplier = 2
    remaining = host_free - base - tokens * model.kv_per_token * multiplier
    # Perception encoders and acoustic workspaces are initialized after the
    # backplane plan. Allow their modest additional resident working set.
    learning_reserve = model.weights - model.projector + 3_072 * MIB
    return 60 if remaining < learning_reserve else 0


def talker_startup_bytes(speech):
    # The pinned Talker retains its model tensors and allocates transient conversion
    # buffers, CUDA libraries and the streaming audio workspace while loading.
    return sum(path.stat().st_size for path in speech.rglob("*.safetensors")) + 3_072 * MIB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--projector", type=Path)
    parser.add_argument("--gguf-path", type=Path)
    parser.add_argument("--gpu", default="")
    parser.add_argument("--unified-memory", action="store_true")
    parser.add_argument("--neural-sleep-placement", choices=("gpu", "cpu-mmap"))
    parser.add_argument("--pressure-signature", action="store_true")
    parser.add_argument("--context", type=int)
    parser.add_argument("--prefer-gpu", action="store_true")
    parser.add_argument("--max-context", type=int, choices=CONTEXT_TIERS)
    parser.add_argument("--lower-context", type=int)
    parser.add_argument("--host-preflight", action="store_true")
    parser.add_argument("--talker-preflight", type=Path)
    parser.add_argument("--compile-jobs", type=int)
    parser.add_argument("--watch-supervisor", type=int)
    parser.add_argument("--growth-file", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--grow-context", type=int)
    parser.add_argument("--placement", default="gpu")
    args = parser.parse_args()
    if args.pressure_signature:
        if args.model is None or args.projector is None:
            parser.error("--pressure-signature requires the model and projector")
        print(pressure_signature(args.model,args.projector))
        return
    if args.lower_context is not None:
        print(lower_context_tier(args.lower_context))
        return
    if args.watch_supervisor is not None:
        if args.grow_context is None:
            watch_host_memory(args.meminfo, args.watch_supervisor)
        else:
            model = read_model_memory(args.model, args.projector, args.gguf_path)
            watch_context_growth(args.meminfo, args.watch_supervisor, args.state, args.growth_file,
                                 args.grow_context, model, args.placement)
        return
    host_free = available_host_bytes(args.meminfo)
    if args.compile_jobs is not None:
        jobs = compile_jobs(host_free, args.compile_jobs)
        if jobs < 1:
            memory_unavailable(f"Phosphor needs additional host memory to compile CUDA safely. "
                               f"Currently available: {host_free // MIB} MiB.")
        print(jobs)
        return
    if args.host_preflight or args.talker_preflight:
        required = HOST_MEMORY_RESERVE
        if args.talker_preflight:
            required += talker_startup_bytes(args.talker_preflight)
        if host_free < required:
            memory_unavailable(f"Phosphor needs approximately {required // MIB} MiB of available host or unified "
                               f"memory including its reserve. The host and cgroup currently allow {host_free // MIB} MiB.")
        return
    if args.model is None:
        print(select_orin_context(host_free // 1024))
        return
    try:
        model = read_model_memory(args.model, args.projector, args.gguf_path)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Phosphor could not read the backplane model metadata: {error}") from error
    if args.neural_sleep_placement:
        if args.context is None:
            parser.error("--neural-sleep-placement requires the chosen --context")
        print(neural_sleep_seconds(host_free, model, args.context, args.neural_sleep_placement))
        return
    if args.max_context is not None:
        model = replace(model, training_context=min(args.max_context, model.training_context))
    try:
        if args.unified_memory:
            gpu_free = None
            plans = jetson_plans(host_free, model, args.context)
        else:
            gpu_free = free_gpu_bytes(args.gpu)
            plans = desktop_plans(host_free, gpu_free, model, args.context, prefer_gpu=args.prefer_gpu)
    except ValueError as error:
        memory_unavailable(f"Phosphor could not measure memory for the backplane: {error}")
    else:
        available = (f"{host_free // MIB} MiB unified memory" if gpu_free is None
                     else f"{host_free // MIB} MiB host, {gpu_free // MIB} MiB GPU")
        print(f"Phosphor memory after voice warmup: {available}; "
              f"model/projector {model.weights // MIB} MiB, estimated KV {model.kv_per_token} bytes/token", file=sys.stderr)
    if not plans:
        memory_unavailable("Phosphor cannot fit the model and context into the available memory.")
    for tokens, placement in plans:
        print(tokens, placement)


if __name__ == "__main__":
    main()
