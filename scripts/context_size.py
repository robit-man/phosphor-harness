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
# The warm Talker is already resident when planning. The portal, microphone
# worker, first multimodal request and synthesis can still allocate memory.
UNIFIED_TURN_RESERVE = 2_048 * MIB
UNIFIED_LOAD_OVERHEAD = 1_536 * MIB
UNIFIED_CHECKPOINTS = 4
UNIFIED_MINIMUM = HOST_MEMORY_RESERVE + UNIFIED_TURN_RESERVE
PRESSURE_SAMPLES = 8
GROW_IDLE_SECONDS = 120
MEMORY_UNAVAILABLE = 75


def memory_reserve(minimum):
    """Apply the user's free-memory target without weakening the platform guard."""
    return max(minimum, int(os.environ.get("PHOSPHOR_RESERVE_MIB", "0")) * MIB)


@dataclass(frozen=True)
class ModelMemory:
    weights: int
    projector: int
    kv_per_token: int
    training_context: int
    recurrent: int = 0
    blocks: int = 0
    max_block_bytes: int = 0
    mapped_input_bytes: int = 0


@dataclass(frozen=True)
class MemorySample:
    host_available: int
    available: int
    service_current: int | None
    limiting_group: str | None
    swap_free: int

    def report(self):
        fields = {"host_available_bytes": self.host_available, "available_bytes": self.available,
                  "swap_free_bytes": self.swap_free}
        if self.service_current is not None:
            fields["service_current_bytes"] = self.service_current
        if self.limiting_group:
            fields["reason"] = "cgroup_limit"
        return fields


def lower_context_tier(attempted):
    return next((tokens for tokens in CONTEXT_TIERS if tokens < attempted), CONTEXT_TIERS[-1])


def select_orin_context(available_kib):
    if available_kib >= 23_500_000:
        return 32_768
    if available_kib >= 21_500_000:
        return 16_384
    return 8_192


def memory_sample(meminfo, membership=Path("/proc/self/cgroup"), cgroups=Path("/sys/fs/cgroup")):
    values = {}
    for line in meminfo.read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemAvailable", "SwapFree"):
            values[key] = int(value.split()[0]) * 1024
    if "MemAvailable" not in values:
        raise ValueError("the kernel did not report available system memory")
    available = values["MemAvailable"]
    current = limiting = None
    try:
        unified = next(line[3:] for line in membership.read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return MemorySample(available, available, None, None, values.get("SwapFree", 0))
    group = cgroups / unified.lstrip("/")
    for directory in (group, *group.parents):
        if directory != cgroups and cgroups not in directory.parents:
            break
        limits = []
        for name in ("memory.max", "memory.high"):
            try:
                value = (directory / name).read_text().strip()
            except FileNotFoundError:
                continue
            if value != "max":
                limits.append(int(value))
        if not limits and directory != group:
            continue
        try:
            usage = int((directory / "memory.current").read_text())
        except FileNotFoundError:
            if limits:
                raise
            continue
        if directory == group:
            current = usage
        if not limits:
            continue
        # memory.current includes reclaimable file cache. Dirty and writeback
        # pages may need I/O to reclaim. Never count swap as allocatable RAM.
        try:
            stats = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
            inactive = max(0, int(stats.get("inactive_file", 0)) - int(stats.get("file_dirty", 0))
                           - int(stats.get("file_writeback", 0)))
        except (OSError, ValueError):
            inactive = 0
        remaining = max(0, min(limits) - max(0, usage - inactive))
        if remaining < available:
            available, limiting = remaining, str(directory)
    return MemorySample(values["MemAvailable"], available, current, limiting, values.get("SwapFree", 0))


def available_host_bytes(meminfo, membership=Path("/proc/self/cgroup"), cgroups=Path("/sys/fs/cgroup")):
    return memory_sample(meminfo, membership, cgroups).available


def pressure_signature(model, projector, meminfo=Path("/proc/meminfo"),
                       membership=Path("/proc/self/cgroup"), cgroups=Path("/sys/fs/cgroup"),
                       preferences=None):
    """Bind a measured pressure ceiling to the environment where it occurred."""
    total = next(line for line in meminfo.read_text().splitlines() if line.startswith("MemTotal:"))
    limits = []
    try:
        unified = next(line[3:] for line in membership.read_text().splitlines() if line.startswith("0::"))
        group = cgroups / unified.lstrip("/")
        for directory in (group, *group.parents):
            if directory != cgroups and cgroups not in directory.parents:
                break
            for name in ("memory.max", "memory.high"):
                try:
                    limits.append((directory / name).read_text().strip())
                except OSError:
                    pass
    except (OSError, StopIteration):
        pass
    files = [(path.stat().st_size, path.stat().st_mtime_ns) for path in (model, projector)]
    effective_limit = min((int(limit) for limit in limits if limit.isdecimal()), default=None)
    signature = [total, effective_limit, files]
    if preferences is not None and preferences.is_file():
        limits = json.loads(preferences.read_text()).get("resources", {})
        if limits.get("mode") == "manual":
            signature.append(limits)
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def compile_jobs(available, maximum):
    # CUDA translation units can occupy several GiB during a parallel build.
    return min(maximum, max(0, available - HOST_MEMORY_RESERVE) // (3_072 * MIB))


def report_memory(stage, sample, **details):
    packet = {"event": "system_memory", "stage": stage, **sample.report(), **details}
    print(json.dumps(packet), file=sys.stderr, flush=True)
    return packet


def backplane_sleeping():
    if os.environ.get("PHOSPHOR_NEURAL_IDLE_SLEEP_SECONDS", "0") == "0":
        return False
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:18215/props", timeout=1) as response:
        return json.load(response).get("is_sleeping") is True


def turn_reserve(state, *, sleeping=False):
    if state is not None:
        try:
            measured = json.loads((state / "turn-memory.json").read_text())
            key = "wake_peak_draw_bytes" if sleeping else "peak_draw_bytes"
            return max(UNIFIED_TURN_RESERVE, int(measured[key]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return UNIFIED_TURN_RESERVE


def check_turn_memory(stage, meminfo=Path("/proc/meminfo"), *, state=None, sleeping=False):
    """Check the remaining allocation before a new turn, allowing brief dips."""
    required = memory_reserve(HOST_MEMORY_RESERVE + turn_reserve(state, sleeping=sleeping))
    for attempt in range(PRESSURE_SAMPLES):
        try:
            sample = memory_sample(meminfo)
        except (OSError, ValueError) as error:
            memory_unavailable(f"Phosphor cannot verify memory at {stage}: {error}")
        if sample.available >= required or sample.available < HOST_MEMORY_RESERVE + 512 * MIB:
            break
        if attempt + 1 < PRESSURE_SAMPLES:
            time.sleep(0.25)
    report_memory(stage, sample, required_bytes=required, sleeping=sleeping)
    if sample.available < required:
        memory_unavailable(f"Phosphor needs {required // MIB} MiB free for a turn; "
                           f"{sample.available // MIB} MiB available at {stage}.")
    return sample.available


def watch_host_memory(meminfo, supervisor, *, state=None):
    low = 0
    reserve = HOST_MEMORY_RESERVE
    emergency = EMERGENCY_MEMORY_RESERVE
    interval = 0.5
    if state is not None:
        # On shared memory the GPU can consume the remaining RAM in one
        # allocation. Give the supervisor time to release the workers.
        reserve += 512 * MIB
        emergency = 1024 * MIB
        interval = 0.25
    start = minimum = None
    largest_draw = wake_draw = 0
    sleeping = False
    while os.getppid() == supervisor:
        try:
            sample = memory_sample(meminfo) if state is not None else None
            available = sample.available if sample is not None else available_host_bytes(meminfo)
        except (OSError, ValueError) as error:
            reason = f"cannot verify host memory: {error}"
        else:
            if state is not None:
                try:
                    activity = json.loads((state / "voice-activity.json").read_text())
                    phase = activity["phase"]
                except (OSError, KeyError, ValueError, TypeError):
                    phase = None
                if phase in {"hearing", "thinking", "speaking"}:
                    if start is None:
                        start = int(activity.get("available_bytes", available))
                        sleeping = activity.get("sleeping", False)
                        minimum = start
                    minimum = min(minimum, available)
                elif phase == "listening" and start is not None:
                    # A cold turn includes loading the backplane. Charging that
                    # allocation again to a resident model can reject every turn.
                    draw = start - min(minimum, available)
                    if sleeping:
                        wake_draw = max(wake_draw, draw)
                    else:
                        largest_draw = max(largest_draw, draw)
                    packet = report_memory("turn_end", sample, start_bytes=start, sleeping=sleeping,
                                           minimum_bytes=min(minimum, available), peak_draw_bytes=largest_draw,
                                           wake_peak_draw_bytes=wake_draw, status=activity.get("event", "listening"))
                    try:
                        temporary = state / "turn-memory.next"
                        temporary.write_text(json.dumps(packet))
                        temporary.replace(state / "turn-memory.json")
                    except OSError as error:
                        print(f"Phosphor could not record the turn memory sample: {error}", file=sys.stderr)
                    start = minimum = None
            if available >= reserve:
                low = 0
                time.sleep(interval)
                continue
            low += 1
            if available >= emergency and low < PRESSURE_SAMPLES:
                time.sleep(interval)
                continue
            reason = (f"only {available // MIB} MiB of host or cgroup memory is available; "
                      f"Phosphor reserves {reserve // MIB} MiB")
        print(f"Phosphor stopping its workers: {reason}.", file=sys.stderr, flush=True)
        if os.getppid() == supervisor:
            os.kill(supervisor, signal.SIGUSR1)
        return


def next_context_tier(context, training_context):
    return next((tokens for tokens in reversed(CONTEXT_TIERS)
                 if context < tokens <= training_context), None)


def context_growth_headroom(current, next_context, model, placement, peak_draw=0):
    # The already loaded weights, recurrent state and scratch are reflected
    # in the current measurement. Charge only the incremental context here.
    multiplier = 2 if placement == "cpu-mmap" else 1
    growth = (next_context - current) * model.kv_per_token * multiplier
    return memory_reserve(HOST_MEMORY_RESERVE + max(UNIFIED_TURN_RESERVE, peak_draw)) + growth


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


def resident_anonymous_bytes(pid):
    """Count only the running backplane's anonymous allocation on release."""
    status = Path(f"/proc/{pid}/status").read_text().splitlines()
    return next(int(row.split()[1]) * 1024 for row in status if row.startswith("RssAnon:"))


def watch_context_growth(meminfo, supervisor, state, growth_file, context, model, placement,
                         *, backplane_pid=None, slots=1):
    # A fallback placement may recover to the same window on CUDA. Do not
    # count its file mappings twice or grow its context at the same time.
    restoring = placement == "cpu-mmap" or placement.startswith("hybrid-")
    if restoring and (not backplane_pid or not model.mapped_input_bytes):
        return
    target = context * slots if restoring else next_context_tier(context, model.training_context)
    stable_since = None
    while os.getppid() == supervisor:
        try:
            if restoring:
                # The supervisor will release this process and remeasure the
                # actual free memory before choosing any new placement.
                available = available_host_bytes(meminfo) + resident_anonymous_bytes(backplane_pid)
                required = unified_backplane_bytes(model, target, "gpu-mapped") + memory_reserve(UNIFIED_MINIMUM)
                enough = available >= required + 256 * MIB
            else:
                # Idle RAM before the first turn is not evidence of spare capacity.
                measured = json.loads((state / "turn-memory.json").read_text())
                peak_draw = int(measured["peak_draw_bytes"])
                enough = measured.get("status") == "turn_complete" and target is not None and available_host_bytes(meminfo) >= context_growth_headroom(
                    context, target, model, placement, peak_draw)
        except (OSError, ValueError, KeyError, TypeError, StopIteration):
            enough = False
        if enough and backplane_idle(state):
            if stable_since is None:
                stable_since = time.monotonic()
            elif time.monotonic() - stable_since >= GROW_IDLE_SECONDS:
                temporary = growth_file.with_name(growth_file.name + ".next")
                temporary.write_text(f"{target}\n")
                temporary.replace(growth_file)
                action = "rechecking full CUDA placement" if restoring else "expanding context"
                print(f"Phosphor has sustained idle memory for {target} tokens; {action}.",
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

    reader = GGUFReader(model)
    fields = reader.fields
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
    # Qwen3.5 alternates full attention with fixed-size delta-net state.
    # llama.cpp keeps one FP32 convolution and matrix state per recurrent
    # layer for our single sequence. Only attention layers grow with tokens.
    attention_layers = layers
    recurrent = 0
    if architecture in ("qwen35", "qwen35moe") and f"{architecture}.full_attention_interval" in fields:
        attention_layers = layers // number("full_attention_interval")
        inner = number("ssm.inner_size")
        size = number("ssm.state_size")
        convolution = (number("ssm.conv_kernel") - 1) * (inner + 2 * number("ssm.group_count") * size)
        recurrent = (layers - attention_layers) * (convolution + size * inner) * 4
    # q8_0 stores each block of 32 values in 34 bytes.
    kv_per_token = attention_layers * (((key * kv_heads + 31) // 32) + ((value * kv_heads + 31) // 32)) * 34
    # The last N transformer blocks are offloaded. Keep an upper bound
    # across blocks because attention and recurrent layers differ in size.
    sizes = [0] * layers
    mapped_input_bytes = 0
    has_output_weight = False
    for tensor in getattr(reader, "tensors", ()):
        if tensor.name == "token_embd.weight":
            mapped_input_bytes = tensor.n_bytes
        elif tensor.name == "output.weight":
            has_output_weight = True
        prefix, _, name = tensor.name.partition(".")
        block = name.partition(".")[0]
        if prefix == "blk" and block.isdecimal() and int(block) < layers:
            sizes[int(block)] += tensor.n_bytes
    return ModelMemory(model.stat().st_size + projector.stat().st_size, projector.stat().st_size,
                       kv_per_token, number("context_length"), recurrent, layers,
                       max(sizes) if all(sizes) else 0,
                       mapped_input_bytes if has_output_weight else 0)


def desktop_plans(host_free, gpu_free, model, requested=None, *, prefer_gpu=False):
    # Account for runtime compute buffers and the projector's short-lived
    # allocations in addition to model file and KV sizes. The separate Talker
    # may also need new scratch after its initial warm-up.
    gpu_reserve = memory_reserve(max(1_024 * MIB, model.projector // 2, model.weights // 8))
    gpu_budget = max(0, gpu_free - gpu_reserve)
    host_budget = max(0, host_free - max(2_048 * MIB, host_free // 5))
    plans = []
    for tokens in ((requested,) if requested else CONTEXT_TIERS):
        if tokens > model.training_context:
            continue
        cache = tokens * model.kv_per_token + model.recurrent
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


def unified_backplane_bytes(model, tokens, placement):
    # CPU mmap can reclaim model pages, but the projector and KV remain live.
    # The CPU path uses FP16 values and Q8 keys. Budget both as FP16.
    weights = model.weights
    multiplier = 1
    overhead = UNIFIED_LOAD_OVERHEAD
    if placement == "gpu-mapped":
        # Keep the input lookup file-backed. The output matrix is independent
        # and resident on the GPU with the blocks and multimodal projector.
        weights -= model.mapped_input_bytes
        # This path uses mmap, no repack and no warmup. The supervisor still
        # measures actual headroom after startup and on each turn.
        overhead = 768 * MIB
    elif placement == "cpu-mmap":
        weights = model.projector + max(2_048 * MIB, (model.weights - model.projector) // 2)
        multiplier = 2
    elif placement.startswith("hybrid-"):
        # GPU blocks stay resident. The remaining language and projector
        # tensors are mapped from disk, with a working set for both.
        gpu_bytes = int(placement.split("-")[1]) * model.max_block_bytes
        weights = gpu_bytes + max(2_048 * MIB, (model.weights - gpu_bytes) // 2)
    return (weights + overhead + tokens * model.kv_per_token * multiplier
            + model.recurrent * (1 + UNIFIED_CHECKPOINTS))


def jetson_plans(host_free, model, requested=None, *, prefer_mapped=False):
    """Shortlist placements. Actual headroom is checked again after loading."""
    budget = max(0, host_free - memory_reserve(UNIFIED_MINIMUM))
    contexts = [tokens for tokens in ((requested,) if requested else CONTEXT_TIERS)
                if tokens <= model.training_context]
    plans = [(tokens, "gpu") for tokens in contexts if unified_backplane_bytes(model, tokens, "gpu") <= budget]
    if prefer_mapped and model.mapped_input_bytes and model.max_block_bytes:
        for tokens in contexts:
            if unified_backplane_bytes(model, tokens, "gpu-mapped") <= budget:
                plans.append((tokens, "gpu-mapped"))
    if model.max_block_bytes:
        for tokens in contexts:
            for blocks in range(model.blocks - 1, 0, -1):
                placement = f"hybrid-{blocks}"
                if unified_backplane_bytes(model, tokens, placement) <= budget:
                    plans.append((tokens, placement))
                    break
    plans.extend((tokens, "cpu-mmap") for tokens in contexts
                 if unified_backplane_bytes(model, tokens, "cpu-mmap") <= budget)
    return plans


def prefer_resident_plan(meminfo, host_free, model, plans):
    """Give a near-fit mapped placement time to settle after warmup."""
    if not plans or not plans[0][1].startswith("hybrid-") or not model.mapped_input_bytes:
        return plans
    tokens = plans[0][0]
    required = unified_backplane_bytes(model, tokens, "gpu-mapped") + memory_reserve(UNIFIED_MINIMUM)
    if required - host_free > 1024 * MIB:
        return plans
    print(f"Phosphor is checking for {required // MIB} MiB of mapped CUDA headroom.", file=sys.stderr, flush=True)
    for _ in range(12):
        time.sleep(1)
        available = available_host_bytes(meminfo)
        if available >= required:
            break
    # Use the last sample even when mapped CUDA is still out of reach. A
    # split plan sized before the wait may already exceed available memory.
    return jetson_plans(available, model, prefer_mapped=True)


def neural_sleep_seconds(host_free, model, tokens, placement):
    """Enable idle unloading only when concurrent CPU learning will not fit."""
    remaining = host_free - unified_backplane_bytes(model, tokens, placement)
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
    parser.add_argument("--describe-model", action="store_true")
    parser.add_argument("--dimensions", type=int, nargs="+", metavar="BYTES")
    parser.add_argument("--gpu", default="")
    parser.add_argument("--unified-memory", action="store_true")
    parser.add_argument("--unified-flags", action="store_true")
    parser.add_argument("--neural-sleep-placement")
    parser.add_argument("--pressure-signature", action="store_true")
    parser.add_argument("--preferences", type=Path)
    parser.add_argument("--context", type=int)
    parser.add_argument("--prefer-gpu", action="store_true")
    parser.add_argument("--max-context", type=int, choices=CONTEXT_TIERS)
    parser.add_argument("--lower-context", type=int)
    parser.add_argument("--host-preflight", action="store_true")
    parser.add_argument("--plan-costs", action="store_true")
    parser.add_argument("--measure", type=int, metavar="REQUIRED_BYTES")
    parser.add_argument("--loaded", type=int, nargs=2, metavar=("AVAILABLE_BEFORE", "SWAP_FREE_BEFORE"))
    parser.add_argument("--talker-preflight", type=Path)
    parser.add_argument("--compile-jobs", type=int)
    parser.add_argument("--watch-supervisor", type=int)
    parser.add_argument("--growth-file", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--grow-context", type=int)
    parser.add_argument("--placement", default="gpu")
    parser.add_argument("--backplane-pid", type=int)
    parser.add_argument("--slots", type=int, default=1)
    args = parser.parse_args()
    if args.unified_flags:
        # The single active slot keeps its own KV. Disable the separate
        # 8 GiB host prompt cache and bound recurrent snapshots on every
        # launch, including balanced and accelerated fallback.
        print("--cache-ram 0 --ctx-checkpoints", UNIFIED_CHECKPOINTS, "--batch-size 512 --ubatch-size",
              os.environ.get("PHOSPHOR_MICROBATCH", "128"))
        return
    if args.pressure_signature:
        if args.model is None or args.projector is None:
            parser.error("--pressure-signature requires the model and projector")
        print(pressure_signature(args.model, args.projector, preferences=args.preferences))
        return
    if args.lower_context is not None:
        print(lower_context_tier(args.lower_context))
        return
    if args.describe_model:
        model = read_model_memory(args.model, args.projector, args.gguf_path)
        print(model.weights, model.projector, model.kv_per_token, model.training_context, model.recurrent,
              model.blocks, model.max_block_bytes, model.mapped_input_bytes)
        return
    if args.watch_supervisor is not None:
        if args.grow_context is None:
            watch_host_memory(args.meminfo, args.watch_supervisor, state=args.state if args.unified_memory else None)
        else:
            model = ModelMemory(*args.dimensions) if args.dimensions else read_model_memory(args.model, args.projector, args.gguf_path)
            watch_context_growth(args.meminfo, args.watch_supervisor, args.state, args.growth_file,
                                 args.grow_context, model, args.placement, backplane_pid=args.backplane_pid,
                                 slots=args.slots)
        return
    try:
        sample = memory_sample(args.meminfo)
    except (OSError, ValueError) as error:
        memory_unavailable(f"Phosphor could not measure available memory: {error}")
    host_free = sample.available
    if args.measure is not None:
        report_memory("backplane_load", sample, required_bytes=args.measure, context_tokens=args.context)
        if host_free < args.measure:
            memory_unavailable(f"Phosphor no longer has enough memory for {args.context} tokens.")
        print(host_free, sample.swap_free)
        return
    if args.loaded is not None:
        before, swap_before = args.loaded
        # Newly swapped-out pages can make the load look smaller than it
        # was. Leave room to fault them back in during the first turn.
        swapped = max(0, swap_before - sample.swap_free)
        required = memory_reserve(UNIFIED_MINIMUM) + swapped
        report_memory("backplane_ready", sample, before_bytes=before,
                      draw_bytes=before - host_free, swapped_bytes=swapped, required_bytes=required)
        if host_free < required:
            memory_unavailable(f"Phosphor backplane left {host_free // MIB} MiB free; "
                               f"need {required // MIB} MiB before starting voice workers.")
        return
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
    if args.model is None and args.dimensions is None:
        print(select_orin_context(host_free // 1024))
        return
    try:
        model = ModelMemory(*args.dimensions) if args.dimensions else read_model_memory(args.model, args.projector, args.gguf_path)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Phosphor could not read the backplane model metadata: {error}") from error
    if args.neural_sleep_placement:
        if args.context is None:
            parser.error("--neural-sleep-placement requires the chosen --context")
        print(neural_sleep_seconds(host_free, model, args.context, args.neural_sleep_placement))
        return
    if args.max_context is not None:
        model = replace(model, training_context=min(args.max_context, model.training_context))
        if args.unified_memory and args.prefer_gpu and host_free < 12_288 * MIB:
            # With the Talker already loaded, leave room for acoustic graph
            # capture and the two active native slots before idle expansion.
            model = replace(model, training_context=min(8192, model.training_context))
    try:
        if args.unified_memory:
            gpu_free = None
            plans = jetson_plans(host_free, model, args.context, prefer_mapped=args.prefer_gpu)
            if args.plan_costs and args.prefer_gpu and args.context is None:
                plans = prefer_resident_plan(args.meminfo, host_free, model, plans)
        else:
            gpu_free = free_gpu_bytes(args.gpu)
            plans = desktop_plans(host_free, gpu_free, model, args.context, prefer_gpu=args.prefer_gpu)
    except (OSError, ValueError) as error:
        memory_unavailable(f"Phosphor could not measure memory for the backplane: {error}")
    else:
        available = (f"{host_free // MIB} MiB unified memory" if gpu_free is None
                     else f"{host_free // MIB} MiB host, {gpu_free // MIB} MiB GPU")
        print(f"Phosphor memory after voice warmup: {available}; "
              f"model/projector {model.weights // MIB} MiB, estimated KV {model.kv_per_token} bytes/token", file=sys.stderr)
    if not plans:
        memory_unavailable(f"Phosphor cannot fit the model and context while leaving "
                           f"{memory_reserve(UNIFIED_MINIMUM if args.unified_memory else 1024 * MIB) // MIB} MiB free.")
    for tokens, placement in plans:
        if args.plan_costs and args.unified_memory:
            required = unified_backplane_bytes(model, tokens, placement) + memory_reserve(UNIFIED_MINIMUM)
            print(tokens, placement, required)
        else:
            print(tokens, placement)


if __name__ == "__main__":
    main()
