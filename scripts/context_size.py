#!/usr/bin/env python3
"""Plan Phosphor's context and KV placement from current host and GPU headroom."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

MIB = 1024 * 1024
CONTEXT_TIERS = (65_536, 32_768, 16_384, 8_192, 4_096)


@dataclass(frozen=True)
class ModelMemory:
    weights: int
    projector: int
    kv_per_token: int
    training_context: int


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
                available = min(available, max(0, int(limit) - current))
        except (OSError, ValueError):
            continue
    return available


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


def desktop_plans(host_free, gpu_free, model):
    gpu_budget = max(0, gpu_free - max(512 * MIB, model.weights // 14))
    host_budget = max(0, host_free - max(2_048 * MIB, host_free // 5))
    plans = []
    for tokens in CONTEXT_TIERS:
        if tokens > model.training_context:
            continue
        cache = tokens * model.kv_per_token
        if model.weights + cache <= gpu_budget:
            plans.append((tokens, "gpu"))
        if model.weights <= gpu_budget and cache <= host_budget:
            plans.append((tokens, "host-kv"))
        if model.projector < gpu_budget and model.weights + cache <= host_budget:
            plans.append((tokens, "fit"))
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--projector", type=Path)
    parser.add_argument("--gguf-path", type=Path)
    parser.add_argument("--gpu", default="")
    args = parser.parse_args()
    host_free = available_host_bytes(args.meminfo)
    if args.model is None:
        print(select_orin_context(host_free // 1024))
        return
    try:
        model = read_model_memory(args.model, args.projector, args.gguf_path)
        gpu_free = free_gpu_bytes(args.gpu)
        plans = desktop_plans(host_free, gpu_free, model)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as error:
        print(f"Phosphor memory probe unavailable ({error}). Trying the previous 8192-token GPU profile.", file=sys.stderr)
        plans = [(8192, "gpu")]
    else:
        print(f"Phosphor memory after voice warmup: {host_free // MIB} MiB host, {gpu_free // MIB} MiB GPU; "
              f"model/projector {model.weights // MIB} MiB, estimated KV {model.kv_per_token} bytes/token", file=sys.stderr)
    if not plans:
        sys.exit("Phosphor cannot fit its model and a minimum automatic context into the available memory")
    for tokens, placement in plans:
        print(tokens, placement)


if __name__ == "__main__":
    main()
