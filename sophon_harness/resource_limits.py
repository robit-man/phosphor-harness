"""Per-device limits for the local Phosphor backplane."""

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class ResourceLimits:
    mode: str
    reserve_mib: int
    cpu_threads: int
    cache_mib: int
    microbatch: int


def shared_memory(root):
    # The installer records its Jetson detection in the service configuration.
    try:
        config = (root / "service.env").read_text()
    except FileNotFoundError:
        return False
    return any("jetson_args=" in line and "--unified-memory" in line for line in config.splitlines())


def cpu_count():
    return max(1, len(os.sched_getaffinity(0)))


def automatic_limits(unified):
    return ResourceLimits("auto", 3584 if unified else 1024, min(8, max(1, cpu_count() // 2)),
                          0 if unified else 1024, 128 if unified else 256)


def resource_limits(settings, unified):
    """Resolve a policy for the machine that will actually run the service."""
    defaults = automatic_limits(unified)
    if not isinstance(settings, dict) or settings.get("mode") not in ("auto", "manual"):
        raise ValueError("Choose automatic or manual resource limits.")
    if settings["mode"] == "auto":
        if len(settings) != 1:
            raise ValueError("Automatic mode chooses all resource limits.")
        return defaults
    values = asdict(defaults)
    if settings.keys() - values.keys():
        raise ValueError("Unknown resource limit.")
    values.update(settings)
    bounds = {
        "reserve_mib": (defaults.reserve_mib, 65536),
        "cpu_threads": (1, 256),
        "cache_mib": (0, 0 if unified else 8192),
    }
    for field, (low, high) in bounds.items():
        if type(values[field]) is not int or not low <= values[field] <= high:
            raise ValueError(f"{field} must be between {low} and {high}.")
    if type(values["microbatch"]) is not int or values["microbatch"] not in (
            (64, 128) if unified else (64, 128, 256, 512)):
        raise ValueError("Select a supported GPU microbatch size.")
    values["cpu_threads"] = min(values["cpu_threads"], cpu_count())
    return ResourceLimits(**values)


def main():
    if __package__:
        from .preferences import read_preferences, save_preferences
    else:
        from preferences import read_preferences, save_preferences

    parser = argparse.ArgumentParser(prog="phosphor resources", description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help=argparse.SUPPRESS)
    parser.add_argument("mode", nargs="?", choices=("auto", "manual"))
    parser.add_argument("--reserve-mib", type=int, help="Free VRAM or shared memory to leave available")
    parser.add_argument("--cpu-threads", type=int, help="Backplane worker threads")
    parser.add_argument("--cache-mib", type=int, help="Host prompt cache, 0 disables it")
    parser.add_argument("--microbatch", type=int, help="Maximum tokens per GPU batch")
    args = parser.parse_args()
    root = args.root
    unified = shared_memory(root)
    saved = read_preferences(root).get("resources", {"mode": "auto"})
    overrides = {key: value for key, value in vars(args).items()
                 if key not in {"mode", "root"} and value is not None}
    if overrides and args.mode != "manual":
        parser.error("Specify manual to set individual limits.")
    if args.mode:
        saved = saved if args.mode == "manual" and saved.get("mode") == "manual" else {"mode": args.mode}
        saved = {**saved, **overrides}
    try:
        limits = resource_limits(saved, unified)
        if args.mode:
            save_preferences(root, {"resources": saved})
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps({**asdict(limits), "memory": "shared" if unified else "vram"}, indent=2))


if __name__ == "__main__":
    main()
