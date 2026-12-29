"""Select optional llama.cpp flags without changing the verified model or projector."""

import argparse
import re
import sys


PROFILES = ("balanced", "auto", "accelerated")
GPU_PLACEMENTS = ("gpu", "fit-kv")
NGRAM_FLAGS = (
    "--spec-type", "--spec-ngram-mod-n-match",
    "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max",
)


def supports(help_text, *flags):
    return all(re.search(r"(?<![\w-])" + re.escape(flag) + r"(?=[\s,=\[]|$)", help_text)
               for flag in flags)


def launch_args(profile, placement, help_text, *, unified_memory=False, gpu_memory_mib=0, managed_microbatch=False):
    """Return only advertised flags; fallback placements retain their existing args.

    The packaged Ornith model is a dense 9B backplane. Shorter draft lengths are
    a starting point for qualification, not the long-draft Qwen4 MoE profile.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown inference profile {profile!r}")
    if profile == "balanced" or placement not in GPU_PLACEMENTS:
        return []
    args = []
    if not unified_memory and placement == "gpu" and supports(help_text, "--lazy-mode"):
        args += ["--lazy-mode", "off"]
    if not unified_memory and supports(help_text, "--batch-size", "--ubatch-size"):
        # The unified-memory launcher applies its own mandatory batch limits.
        # Unknown discrete capacity uses the smaller laptop settings.
        batch, ubatch = (2048, 512) if gpu_memory_mib >= 36864 else (1024, 256)
        args += ["--batch-size", str(batch)]
        if not managed_microbatch:
            args += ["--ubatch-size", str(ubatch)]
    if supports(help_text, "--metrics"):
        args += ["--metrics"]
    if profile == "accelerated" and supports(help_text, *NGRAM_FLAGS) and re.search(r"(?<![\w-])ngram-mod(?![\w-])", help_text):
        n_min, n_max = (4, 12) if unified_memory else (8, 24)
        args += [
            "--spec-type", "ngram-mod",
            "--spec-ngram-mod-n-match", "24",
            "--spec-ngram-mod-n-min", str(n_min),
            "--spec-ngram-mod-n-max", str(n_max),
        ]
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--placement", required=True)
    parser.add_argument("--unified-memory", action="store_true")
    parser.add_argument("--managed-microbatch", action="store_true")
    parser.add_argument("--gpu-memory-mib", type=int, default=0)
    args = parser.parse_args()
    for arg in launch_args(args.profile, args.placement, sys.stdin.read(),
                           unified_memory=args.unified_memory, gpu_memory_mib=args.gpu_memory_mib,
                           managed_microbatch=args.managed_microbatch):
        print(arg)


if __name__ == "__main__":
    main()
