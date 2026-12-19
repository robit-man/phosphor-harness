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


def launch_args(profile, placement, help_text, *, unified_memory=False):
    """Return only advertised flags; fallback placements retain their existing args.

    The packaged Ornith model is a dense 9B backplane. Shorter draft lengths are
    a starting point for qualification, not the long-draft Qwen4 MoE profile.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown inference profile {profile!r}")
    if profile == "balanced" or unified_memory or placement not in GPU_PLACEMENTS:
        return []
    args = []
    if placement == "gpu" and supports(help_text, "--lazy-mode"):
        args += ["--lazy-mode", "off"]
    if supports(help_text, "--batch-size", "--ubatch-size"):
        # Keep the shared GPU's Talker and its compute buffers in mind.
        args += ["--batch-size", "2048", "--ubatch-size", "512"]
    if supports(help_text, "--metrics"):
        args += ["--metrics"]
    if profile == "accelerated" and supports(help_text, *NGRAM_FLAGS) and re.search(r"(?<![\w-])ngram-mod(?![\w-])", help_text):
        args += [
            "--spec-type", "ngram-mod",
            "--spec-ngram-mod-n-match", "24",
            "--spec-ngram-mod-n-min", "8",
            "--spec-ngram-mod-n-max", "24",
        ]
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--placement", required=True)
    parser.add_argument("--unified-memory", action="store_true")
    args = parser.parse_args()
    for arg in launch_args(args.profile, args.placement, sys.stdin.read(),
                           unified_memory=args.unified_memory):
        print(arg)


if __name__ == "__main__":
    main()
