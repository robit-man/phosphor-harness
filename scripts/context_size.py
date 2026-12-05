#!/usr/bin/env python3
"""Select a qualified Phosphor context budget before loading the Orin models."""

import argparse
from pathlib import Path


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    args = parser.parse_args()
    print(select_orin_context(read_available_kib(args.meminfo)))
