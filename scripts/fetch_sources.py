"""Fetch the exact source revisions into a new runtime source directory."""

import argparse
import json
from pathlib import Path
import subprocess


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pins = json.loads((Path(__file__).resolve().parents[1] / "sources.lock.json").read_text())
    args.destination.mkdir(parents=True, exist_ok=True)
    for name, spec in pins.items():
        if "repository" not in spec:
            continue
        target = args.destination / name
        revision = spec["commit"]
        if not target.exists():
            target.mkdir()
            git("-C", target, "init", "--quiet")
            git("-C", target, "remote", "add", "origin", spec["repository"])
        try:
            head = git("-C", target, "rev-parse", "--verify", "--quiet", "HEAD")
        except subprocess.CalledProcessError:
            head = ""
        if head != revision:
            if head or git("-C", target, "status", "--porcelain"):
                raise SystemExit(f"{target} already contains work at a different revision")
            if git("-C", target, "remote", "get-url", "origin") != spec["repository"]:
                raise SystemExit(f"{target} has an unexpected upstream")
            git("-C", target, "fetch", "--quiet", "--depth=1", "origin", revision)
            git("-C", target, "checkout", "--quiet", "--detach", revision)
        if git("-C", target, "rev-parse", "HEAD") != revision:
            raise SystemExit(f"{target} failed revision verification")
        print(f"{name} {revision}")


if __name__ == "__main__":
    main()
