"""Fetch the exact source revisions into a new runtime source directory."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def git(*args, timeout=None):
    return subprocess.check_output(["git", *map(str, args)], text=True, timeout=timeout,
                                   env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}).strip()


def runtime_root(destination, pins):
    for name, spec in pins.items():
        target = destination / name
        if not target.is_dir():
            continue
        head = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "--verify", "--quiet", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip()
        if head and head != spec["commit"]:
            revisions = {key: {"repository": value["repository"], "commit": value["commit"]}
                         for key, value in pins.items()}
            digest = hashlib.sha256(json.dumps(revisions, sort_keys=True).encode()).hexdigest()
            return destination.with_name(f"{destination.name}-{digest[:16]}")
    return destination


def fetch_one(destination, name, spec):
    target = destination / name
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
        git("-C", target, "fetch", "--quiet", "--depth=1", "origin", revision,
            timeout=60 if spec.get("optional") else None)
        git("-C", target, "checkout", "--quiet", "--detach", revision)
    if git("-C", target, "rev-parse", "HEAD") != revision:
        raise SystemExit(f"{target} failed revision verification")
    print(f"{name} {revision}")


def fetch(destination, pins):
    destination.mkdir(parents=True, exist_ok=True)
    for name, spec in pins.items():
        try:
            fetch_one(destination, name, spec)
        except (subprocess.SubprocessError, OSError, SystemExit) as error:
            if not spec.get("optional"):
                raise
            print(f"Optional source {name} unavailable ({type(error).__name__}); continuing installation.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--runtime-root", action="store_true")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "sources.lock.json"
    pins = {name: spec for name, spec in json.loads(manifest.read_text()).items()
            if "repository" in spec}
    if args.runtime_root:
        destination = runtime_root(args.destination, pins)
        with redirect_stdout(sys.stderr):
            fetch(destination, pins)
        print(destination.resolve())
    else:
        fetch(args.destination, pins)


if __name__ == "__main__":
    main()
