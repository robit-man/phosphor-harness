"""Download the pinned Ornith backplane and original Sophon speech weights."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


def verify(path, expected):
    if path.stat().st_size != expected["size"]:
        raise ValueError(f"{path}: unexpected size")
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"{path}: SHA-256 verification failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    pins = json.loads((Path(__file__).resolve().parents[1] / "sources.lock.json").read_text())
    for component in ("ornith_weights", "sophon_speech"):
        spec = pins[component]
        dest = args.destination / component
        for filename, expected in spec["files"].items():
            path = dest / filename
            if not args.verify_only and not path.exists():
                hf_hub_download(spec["hub_repository"], filename, revision=spec["revision"], local_dir=dest)
            verify(path, expected)
            print(f"{expected['sha256']}  {path}", flush=True)


if __name__ == "__main__":
    main()
