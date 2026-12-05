"""Download the qualified Phosphor bundle and verify every model component."""
import argparse
import hashlib
import shutil
from pathlib import Path

REPO = "cudabenchmarktest/Phosphor"
REVISION = "4ed4e90776be8785ee3faa92d9dc80f62ddee2e0"
CHECKSUMS = Path(__file__).with_name("phosphor-weights.sha256")


def verify(directory):
    for line in CHECKSUMS.read_text().splitlines():
        expected, filename = line.split()
        digest = hashlib.sha256()
        with (directory / filename).open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise SystemExit(f"Phosphor checksum mismatch: {directory / filename}")
    print(f"Verified Phosphor weights at {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        from huggingface_hub import HfApi, snapshot_download

        if not args.directory.exists() or not (args.directory / ".verified").is_file():
            names = [line.split()[1] for line in CHECKSUMS.read_text().splitlines()]
            files = HfApi().model_info(REPO, revision=REVISION, files_metadata=True, token=False).siblings
            missing = sum(item.size for item in files
                          if item.rfilename in names and not (args.directory / item.rfilename).exists())
            if shutil.disk_usage(args.directory.parent).free < missing + 1024 ** 3:
                raise SystemExit(f"Not enough disk space at {args.directory.parent} to download Phosphor")
            snapshot_download(REPO, revision=REVISION, local_dir=args.directory, token=False,
                              allow_patterns=names + ["LICENSE.md", "NOTICE.md", "licenses/*"])
            verify(args.directory)
            (args.directory / ".verified").touch()
        else:
            verify(args.directory)
        return
    verify(args.directory)


if __name__ == "__main__":
    main()
