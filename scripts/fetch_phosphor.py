"""Download the qualified Phosphor bundle and verify every model component."""
import argparse
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = "cudabenchmarktest/Phosphor"
REVISION = "3b83fc1271aac584988ec4a244e45beafb2eb933"
CHECKSUMS = Path(__file__).with_name("phosphor-weights.sha256")


def bundle_files():
    return {filename: expected for expected, filename in
            (line.split() for line in CHECKSUMS.read_text().splitlines())}


def file_digest(path):
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(directory, expected):
    for filename, digest in expected.items():
        if file_digest(directory / filename) != digest:
            raise SystemExit(f"Phosphor checksum mismatch: {directory / filename}")


def install(directory, expected):
    from huggingface_hub import HfApi, snapshot_download

    current = {name: file_digest(directory / name) for name in expected}
    changed = {name: digest for name, digest in expected.items() if current[name] != digest}
    if changed:
        directory.parent.mkdir(parents=True, exist_ok=True)
        files = HfApi().model_info(REPO, revision=REVISION, files_metadata=True, token=False).siblings
        sizes = {item.rfilename: item.size for item in files}
        if shutil.disk_usage(directory.parent).free < sum(sizes[name] for name in changed) + 1024 ** 3:
            raise SystemExit(f"Not enough disk space at {directory.parent} to download Phosphor")
        with TemporaryDirectory(dir=directory.parent, prefix=".phosphor-bundle-") as staging:
            staged = Path(staging)
            names = [*changed, "LICENSE.md", "NOTICE.md", "licenses/*"]
            snapshot_download(REPO, revision=REVISION, local_dir=staged, token=False, allow_patterns=names)
            verify(staged, changed)
            for name in changed:
                target = directory / name
                if current[name] is not None:
                    backup = directory / ".previous" / current[name] / name
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    if not backup.exists():
                        os.link(target.resolve(strict=True), backup)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged / name, target)
            for name in ("LICENSE.md", "NOTICE.md", "licenses"):
                target = directory / name
                if (staged / name).exists() and not target.exists():
                    os.replace(staged / name, target)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".verified").write_text(REVISION + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    expected = bundle_files()
    if args.verify_only:
        verify(args.directory, expected)
    else:
        install(args.directory, expected)
    print(f"Verified Phosphor weights at {args.directory}")


if __name__ == "__main__":
    main()
