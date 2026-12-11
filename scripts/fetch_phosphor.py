"""Download the qualified Phosphor bundle and verify every model component."""
import argparse
import hashlib
import json
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

REPO = "cudabenchmarktest/Phosphor"
REVISION = "3b83fc1271aac584988ec4a244e45beafb2eb933"
SPEECH_BASE_REPO = "cudabenchmarktest/Phosphor-Prism"
SPEECH_BASE_REVISION = "6d07a915a5b10dd955482f0af9346ae649b0f1f1"
SPEECH_BASE_PREFIX = "speech/base/"
CHECKSUMS = Path(__file__).with_name("phosphor-weights.sha256")
MANAGED = ".hub-components.json"
RESTART_PENDING = ".restart-pending"


def bundle_files():
    return {filename: expected for expected, filename in
            (line.split() for line in CHECKSUMS.read_text().splitlines())}


def file_digest(path, algorithm="sha256"):
    if not path.is_file():
        return None
    digest = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1(usedforsecurity=False)
    with path.open("rb") as handle:
        if algorithm == "git":
            digest.update(f"blob {os.fstat(handle.fileno()).st_size}\0".encode("ascii"))
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(directory, expected):
    for filename, digest in expected.items():
        if file_digest(directory / filename) != digest:
            raise SystemExit(f"Phosphor checksum mismatch: {directory / filename}")


def write_state(path, data):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def read_state(directory):
    try:
        state = json.loads((directory / MANAGED).read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def fingerprint(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def catalog(expected):
    """Select only the components this release loads and resolve both Hub heads."""
    from huggingface_hub import HfApi

    api = HfApi(endpoint="https://huggingface.co")
    result = {}
    for repo, base in ((REPO, False), (SPEECH_BASE_REPO, True)):
        names = [name for name in expected if name.startswith(SPEECH_BASE_PREFIX) == base]
        if not names:
            continue
        info = api.model_info(repo, revision="main", files_metadata=True, token=False, timeout=20)
        revision = info.sha
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Could not resolve the immutable revision for {repo}.")
        siblings = {item.rfilename: item for item in info.siblings}
        for name in names:
            item = siblings.get(name)
            if item is None or type(item.size) is not int or item.size <= 0:
                raise ValueError(f"Missing Hub metadata for {repo}/{name}.")
            if item.lfs:
                algorithm, digest = "sha256", item.lfs.sha256
            else:
                algorithm, digest = "git", item.blob_id
            length = 64 if algorithm == "sha256" else 40
            if not isinstance(digest, str) or not re.fullmatch(rf"[0-9a-f]{{{length}}}", digest):
                raise ValueError(f"Invalid Hub digest for {repo}/{name}.")
            result[name] = {"repo": repo, "revision": revision, "size": item.size,
                            "algorithm": algorithm, "digest": digest}
    return result


def saved_digest(path, item, previous):
    if fingerprint(path) is None:
        return None
    if (isinstance(previous, dict) and previous.get("fingerprint") == fingerprint(path)
            and previous.get("algorithm") == item["algorithm"]):
        digest = previous.get("digest")
        if isinstance(digest, str):
            return digest
    return file_digest(path, item["algorithm"])


@contextmanager
def staged_weights(directory, size):
    directory.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(directory.parent).free < size + 1024 ** 3:
        raise ValueError(f"Not enough disk space at {directory.parent} to download Phosphor.")
    with TemporaryDirectory(dir=directory.parent, prefix=".phosphor-bundle-") as folder:
        yield Path(folder)


def replace_components(directory, staging, names, *, remember_restart=False):
    backups = {}
    for name in names:
        target = directory / name
        previous = file_digest(target)
        if previous is not None:
            backup = directory / ".previous" / previous / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                os.link(target.resolve(strict=True), backup)
            backups[name] = backup
        target.parent.mkdir(parents=True, exist_ok=True)
    if remember_restart:
        write_state(directory / RESTART_PENDING, True)
    replaced = []
    try:
        for name in names:
            os.replace(staging / name, directory / name)
            replaced.append(name)
    except OSError:
        for name in reversed(replaced):
            target = directory / name
            if name in backups:
                restore = staging / name
                os.link(backups[name], restore)
                os.replace(restore, target)
            else:
                target.unlink(missing_ok=True)
        raise


def refresh(directory, expected):
    """Refresh changed managed files while retaining a working bundle on fetch failure."""
    from huggingface_hub import snapshot_download

    published = catalog(expected)
    previous = read_state(directory)
    changed = [name for name, item in published.items()
               if saved_digest(directory / name, item, previous.get(name)) != item["digest"]]
    if changed:
        groups = {}
        for name in changed:
            item = published[name]
            groups.setdefault((item["repo"], item["revision"]), []).append(name)
        with staged_weights(directory, sum(published[name]["size"] for name in changed)) as staging:
            for (repo, revision), names in groups.items():
                snapshot_download(repo, revision=revision, local_dir=staging, token=False, allow_patterns=names)
            for name in changed:
                item = published[name]
                path = staging / name
                if (not path.is_file() or path.stat().st_size != item["size"]
                        or file_digest(path, item["algorithm"]) != item["digest"]):
                    raise ValueError(f"Phosphor checksum mismatch: {name}")
            replace_components(directory, staging, changed, remember_restart=True)
    write_state(directory / MANAGED, {
        name: {**item, "fingerprint": fingerprint(directory / name)} for name, item in published.items()
    })
    return changed


def ensure(directory, expected):
    # Package upgrades reuse verified Hub components instead of rolling them back to the bundled pins.
    state = read_state(directory)
    if not state:
        install(directory, expected)
    elif not all(
        isinstance(item := state.get(name), dict)
        and item.get("algorithm") in {"git", "sha256"}
        and isinstance(item.get("digest"), str)
        and saved_digest(directory / name, item, item) == item["digest"]
        for name in expected
    ):
        refresh(directory, expected)


def install(directory, expected):
    from huggingface_hub import HfApi, snapshot_download

    current = {name: file_digest(directory / name) for name in expected}
    changed = {name: digest for name, digest in expected.items() if current[name] != digest}
    if changed:
        directory.parent.mkdir(parents=True, exist_ok=True)
        sources = (
            (REPO, REVISION, [name for name in changed if not name.startswith(SPEECH_BASE_PREFIX)]),
            (SPEECH_BASE_REPO, SPEECH_BASE_REVISION, [name for name in changed if name.startswith(SPEECH_BASE_PREFIX)]),
        )
        api = HfApi()
        downloads = []
        required_bytes = 0
        for repo, revision, names in sources:
            if not names:
                continue
            files = api.model_info(repo, revision=revision, files_metadata=True, token=False).siblings
            sizes = {item.rfilename: item.size for item in files}
            required_bytes += sum(sizes[name] for name in names)
            if repo == REPO:
                names += ["LICENSE.md", "NOTICE.md", "licenses/*"]
            downloads.append((repo, revision, names))
        with staged_weights(directory, required_bytes) as staged:
            for repo, revision, names in downloads:
                snapshot_download(repo, revision=revision, local_dir=staged, token=False, allow_patterns=names)
            verify(staged, changed)
            replace_components(directory, staged, changed)
            for name in ("LICENSE.md", "NOTICE.md", "licenses"):
                target = directory / name
                if (staged / name).exists() and not target.exists():
                    os.replace(staged / name, target)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".verified").write_text(REVISION + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    expected = bundle_files()
    if args.verify_only:
        verify(args.directory, expected)
    elif args.refresh:
        changed = refresh(args.directory, expected)
        print(f"Updated {', '.join(changed)}." if changed else "Phosphor weights are current.")
        return
    else:
        ensure(args.directory, expected)
    print(f"Verified Phosphor weights at {args.directory}")


if __name__ == "__main__":
    main()
