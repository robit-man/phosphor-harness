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
REVISION = "45e9217a3ab4edb2a374dc669289712a533bd291"
SPEECH_BASE_REPO = "cudabenchmarktest/Phosphor-Prism"
SPEECH_BASE_REVISION = "29c80fd61a7de2a3eb5a4b81c2295829eaad2335"
SPEECH_BASE_PREFIX = "speech/base/"
CHECKSUMS = Path(__file__).with_name("phosphor-weights.sha256")
MANAGED = ".hub-components.json"
RESTART_PENDING = ".restart-pending"
PRISM_RESTART_PENDING = ".prism-restart-pending"
VOICE_COMPONENTS = "voice-components"
GRAFT = "duplex-graft.json"
PUBLIC_SPEECH = "speech/public-speech"
PUBLIC_SPEECH_MODELS = ("address", "check", "delivery", "quotation")
PUBLIC_SPEECH_FILES = tuple(f"{PUBLIC_SPEECH}/{model}/{name}" for model in PUBLIC_SPEECH_MODELS
                            for name in ("addressee.json", "model.onnx", "tokenizer.json"))
PRISM_PREFIX = VOICE_COMPONENTS + "/Phosphor-Prism/"
GRAFT_PATHS = {
    REPO: ("backplane/mmproj-bf16.gguf",),
    SPEECH_BASE_REPO: ("connector/bridge.safetensors", "connector/bridge_config.json",
                       "adapters/duplex-attention.safetensors", "profile.json"),
}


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


def component(repo, revision, filename, siblings):
    item = siblings.get(filename)
    if item is None or type(item.size) is not int or item.size <= 0:
        raise ValueError(f"Missing Hub metadata for {repo}/{filename}.")
    algorithm, digest = ("sha256", item.lfs.sha256) if item.lfs else ("git", item.blob_id)
    length = 64 if algorithm == "sha256" else 40
    if not isinstance(digest, str) or not re.fullmatch(rf"[0-9a-f]{{{length}}}", digest):
        raise ValueError(f"Invalid Hub digest for {repo}/{filename}.")
    return {"repo": repo, "revision": revision, "filename": filename, "size": item.size,
            "algorithm": algorithm, "digest": digest}


def speech_file(name):
    return (isinstance(name, str) and name.startswith("speech/")
            and all(part not in {".", ".."} and re.fullmatch(r"[\w.-]+", part, flags=re.ASCII)
                    for part in name.split("/"))
            and name.endswith((".json", ".safetensors")))


def published_checkpoints(repo, revision, siblings):
    from huggingface_hub import hf_hub_download

    if "manifest.json" not in siblings:
        return {}
    info = component(repo, revision, "manifest.json", siblings)
    if info["size"] > 1024 * 1024:
        raise ValueError(f"Phosphor voice manifest is too large: {repo}.")
    path = Path(hf_hub_download(repo, "manifest.json", revision=revision, token=False))
    if path.stat().st_size != info["size"] or file_digest(path, info["algorithm"]) != info["digest"]:
        raise ValueError(f"Phosphor voice manifest checksum mismatch: {repo}.")
    manifest = json.loads(path.read_bytes())
    files = manifest.get("weights", manifest.get("files", {}))
    names = set()
    for entry in manifest.get("voice_components", {}).values():
        name = entry["path"]
        if not speech_file(name):
            raise ValueError(f"Unexpected Phosphor voice component path: {name}")
        if files.get(name, {}).get("sha256") != entry["sha256"]:
            raise ValueError(f"Phosphor voice component inventory disagrees for {repo}/{name}.")
        names.add(name)
        if name == f"{PUBLIC_SPEECH}/address/addressee.json":
            if not set(PUBLIC_SPEECH_FILES) <= files.keys():
                raise ValueError(f"Incomplete public speech bundle: {repo}")
            names.update(PUBLIC_SPEECH_FILES)
        if name.startswith("speech/checkpoints/") and name.endswith("/checkpoint.json"):
            prefix = name.removesuffix("checkpoint.json")
            names.update(other for other in files if other.startswith(prefix) and speech_file(other))
    result = {}
    graft = manifest.get("duplex_graft")
    if graft is not None:
        if graft["path"] != GRAFT or graft["sha256"] != files[GRAFT]["sha256"]:
            raise ValueError(f"Phosphor duplex descriptor mismatch: {repo}")
        names.update((GRAFT, *GRAFT_PATHS[repo]))
    for name in sorted(names):
        item = component(repo, revision, name, siblings)
        digest = files[name]["sha256"]
        size = files[name].get("size_bytes", files[name].get("size"))
        if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or size != item["size"] or (item["algorithm"] == "sha256" and digest != item["digest"])):
            raise ValueError(f"Invalid Phosphor voice inventory for {repo}/{name}.")
        result[name] = {**item, "manifest_sha256": digest}
    return result


def catalog(expected):
    """Resolve the live runtime paths and cache voice updates from both repositories."""
    from huggingface_hub import HfApi

    api = HfApi(endpoint="https://huggingface.co")
    result = {}
    for repo, base in ((REPO, False), (SPEECH_BASE_REPO, True)):
        info = api.model_info(repo, revision="main", files_metadata=True, token=False, timeout=20)
        revision = info.sha
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Could not resolve the immutable revision for {repo}.")
        siblings = {item.rfilename: item for item in info.siblings}
        for name in expected:
            if name.startswith(SPEECH_BASE_PREFIX) == base:
                result[name] = component(repo, revision, name, siblings)
        if "manifest.json" not in siblings:
            continue
        namespace = f"{VOICE_COMPONENTS}/{repo.rsplit('/', 1)[1]}"
        cached = {name: component(repo, revision, name, siblings)
                  for name in expected if speech_file(name) and name in siblings}
        cached.update(published_checkpoints(repo, revision, siblings))
        for name, item in cached.items():
            if not base and (name == GRAFT or name in GRAFT_PATHS[repo]):
                result[name] = item
            else:
                result[f"{namespace}/{name}"] = item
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
    directory.mkdir(parents=True, exist_ok=True)
    if size and shutil.disk_usage(directory).free < size + 1024 ** 3:
        raise ValueError(f"Not enough disk space at {directory} to download Phosphor.")
    with TemporaryDirectory(dir=directory, prefix=".phosphor-bundle-") as folder:
        yield Path(folder)


def replace_components(directory, staging, names, *, remember_restart=False, remember_prism_restart=False):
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
    if remember_prism_restart:
        write_state(directory / PRISM_RESTART_PENDING, True)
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
    changed, sources = [], {}
    for name, item in published.items():
        path = directory / name
        if (saved_digest(path, item, previous.get(name)) != item["digest"]
                or (item.get("manifest_sha256") and item["algorithm"] != "sha256"
                    and file_digest(path) != item["manifest_sha256"])):
            changed.append(name)
        else:
            sources.setdefault(content_id(item), path)
    if changed:
        groups = {}
        needed = {}
        for name in changed:
            item = published[name]
            identity = content_id(item)
            if identity not in sources and identity not in needed:
                needed[identity] = item
                groups.setdefault((item["repo"], item["revision"]), []).append((name, item))
        with staged_weights(directory, sum(item["size"] for item in needed.values())) as staging:
            for index, ((repo, revision), entries) in enumerate(groups.items()):
                scratch = staging / ".sources" / str(index)
                names = [item.get("filename", name) for name, item in entries]
                snapshot_download(repo, revision=revision, local_dir=scratch, token=False, allow_patterns=names)
                for (name, item), filename in zip(entries, names, strict=True):
                    path = scratch / filename
                    if (not path.is_file() or path.stat().st_size != item["size"]
                            or file_digest(path, item["algorithm"]) != item["digest"]):
                        raise ValueError(f"Phosphor checksum mismatch: {name}")
                    sources[content_id(item)] = path
            for name in changed:
                item = published[name]
                path = staging / name
                source = sources[content_id(item)]
                if (item.get("manifest_sha256") and item["algorithm"] != "sha256"
                        and file_digest(source) != item["manifest_sha256"]):
                    raise ValueError(f"Phosphor checksum mismatch: {name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                os.link(source.resolve(strict=True), path)
            prism_prefix = PRISM_PREFIX + "speech/"
            prism_graft = {PRISM_PREFIX + path for path in (GRAFT, *GRAFT_PATHS[SPEECH_BASE_REPO])}
            prism_changed = any(name.startswith(prism_prefix) and
                                not name.startswith(prism_prefix + "checkpoints/") for name in changed)
            replace_components(directory, staging, changed,
                               remember_restart=any(name in expected or name == GRAFT
                                                    or name.startswith(f"{VOICE_COMPONENTS}/Phosphor/{PUBLIC_SPEECH}/")
                                                    for name in changed),
                               remember_prism_restart=prism_changed or bool(prism_graft.intersection(changed)))
    write_state(directory / MANAGED, {
        name: {**item, "fingerprint": fingerprint(directory / name)} for name, item in published.items()
    })
    return changed


def content_id(item):
    return item["algorithm"], item["digest"], item["size"]


def ensure(directory, expected):
    # Package upgrades reuse verified Hub components instead of rolling them back to the bundled pins.
    state = read_state(directory)
    if not state:
        install(directory, expected)
        refresh(directory, expected)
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


def managed_graft(directory, repo):
    """Load only a complete, verified graft bound to the same Hub revision."""
    state = read_state(directory)
    prefix = PRISM_PREFIX if repo == SPEECH_BASE_REPO else ""
    key = prefix + GRAFT
    if key not in state:
        return None
    info = state[key]
    revision = info["revision"]
    root = directory / prefix
    for name in (GRAFT, *GRAFT_PATHS[repo]):
        item = state[prefix + name]
        if (item["repo"] != repo or item["revision"] != revision or item["filename"] != name
                or saved_digest(root / name, item, item) != item["digest"]
                or (item["algorithm"] == "sha256" and item["digest"] != item["manifest_sha256"])
                or (item["algorithm"] != "sha256" and file_digest(root / name) != item["manifest_sha256"])):
            raise ValueError(f"Invalid managed duplex component: {name}")
    graft = json.loads((root / GRAFT).read_text())
    if (graft["schema"] != "phosphor.duplex-graft.v1" or graft["model"] != repo.rsplit("/", 1)[1]
            or graft["files"] != {name: state[prefix + name]["manifest_sha256"] for name in GRAFT_PATHS[repo]}):
        raise ValueError("Duplex descriptor does not bind its managed files")
    if repo == REPO:
        trunk = state["backplane/model-q4_k_m.gguf"]
        if (trunk["revision"] != revision or trunk["digest"] != graft["trunk_sha256"]
                or saved_digest(root / trunk["filename"], trunk, trunk) != trunk["digest"]):
            raise ValueError("Phosphor graft requires its matching 9B trunk")
    return graft


def managed_public_speech(directory, repo):
    """Resolve the complete speech readouts from one verified model revision."""
    state = read_state(directory)
    prefix = f"{VOICE_COMPONENTS}/{repo.rsplit('/', 1)[1]}/"
    names = [prefix + name for name in PUBLIC_SPEECH_FILES]
    if not any(name in state for name in names):
        return None
    revisions = set()
    for name in names:
        item = state.get(name, {})
        path = directory / name
        if (item.get("repo") != repo or item.get("filename") != name.removeprefix(prefix)
                or not item.get("revision") or not item.get("manifest_sha256")
                or saved_digest(path, item, item) != item.get("digest")
                or file_digest(path) != item["manifest_sha256"]):
            raise ValueError(f"Invalid managed public speech component: {name}")
        revisions.add(item["revision"])
    if len(revisions) != 1:
        raise ValueError("Public speech readouts must share one Hub revision")
    return directory / prefix / PUBLIC_SPEECH


def verify_prism_speech(directory, expected):
    """Resolve the verified active Prism voice replica for a managed local backend."""
    state = read_state(directory)
    prefix = VOICE_COMPONENTS + "/Phosphor-Prism/"
    names = [prefix + name for name in expected if speech_file(name)]
    revisions = set()
    for name in names:
        item = state.get(name)
        path = directory / name
        if (not isinstance(item, dict) or item.get("repo") != SPEECH_BASE_REPO
                or item.get("algorithm") not in {"git", "sha256"}
                or not isinstance(item.get("revision"), str)
                or not re.fullmatch(r"[0-9a-f]{40}", item["revision"])
                or not path.is_file() or path.stat().st_size != item.get("size")
                or file_digest(path, item["algorithm"]) != item.get("digest")):
            raise ValueError(f"Missing or invalid managed Prism speech component: {name}")
        if item.get("manifest_sha256") and file_digest(path) != item["manifest_sha256"]:
            raise ValueError(f"Managed Prism speech manifest mismatch: {name}")
        revisions.add(item["revision"])
    if len(revisions) != 1:
        raise ValueError("Managed Prism speech components do not share one Hub revision")
    return directory / VOICE_COMPONENTS / "Phosphor-Prism" / "speech"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--refresh", action="store_true")
    mode.add_argument("--verify-prism-speech", action="store_true")
    mode.add_argument("--native-graft", choices=("phosphor", "prism"))
    mode.add_argument("--public-speech", choices=("phosphor", "prism"))
    args = parser.parse_args()
    expected = bundle_files()
    if args.public_speech:
        root = managed_public_speech(args.directory, REPO if args.public_speech == "phosphor" else SPEECH_BASE_REPO)
        if root is not None:
            print(root)
        return
    if args.native_graft:
        graft = managed_graft(args.directory, REPO if args.native_graft == "phosphor" else SPEECH_BASE_REPO)
        print("native" if graft else "legacy")
        return
    if args.verify_prism_speech:
        print(verify_prism_speech(args.directory, expected))
        return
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
