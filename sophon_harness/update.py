"""Install newer Phosphor Harness releases from the public npm registry."""

import base64
import fcntl
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import time
from tempfile import TemporaryDirectory
from uuid import uuid4
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import urlopen

if __package__:
    from .control import read_json
    from .runtime_observatory import publish_runtime_event
else:
    from control import read_json
    from runtime_observatory import publish_runtime_event

REGISTRY = "registry.npmjs.org"
PACKAGE = "phosphor-harness"
MAX_PACKAGE_BYTES = 16 * 1024 * 1024
SERVICE = "phosphor.service"


def fetch(url, limit):
    with urlopen(url, timeout=30) as response:
        final = urlsplit(response.geturl())
        if final.scheme != "https" or final.netloc != REGISTRY:
            raise ValueError("Unexpected npm download host.")
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("The npm response exceeds its size limit.")
    return data


def fetch_tarball(url):
    """Retry a newly advertised tarball through a fresh CDN cache key."""
    for delay in (0, 2, 6):
        target = url
        if delay:
            time.sleep(delay)
            target = f"{url}?phosphor-retry={time.time_ns()}"
        try:
            return fetch(target, MAX_PACKAGE_BYTES)
        except HTTPError as error:
            if error.code != 404:
                raise
            if delay == 0:
                print("npm returned HTTP 404 for the new tarball. Retrying with a fresh URL.", flush=True)
    return None


def version_key(version):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError(f"Expected a stable Phosphor version, got {version!r}.")
    return tuple(map(int, version.split(".")))


def unpack_package(data, folder):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        size = 0
        seen = set()
        for member in archive:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or not path.parts or path.parts[0] != "package"
                    or ".." in path.parts or path in seen):
                raise ValueError("Unexpected path in the npm package.")
            seen.add(path)
            destination = folder.joinpath(*path.parts)
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            size += member.size
            if not member.isfile() or size > MAX_PACKAGE_BYTES or len(seen) > 1024:
                raise ValueError("Unexpected file or size in the npm package.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.extractfile(member).read())
    return folder / "package"


def setup_running(root):
    """Report whether another installer or update holds the setup lock."""
    lock = root / "setup.lock"
    if not lock.exists():
        return False
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
    return False


def service_active():
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", SERVICE], check=False).returncode == 0


def refresh_weights(root, current):
    helper = root / "current/scripts/fetch_phosphor.py"
    args = current["args"]
    directory = root / "weights"
    if not helper.is_file():
        return
    if "--weights" in args and Path(args[args.index("--weights") + 1]).resolve() != directory.resolve():
        return
    tools_python = args[args.index("--tools-python") + 1] if "--tools-python" in args else root / "tools/bin/python"
    with (root / "setup.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another Phosphor setup is running. Weights will be checked at the next update.", flush=True)
            return
        subprocess.run([str(tools_python), str(helper), str(directory), "--refresh"], check=True)
        prism_pending = directory / ".prism-restart-pending"
        if prism_pending.exists():
            managed = root / "state/managed-prism-backend.json"
            if managed.is_file():
                config = read_json(managed)
                unit = config.get("service")
                if not isinstance(unit, str) or not re.fullmatch(r"phosphor-prism(?:-[a-z0-9-]+)?\.service", unit):
                    raise ValueError("Invalid locally managed Prism backend service.")
                if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], check=False).returncode == 0:
                    subprocess.run(["systemctl", "--user", "reset-failed", unit], check=True)
                    subprocess.run(["systemctl", "--user", "try-restart", unit], check=True)
            prism_pending.unlink()
        pending = directory / ".restart-pending"
        if pending.exists():
            if service_active():
                (root / "state/voice.ready").unlink(missing_ok=True)
                subprocess.run(["systemctl", "--user", "reset-failed", SERVICE], check=True)
                subprocess.run(["systemctl", "--user", "try-restart", SERVICE], check=True)
            pending.unlink()


def update_harness(root, current):
    metadata = json.loads(fetch(f"https://{REGISTRY}/{PACKAGE}/latest", 256 * 1024))
    version = metadata["version"]
    if metadata["name"] != PACKAGE:
        raise ValueError("Unexpected package name in the npm release.")
    if version_key(version) <= version_key(current["version"]):
        print(f"Phosphor {current['version']} is current.", flush=True)
        return False
    dist = metadata["dist"]
    expected_url = f"https://{REGISTRY}/{PACKAGE}/-/{PACKAGE}-{version}.tgz"
    if dist["tarball"] != expected_url:
        raise ValueError("Unexpected npm tarball URL.")
    data = fetch_tarball(expected_url)
    if data is None:
        print(f"Phosphor {version} is still unavailable from npm. Retrying at the next update check.", flush=True)
        return False
    integrity = "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode("ascii")
    if integrity != dist["integrity"]:
        raise ValueError("The downloaded npm package failed its integrity check.")
    with TemporaryDirectory(prefix="phosphor-update-", dir=root) as directory:
        package = unpack_package(data, Path(directory))
        manifest = read_json(package / "package.json")
        if manifest["name"] != PACKAGE or manifest["version"] != version:
            raise ValueError("The downloaded package does not match the npm release.")
        if setup_running(root):
            print(f"Another Phosphor setup is running; {version} will install at the next check.", flush=True)
            return False
        was_active = service_active()
        print(f"Updating Phosphor from {current['version']} to {version}.", flush=True)
        subprocess.run(
            ["bash", str(package / "quickstart.sh"), *current["args"],
             "--manual", "--root", str(root), "--update-install"],
            check=True,
        )
        if was_active and not service_active():
            print("Restarting the Phosphor voice service, which was running before the update.", flush=True)
            subprocess.run(["systemctl", "--user", "reset-failed", SERVICE], check=True)
            subprocess.run(["systemctl", "--user", "start", "--no-block", SERVICE], check=True)
    return True


def update(root):
    current = read_json(root / "installed.json")
    started = time.monotonic()
    activity_id = uuid4().hex
    def event(name, **fields):
        publish_runtime_event(root, {"event": name, "activity_id": activity_id, **fields})

    event("update_check_started", phase="start", version=current.get("version"))
    status = "error"
    error_type = None
    try:
        try:
            updated = update_harness(root, current)
        except OSError:
            refresh_weights(root, current)
            raise
        refresh_weights(root, read_json(root / "installed.json") if updated else current)
        status = "updated" if updated else "checked"
    except Exception as error:
        error_type = type(error).__name__
        raise
    finally:
        event("update_check_finished", phase="end", status=status, error_type=error_type,
              elapsed_s=time.monotonic()-started)


if __name__ == "__main__":
    try:
        update(Path(sys.argv[1]))
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.CalledProcessError) as error:
        sys.exit(f"Phosphor update failed: {error}")
