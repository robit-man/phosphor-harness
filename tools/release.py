"""Publish one tested Git commit and verify the exact package offered to devices."""

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "https://registry.npmjs.org"
PACKAGE = "phosphor-harness"
GITHUB = "https://codeload.github.com/robit-man/phosphor-harness/tar.gz"


def run(*args, cwd=ROOT, capture=False, env=None):
    result = subprocess.run(args, cwd=cwd, check=True, capture_output=capture, env=env)
    return result.stdout if capture else None


def git(*args):
    return run("git", *args, capture=True).decode().strip()


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def public_file(url, expected=None):
    # npm can advertise a version before a CDN edge has its tarball.
    deadline = time.monotonic() + 420
    while True:
        try:
            with urlopen(f"{url}?verify={time.time_ns()}", timeout=25) as response:
                data = response.read()
            if expected is None or data == expected:
                return data
        except HTTPError as error:
            if error.code != 404:
                raise
        if time.monotonic() >= deadline:
            raise SystemExit(f"Could not verify {url}")
        time.sleep(10)


def contents(data):
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return {item.name.split("/", 1)[1]: archive.extractfile(item).read()
                for item in archive if item.isfile()}


def check_source(files, commit):
    source = contents(public_file(f"{GITHUB}/{commit}"))
    for path, value in files.items():
        require(source.get(path) == value, f"GitHub source mismatch for {path}")
    print(f"Verified {len(files)} files against {commit}", flush=True)


def npm(*args):
    return run("npm", "--registry", REGISTRY, *args)


def release():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--promote", action="store_true", help="Promote a verified candidate to latest")
    args = parser.parse_args()
    require(not git("status", "--porcelain"), "Commit the release before publishing.")
    commit = git("rev-parse", "HEAD")
    version = json.loads((ROOT / "package.json").read_text())["version"]
    ref = f"{PACKAGE}@{version}"
    tag = f"v{version}"
    tarball = f"{REGISTRY}/{PACKAGE}/-/{PACKAGE}-{version}.tgz"
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        if args.promote:
            require(git("ls-remote", "origin", f"refs/tags/{tag}").split()[:1] == [commit],
                    "The release tag must point to this commit.")
            data = public_file(tarball)
        else:
            # Run tests and pack the clean committed tree, with all generated
            # files outside the checkout used to determine the release identity.
            source = directory / "source"
            source.mkdir()
            with tarfile.open(fileobj=io.BytesIO(run("git", "archive", commit, capture=True))) as archive:
                archive.extractall(source, filter="data")
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join([str(source), env.get("PYTHONPATH", "")])
            run(sys.executable, "-m", "pytest", "-q", "--tb=short", "tests", cwd=source, env=env)
            run("bash", "-n", "quickstart.sh", cwd=source)
            run("npm", "pack", "--ignore-scripts", "--pack-destination", temp, cwd=source)
            path = directory / f"{PACKAGE}-{version}.tgz"
            data = path.read_bytes()
            require(git("rev-parse", "HEAD") == commit, "Source changed during release.")
            git("push", "--atomic", "origin", f"{commit}:refs/heads/main", f"{commit}:refs/tags/{tag}")
            require(git("ls-remote", "origin", "refs/heads/main").split()[:1] == [commit],
                    "GitHub main changed during release.")
        files = contents(data)
        manifest = json.loads(files["package.json"])
        require(manifest["name"] == PACKAGE and manifest["version"] == version, "Archive identity mismatch.")
        check_source(files, commit)
        if not args.promote:
            npm("publish", str(path), "--ignore-scripts", "--access", "public", "--tag", "duplex")
        public_file(tarball, data)
        integrity = "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()
        metadata = json.loads(public_file(f"{REGISTRY}/{PACKAGE}/{version}"))
        require(metadata["dist"]["integrity"] == integrity, "The registry advertised a different archive.")
        print(f"{ref} {hashlib.sha256(data).hexdigest()} {commit}", flush=True)
        if args.promote:
            require(git("ls-remote", "origin", "refs/heads/main").split()[:1] == [commit],
                    "GitHub main changed since the candidate was built.")
            latest = json.loads(public_file(f"{REGISTRY}/{PACKAGE}/latest"))
            require(tuple(map(int, version.split("."))) > tuple(map(int, latest["version"].split("."))),
                    "The candidate must be newer than latest.")
            npm("dist-tag", "add", ref, "latest")
            print(f"Promoted {ref} to latest", flush=True)


if __name__ == "__main__":
    release()
