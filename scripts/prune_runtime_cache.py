"""Bound reproducible installer snapshots while retaining active and recent rollback data."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import shutil


SOURCE_NAME = re.compile(r"sources-[0-9a-f]{16}")
RELEASE_NAME = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")


def service_paths(root):
    result = []
    for configuration in root.glob("service.env*"):
        if not configuration.is_file():
            continue
        try:
            for line in configuration.read_text().splitlines():
                _, separator, value = line.partition("=")
                if separator and value:
                    parts = shlex.split(value)
                    if len(parts) == 1 and parts[0].startswith(str(root) + "/"):
                        result.append(Path(parts[0]).resolve())
        except (OSError, ValueError):
            continue
    for path in root.iterdir():
        if path.is_symlink():
            result.append(path.resolve())
    return result


def running_paths(root):
    """Never retire source or release data referenced by a resident local process."""
    prefix = os.fsencode(str(root) + "/")
    pattern = re.compile(re.escape(prefix) + rb"(?:sources-[0-9a-f]{16}|releases/[0-9]+\.[0-9]+\.[0-9]+)(?=/|\x00|:|\s|$)")
    paths = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            for name in ("cmdline", "environ", "maps"):
                try:
                    paths.extend(Path(os.fsdecode(match.group())) for match in pattern.finditer((proc / name).read_bytes()))
                except OSError:
                    pass
            for name in ("cwd", "exe"):
                try:
                    paths.append((proc / name).resolve())
                except OSError:
                    pass
        except OSError:
            continue
    return paths


def prune(root, process_paths=None):
    root = root.resolve(strict=True)
    references = service_paths(root) + (running_paths(root) if process_paths is None else list(process_paths))
    before = shutil.disk_usage(root).free
    retired = []

    def in_use(candidate):
        return any(path == candidate or path.is_relative_to(candidate) for path in references)

    sources = sorted((path for path in root.iterdir() if SOURCE_NAME.fullmatch(path.name)
                      and path.is_dir() and not path.is_symlink()), key=lambda path: path.stat().st_mtime, reverse=True)
    releases_root = root / "releases"
    releases = sorted((path for path in releases_root.iterdir() if RELEASE_NAME.fullmatch(path.name)
                       and path.is_dir() and not path.is_symlink()),
                      key=lambda path: tuple(map(int, path.name.split("."))), reverse=True) if releases_root.is_dir() else []
    for candidate in (*sources[3:], *releases[3:]):
        if not in_use(candidate):
            shutil.rmtree(candidate)
            retired.append(candidate.name)
    return len(retired), max(0, shutil.disk_usage(root).free - before)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    count, freed = prune(args.root)
    if count:
        print(f"Retired {count} obsolete Phosphor installer snapshots; reclaimed {freed // 1048576} MiB.")


if __name__ == "__main__":
    main()
