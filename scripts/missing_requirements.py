"""Print requirements of this environment's own packages that nothing visible satisfies.

Only distributions installed under this interpreter's prefix are checked, so system
packages that a --system-site-packages venv can see (such as JetPack tools) do not pull
their own dependencies into the venv. A requirement counts as satisfied when any visible
distribution provides it; version conflicts are left to the caller's pins. Run with
PYTHONNOUSERSITE=1 so packages in ~/.local do not count.
"""

from __future__ import annotations

import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name


def own(distribution) -> bool:
    try:
        return Path(distribution.locate_file("")).resolve().is_relative_to(Path(sys.prefix).resolve())
    except (OSError, ValueError):
        return False


def missing() -> list[str]:
    visible = {canonicalize_name(dist.metadata["Name"]) for dist in metadata.distributions() if dist.metadata["Name"]}
    wanted = set()
    for dist in metadata.distributions():
        if not dist.metadata["Name"] or not own(dist):
            continue
        for line in dist.requires or ():
            try:
                requirement = Requirement(line)
            except InvalidRequirement:
                continue
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            name = canonicalize_name(requirement.name)
            if name not in visible:
                wanted.add(name)
    return sorted(wanted)


if __name__ == "__main__":
    for name in missing():
        print(name)
