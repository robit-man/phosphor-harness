"""Create or inspect a ZIP containing explicitly selected local files."""

import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


MAX_MEMBERS = 64
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024


def _inspect(path):
    with ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_MEMBERS or sum(entry.file_size for entry in entries) > MAX_UNCOMPRESSED_BYTES:
            return {"ok": False, "error": "zip_too_large", "message": "The archive exceeds the inspection limit."}
        if archive.testzip() is not None:
            return {"ok": False, "error": "zip_integrity_failed", "message": "An archive member failed its CRC check."}
        return {"ok": True, "entries": [entry.filename for entry in entries], "integrity_verified": True}


def workspace_zip(action, destination, sources):
    path = Path(destination)
    try:
        if action == "zip_list":
            return {**_inspect(path), "action": action, "path": str(path)}

        inputs = [Path(source) for source in sources]
        if len({source.name for source in inputs}) != len(inputs):
            return {"ok": False, "error": "ToolInputError",
                    "message": "The input files must have distinct names inside the archive."}
        if any(not source.is_file() for source in inputs):
            return {"ok": False, "error": "ToolInputError",
                    "message": "Each input path must identify an existing regular file."}
        if sum(source.stat().st_size for source in inputs) > MAX_UNCOMPRESSED_BYTES:
            return {"ok": False, "error": "zip_too_large", "message": "The selected files exceed the ZIP size limit."}

        with NamedTemporaryFile(prefix=".phosphor-zip-", dir=path.parent) as temp:
            with ZipFile(temp, mode="w", compression=ZIP_DEFLATED, strict_timestamps=False) as archive:
                for source in inputs:
                    archive.write(source, arcname=source.name)
            temp.flush()
            receipt = _inspect(temp.name)
            if receipt["ok"] is False:
                return receipt
            os.link(temp.name, path)
        return {**receipt, "action": action, "path": str(path), "effect_verified": True}
    except FileExistsError:
        return {"ok": False, "error": "zip_destination_exists",
                "message": "The existing destination was preserved. Inspect it or use a different path."}
    except (OSError, ValueError, RuntimeError, BadZipFile):
        return {"ok": False, "error": "zip_unavailable",
                "message": "Check the selected file paths, the ZIP format and access to the destination folder."}


if __name__ == "__main__":
    action, destination, *sources = sys.argv[1:]
    print(json.dumps(workspace_zip(action, destination, sources)))
