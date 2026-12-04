"""Run the pinned Qwen Omni Adapters tool API without a model daemon."""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sys
from unittest.mock import patch


def read_token(path: Path, *, create: bool = False) -> str:
    if create:
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(descriptor, "w") as handle:
                handle.write(secrets.token_urlsafe(32) + "\n")
    if path.stat().st_mode & 0o077:
        raise ValueError("the tool token file must be private to its owner")
    token = path.read_text().strip()
    if len(token) < 24:
        raise ValueError("the tool token is too short")
    return token


def make_app(checkout: Path, state: Path, workspace: Path, *, enable_camera: bool,
             helper_url: str | None = None):
    sys.path.insert(0, str(checkout))
    sys.path.insert(0, str(checkout / "src"))
    from flask import abort, jsonify, request
    from portal.app import PortalConfig, create_app
    from portal.documents import DocumentError, MAX_DOCUMENT_BYTES, SessionDocumentStore

    token = read_token(state / "portal.token", create=True)
    profile = PortalConfig(
        adapter_url=helper_url or "http://127.0.0.1:9/api/chat",
        adapter_health_url="", comprehension_health_url="", tts_health_url="",
        ollama_health_url="", model="sophon-4b", access_token=token,
        remote_camera_enabled=enable_camera, background_task_path=state / "tasks.json",
        tool_workspace_root=workspace, file_delivery_roots=(workspace,),
        file_delivery_root=state / "deliveries", mcp_enabled=True, mcp_root=state / "mcp",
        session_log_dir=state / "diagnostics",
    )
    documents = SessionDocumentStore(ttl_s=profile.session_log_ttl_s)
    # The pinned portal constructs this store during app initialization. Share
    # it with the standalone attachment endpoint and the original tool executor.
    with patch("portal.app.SessionDocumentStore", return_value=documents):
        app = create_app(profile)
    owner = hashlib.sha256(b"omni-voice-session\0" + token.encode()).hexdigest()

    @app.before_request
    def only_tool_routes():
        path = request.path
        if path not in {"/api/tools", "/api/status", "/api/voice/camera-qr", "/api/harness/attachments"} and not path.startswith(
            ("/api/tools/", "/api/mcp/servers", "/api/files/")
        ):
            abort(404)

    @app.post("/api/harness/attachments")
    def attach_document():
        if not hmac.compare_digest(request.headers.get("Authorization", ""), f"Bearer {token}"):
            abort(401)
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return jsonify({"error": "send one document in the file field"}), 400
        raw = upload.stream.read(MAX_DOCUMENT_BYTES + 1)
        if len(raw) > MAX_DOCUMENT_BYTES:
            abort(413)
        try:
            _, accepted = documents.prepare(owner, [{
                "name": upload.filename, "mime_type": upload.content_type,
                "data": base64.b64encode(raw).decode(),
            }], "")
        except DocumentError as error:
            return jsonify({"error": str(error)}), 400
        return jsonify({"attachments": accepted})

    return app


def main() -> None:
    from waitress import serve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18214)
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--helper-url", help="Optional operator-configured Ollama-style text endpoint")
    args = parser.parse_args()
    os.umask(0o077)
    state = args.state.resolve()
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    workspace = args.workspace.resolve(strict=True)
    app = make_app(args.adapters.resolve(strict=True), state, workspace,
                   enable_camera=args.camera, helper_url=args.helper_url)
    print(f"Qwen Omni tool API listening at 127.0.0.1:{args.port}", flush=True)
    serve(app, host="127.0.0.1", port=args.port, threads=4)


if __name__ == "__main__":
    main()
