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

from .terminal_input import terminal_with_spoken_input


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
             camera_devices: tuple[str, ...] = (), helper_url: str | None = None,
             episodic_memory: bool = False, host_cameras=None):
    sys.path.insert(0, str(checkout))
    sys.path.insert(0, str(checkout / "src"))
    from flask import abort, jsonify, request
    from portal.app import PortalConfig, create_app
    from portal.documents import DocumentError, MAX_DOCUMENT_BYTES, SessionDocumentStore
    from portal.terminals import TerminalError, TerminalStore
    from portal.tools import SessionLocationStore, SessionWorkspaceStore, ToolInputError

    token = read_token(state / "portal.token", create=True)
    profile = PortalConfig(
        adapter_url=helper_url or "http://127.0.0.1:9/api/chat",
        adapter_health_url="", comprehension_health_url="", tts_health_url="",
        ollama_health_url="", model="sophon-4b", access_token=token,
        remote_camera_enabled=enable_camera, remote_camera_devices=camera_devices,
        background_task_path=state / "tasks.json",
        tool_workspace_root=workspace, file_delivery_roots=(workspace,),
        file_delivery_root=state / "deliveries", mcp_enabled=True, mcp_root=state / "mcp",
        session_log_dir=state / "diagnostics", episodic_memory_enabled=episodic_memory,
    )
    documents = SessionDocumentStore(ttl_s=profile.session_log_ttl_s)
    session_workspace = SessionWorkspaceStore(ttl_s=profile.session_log_ttl_s)
    terminals = terminal_with_spoken_input(TerminalStore, TerminalError)
    class ReportedLocations(SessionLocationStore):
        @staticmethod
        def describe(location):
            if not location["available"]:
                return {
                    **location, "reason": "No approximate location has been supplied for this voice session.",
                    "next_action": "Ask the user to supply their approximate current location.",
                }
            return {
                **location, "source": "operator_supplied", "precision": "approximate",
                "scope": "voice_session", "caveat": "This is the approximate area supplied for the voice session.",
                "provenance": {
                    **location["provenance"], "source_type": "operator_supplied", "authority": "user_provided_area",
                },
            }

        def set(self, session_id, payload):
            return self.describe(super().set(session_id, payload))

        def get(self, session_id):
            return self.describe(super().get(session_id))

    locations = ReportedLocations()
    # The pinned portal constructs this store during app initialization. Share
    # it with the standalone attachment endpoint and the original tool executor.
    if enable_camera and host_cameras is None:
        from harness.camera import CameraSet

        host_cameras = CameraSet(_candidates=list(camera_devices)) if camera_devices else CameraSet.discover()
    with (
        patch("portal.app.SessionDocumentStore", return_value=documents),
        patch("portal.tools.SessionLocationStore", return_value=locations),
        patch("portal.tools.SessionWorkspaceStore", return_value=session_workspace),
        patch("portal.tools.TerminalStore", return_value=terminals),
    ):
        app = create_app(profile, host_cameras=host_cameras)
    owner = hashlib.sha256(b"omni-voice-session\0" + token.encode()).hexdigest()

    @app.before_request
    def only_tool_routes():
        path = request.path
        if path not in {"/api/tools", "/api/status", "/api/voice/camera-qr",
                        "/api/harness/attachments", "/api/harness/location", "/api/harness/camera",
                        "/api/harness/terminal-password"} and not path.startswith(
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
        attachment = {"name": upload.filename, "mime_type": upload.content_type,
                      "data": base64.b64encode(raw).decode()}
        mime_type = str(upload.mimetype).lower()
        media_key = "audios" if mime_type.startswith("audio/") else "videos" if (
            mime_type.startswith("video/") or mime_type == "image/gif"
        ) else None
        try:
            if media_key is not None:
                media = session_workspace.observe_media(owner, [{"role": "user", media_key: [attachment]}])
                return jsonify({"media_ids": media})
            _, accepted = documents.prepare(owner, [attachment], "")
        except (DocumentError, ToolInputError) as error:
            return jsonify({"error": str(error)}), 400
        return jsonify({"attachments": accepted})

    @app.route("/api/harness/location", methods=["POST", "DELETE"])
    def update_location():
        if not hmac.compare_digest(request.headers.get("Authorization", ""), f"Bearer {token}"):
            abort(401)
        if request.method == "DELETE":
            locations.clear(owner)
            return jsonify({"available": False})
        if request.content_length is None or request.content_length > 8192:
            abort(413)
        data = request.get_json(silent=True)
        try:
            value = locations.set(owner, data)
        except ToolInputError as error:
            return jsonify({"error": str(error)}), 400
        return jsonify(value)

    def require_voice_session():
        if not hmac.compare_digest(request.headers.get("Authorization", ""), f"Bearer {token}"):
            abort(401)
        if not hmac.compare_digest(request.cookies.get("omni_portal_session", ""), owner):
            abort(403)

    @app.post("/api/harness/terminal-password")
    def send_terminal_password():
        require_voice_session()
        if not request.content_length or request.content_length > 32_768:
            abort(400)
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) != {"handle", "password"}:
            abort(400)
        try:
            submitted = terminals.send_password(owner, data["handle"], data["password"])
        except (TerminalError, OSError, ValueError):
            submitted = False
        return jsonify({"submitted": submitted})

    @app.post("/api/harness/camera")
    def capture_camera():
        require_voice_session()
        if not request.content_length or request.content_length > 4096:
            abort(400)
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) != {"mode"}:
            abort(400)
        if not enable_camera or host_cameras is None:
            return jsonify({"ok": False, "error": "camera_disabled",
                            "message": "Camera capture is disabled in the local tool service."})
        if data["mode"] != "still":
            return jsonify({"ok": False, "error": "camera_motion_unsupported",
                            "message": "This voice profile can capture a current still image."})
        try:
            frame = host_cameras.snapshot()
        except (OSError, RuntimeError, ValueError):
            frame = None
        if not frame:
            return jsonify({"ok": False, "error": "camera_unavailable",
                            "message": "No configured camera returned a fresh frame."})
        encoded = frame.get("data")
        if (frame.get("mime_type") != "image/jpeg" or frame.get("encoding") != "base64"
                or not isinstance(encoded, str) or len(encoded) > 12 * 1024 * 1024):
            return jsonify({"ok": False, "error": "camera_frame_invalid",
                            "message": "The camera returned an invalid or oversized frame."})
        return jsonify({"ok": True, "frame": {
            "data": encoded, "mime_type": "image/jpeg",
        }, "camera_count": len(frame.get("camera_orientation", ())) or 1})

    return app


def main() -> None:
    from waitress import serve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18214)
    parser.add_argument("--camera", action="store_true", help="Enable on-demand local camera stills")
    parser.add_argument("--camera-device", action="append", default=[], help="Restrict capture to the given device")
    parser.add_argument("--episodic-memory", action="store_true", help="Enable the adapter's configured memory service")
    parser.add_argument("--helper-url", help="Optional operator-configured Ollama-style text endpoint")
    args = parser.parse_args()
    if args.camera_device and not args.camera:
        parser.error("--camera-device requires --camera")
    os.umask(0o077)
    state = args.state.resolve()
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    workspace = args.workspace.resolve(strict=True)
    app = make_app(args.adapters.resolve(strict=True), state, workspace,
                   enable_camera=args.camera, camera_devices=tuple(args.camera_device),
                   helper_url=args.helper_url, episodic_memory=args.episodic_memory)
    print(f"Qwen Omni tool API listening at 127.0.0.1:{args.port}", flush=True)
    serve(app, host="127.0.0.1", port=args.port, threads=4)


if __name__ == "__main__":
    main()
