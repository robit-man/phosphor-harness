"""Run the pinned Qwen Omni Adapters tool API without a model daemon."""

from __future__ import annotations

import argparse
import base64
from contextlib import nullcontext
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sys
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import UUID

import httpx

from .speak_thinking import read_setting, write_setting
from .terminal_input import terminal_with_spoken_input
from .web_sections import section_web_tools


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


class _BackplaneChatTransport(httpx.BaseTransport):
    """Translate local adapter helper requests to the resident backplane."""

    def __init__(self, url):
        address = urlsplit(url)
        if (address.scheme != "http" or address.hostname not in {"127.0.0.1", "::1", "localhost"}
                or address.path not in {"", "/"} or address.username or address.query or address.fragment):
            raise ValueError("the native helper requires a local backplane address")
        self.client = httpx.Client(base_url=url, timeout=80, trust_env=False)

    def close(self):
        self.client.close()

    def handle_request(self, request):
        if request.method != "POST" or request.url.path != "/api/chat":
            return httpx.Response(404, json={"error": "unknown local helper route"})
        try:
            incoming = json.loads(request.content)
            options = incoming.get("options") or {}
            limit = options.get("num_predict", 1024)
            payload = {"messages": incoming["messages"], "max_tokens": limit if type(limit) is int and limit > 0 else 1024,
                       "temperature": options.get("temperature", 0), "stream": False,
                       "chat_template_kwargs": {"enable_thinking": False}}
            for field in ("response_format", "tools", "tool_choice"):
                if field in incoming:
                    payload[field] = incoming[field]
            response = self.client.post("/v1/chat/completions", json=payload)
            if not response.is_success:
                return httpx.Response(502, json={"error": "the local backplane rejected the helper request"})
            result = response.json()
            message = result["choices"][0]["message"]
            return httpx.Response(200, json={"model": result.get("model"), "message": {
                key: message[key] for key in ("role", "content", "tool_calls") if key in message}, "done": True})
        except (httpx.HTTPError, KeyError, TypeError, ValueError, IndexError, AttributeError):
            return httpx.Response(502, json={"error": "the local backplane could not complete the helper request"})


def lookup_device_location(url, timeout):
    fields = "success,city,region,region_code,country,country_code,continent,continent_code,latitude,longitude,timezone"
    with httpx.stream("GET", url, params={"fields": fields}, timeout=timeout) as response:
        response.raise_for_status()
        body = bytearray()
        for chunk in response.iter_bytes(chunk_size=4096):
            body.extend(chunk)
            if len(body) > 16_384:
                raise ValueError("The network location response exceeded its size limit.")
    return body.decode("utf-8")


def make_app(checkout: Path, state: Path, workspace: Path, *, enable_camera: bool,
             camera_devices: tuple[str, ...] = (), helper_url: str | None = None,
             episodic_memory: bool = True, episodic_root: Path | None = None,
             episodic_embeddings_cpu: bool = False, host_cameras=None, backplane_url: str | None = None,
             dreaming_root: Path | None = None, backplane_context: int = 8192, voice_enrollment=None):
    sys.path.insert(0, str(checkout))
    sys.path.insert(0, str(checkout / "src"))
    from flask import abort, jsonify, request
    from harness.location import BrowserLocationProvider
    from portal.app import PortalConfig, create_app
    from portal.background_tasks import BackgroundTaskStore
    from portal.documents import DocumentError, MAX_DOCUMENT_BYTES, SessionDocumentStore
    from portal.episodic_memory import MemoryCapture
    from portal.terminals import TerminalError, TerminalStore
    from portal.tools import SessionLocationStore, SessionWorkspaceStore, ToolInputError, WebToolSuite, TOOL_FAMILIES
    from .prism_tasks import TASK_STORE, prism_task_worker_ready
    from .resources import camera_nodes, host_resources

    token = read_token(state / "portal.token", create=True)
    owner = hashlib.sha256(b"omni-voice-session\0" + token.encode()).hexdigest()
    adapter_client = None
    managed_prism = helper_url is None and backplane_url is None
    task_store = BackgroundTaskStore(state / TASK_STORE) if managed_prism else None
    if helper_url is None and backplane_url is not None:
        helper_origin = "http://127.0.0.1:9"
        helper_url = helper_origin + "/api/chat"
        adapter_client = httpx.Client(mounts={helper_origin: _BackplaneChatTransport(backplane_url)})
    profile = PortalConfig(
        adapter_url=helper_url or "http://127.0.0.1:9/api/chat",
        adapter_health_url="", comprehension_health_url="", tts_health_url="",
        ollama_health_url="", model="sophon-4b", access_token=token,
        remote_camera_enabled=enable_camera, remote_camera_devices=camera_devices,
        background_task_path=state / (TASK_STORE if managed_prism else "tasks.json"),
        tool_workspace_root=workspace, file_delivery_roots=(workspace,),
        file_delivery_root=state / "deliveries", mcp_enabled=True, mcp_root=state / "mcp",
        session_log_dir=state / "diagnostics", episodic_memory_enabled=episodic_memory,
        episodic_memory_root=episodic_root, external_tool_memory_enabled=False,
    )
    documents = SessionDocumentStore(ttl_s=profile.session_log_ttl_s)
    session_workspace = SessionWorkspaceStore(ttl_s=profile.session_log_ttl_s)
    terminals = terminal_with_spoken_input(TerminalStore, TerminalError)
    device_location = BrowserLocationProvider(runner=lookup_device_location)
    device_locations = SessionLocationStore()
    device_location.start()

    class ReportedLocations(SessionLocationStore):
        @staticmethod
        def describe(location):
            if not location["available"]:
                return {
                    **location, "reason": "The device and session have no verified location result yet.",
                    "next_action": "Inspect other relevant location evidence. Ask for missing location information only when needed.",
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
            manual = super().get(session_id)
            if not manual["available"] and session_id == owner:
                automatic = device_location.get()
                if automatic:
                    estimated = device_locations.set(session_id, automatic)
                    return {
                        **estimated, "source": "device_network_geolocation", "scope": "voice_device",
                        "caveat": "This approximate location describes the network's public exit and may reflect a VPN or carrier gateway.",
                        "provenance": {**estimated["provenance"], "source_type": "device_network_geolocation",
                                       "authority": "network_location_estimate"},
                    }
            return self.describe(manual)

    locations = ReportedLocations()
    # The pinned portal constructs this store during app initialization. Share
    # it with the standalone attachment endpoint and the original tool executor.
    if enable_camera and host_cameras is None:
        from harness.camera import CameraSet, _grab_frame, _stitch
        from concurrent.futures import ThreadPoolExecutor

        class FastCameraSet(CameraSet):
            def snapshot(self):
                # Opening a camera to discover it and opening it again for the
                # requested frame doubles cold capture latency. A successful
                # frame is itself discovery evidence.
                with self._capture_lock:
                    candidates = list(self._candidates)
                    with ThreadPoolExecutor(max_workers=max(1, len(candidates))) as pool:
                        frames = list(pool.map(_grab_frame, candidates))
                    available = [(node, frame) for node, frame in zip(candidates, frames) if frame is not None]
                    self.devices = [node for node, _ in available]
                    if not available:
                        return None
                    images = [frame for _, frame in available]
                    stitched = images[0] if len(images) == 1 else _stitch(images, self.stitch_width)
                    if stitched is None:
                        return None
                    return {"mime_type": "image/jpeg", "encoding": "base64",
                            "data": base64.b64encode(stitched).decode("ascii"),
                            "camera_orientation": self.devices}

        host_cameras = FastCameraSet(_candidates=list(camera_devices)) if camera_devices else FastCameraSet.discover()
    adapter_root = os.environ.get("OMNI_REPO_ROOT") or str(checkout)
    memory_factory = nullcontext()
    if episodic_memory and dreaming_root is not None:
        if not backplane_url:
            raise ValueError("Dreaming requires the local Phosphor backplane.")
        from .dreaming import create_local_memory

        def make_memory(_runtime, _state, _queue, **_options):
            return create_local_memory(dreaming_root, state, backplane_url, backplane_context, owner,
                                       legacy_archive=_options.get("legacy_archive"))

        memory_factory = patch("portal.app.create_memory_service", side_effect=make_memory)
    elif episodic_memory and helper_url is None:
        # A standalone tool portal can retain and search source events without
        # starting an encoder against a placeholder inference endpoint.
        import atexit
        from portal.episodic_memory import EpisodicMemoryService

        def make_memory(_runtime, _state, _queue, **options):
            memory = EpisodicMemoryService(
                episodic_root or state / "episodic-memory", owner_session=owner,
                generate=lambda *_: None, embed=lambda _: None, admit=lambda: False,
                legacy_archive=options.get("legacy_archive"), start_worker=False,
            )
            atexit.register(memory.close)
            return memory

        memory_factory = patch("portal.app.create_memory_service", side_effect=make_memory)
    with (
        memory_factory,
        patch.dict(os.environ, {"OMNI_REPO_ROOT": adapter_root}),
        patch("portal.app.SessionDocumentStore", return_value=documents),
        patch("portal.tools.SessionLocationStore", return_value=locations),
        patch("portal.tools.SessionWorkspaceStore", return_value=session_workspace),
        patch("portal.tools.TerminalStore", return_value=terminals),
        patch("portal.tools.WebToolSuite", section_web_tools(WebToolSuite)),
    ):
        app = create_app(profile, client=adapter_client, host_cameras=host_cameras)
    memory = app.extensions.get("episodic_memory")
    if memory is not None:
        search_hybrid = memory.search

        def search_recall(session_id, query, **filters):
            result = search_hybrid(session_id, query, **filters)
            facts = {}
            for fact in sorted(result.get("facts", ()), key=lambda item: item["valid_from"], reverse=True):
                identity = tuple(fact[field] for field in
                                 ("subject", "predicate", "object", "relation_type", "authority", "epistemic_status"))
                facts.setdefault(identity, fact)
            result["facts"] = list(facts.values())
            rank_recalled_facts = getattr(memory, "rank_recalled_facts", None)
            if owner and hmac.compare_digest(session_id, owner) and callable(rank_recalled_facts):
                result["facts"] = rank_recalled_facts(query, result["facts"])
            scope = memory._scope(memory._key(session_id), create=False)
            if scope is None or not query.strip():
                return result
            with scope.lock:
                exact = scope.store.search(query, **filters)["results"] if not scope.closed else []
            matches = [row for row in exact if "lexical" in row.get("channels", ())][:2]
            priority_ids = {row["event_id"] for row in matches}
            rest = [row for row in result["results"] if row["event_id"] not in priority_ids]
            return {**result, "results": (matches + rest)[:filters.get("limit", 8)]}

        memory.search = search_recall
    if memory is not None and episodic_embeddings_cpu:
        from httpx import Client

        def embed(text):
            # Leave enough unified memory for the resident voice models.
            with Path("/proc/meminfo").open() as meminfo:
                available = next((int(line.split()[1]) for line in meminfo if line.startswith("MemAvailable:")), 0)
            if available < 3_300_000:
                return None
            with Client(base_url="http://127.0.0.1:11434", timeout=4, trust_env=False) as client:
                response = client.post("/api/embeddings", json={
                    "model": os.environ.get("OMNI_MEMORY_EMBED_MODEL", "nomic-embed-text"),
                    "prompt": text[:4000], "keep_alive": 0, "options": {"num_gpu": 0},
                })
                response.raise_for_status()
                vector = response.json().get("embedding")
                return vector if isinstance(vector, list) and vector else None

        memory.embed = embed

    @app.before_request
    def only_tool_routes():
        path = request.path
        if path not in {"/api/tools", "/api/status", "/api/voice/camera-qr",
                        "/api/harness/attachments", "/api/harness/location", "/api/harness/camera",
                        "/api/harness/camera-capability", "/api/harness/resources",
                        "/api/harness/terminal-password", "/api/harness/memory", "/api/harness/memory/recall",
                        "/api/harness/speak-thinking", "/api/harness/voices"} and not path.startswith(
            ("/api/tools/", "/api/mcp/servers", "/api/files/")
        ):
            abort(404)

    if managed_prism:
        def voice_task_owner():
            return (hmac.compare_digest(request.headers.get("Authorization", ""), f"Bearer {token}")
                    and hmac.compare_digest(request.cookies.get("omni_portal_session", ""), owner))

        @app.before_request
        def authorize_voice_task_controls():
            if request.path == "/api/tools/background_task/call" and not voice_task_owner():
                abort(403)

        @app.after_request
        def project_voice_task_state(response):
            if request.path in {"/api/status", "/api/tools"} and response.is_json and not voice_task_owner():
                data = response.get_json()
                if isinstance(data, dict):
                    if "tasks" in data:
                        data["tasks"] = []
                    if isinstance(data.get("tools"), list):
                        data["tools"] = [tool for tool in data["tools"]
                                         if tool.get("function", {}).get("name") != "background_task"]
                    response.set_data(json.dumps(data))
            if request.path == "/api/tools/background_task/call" and response.is_json:
                data = response.get_json()
                if isinstance(data, dict) and isinstance(data.get("result"), dict):
                    result = data["result"]
                    if result.get("accepted") is True:
                        result["worker_ready"] = prism_task_worker_ready(state)
                        response.set_data(json.dumps(data))
            return response

    if voice_enrollment is not None:
        from .voice_source_api import register_voice_sources

        register_voice_sources(app, state, token, **voice_enrollment)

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

    @app.route("/api/harness/speak-thinking", methods=["GET", "POST"])
    def speak_thinking():
        require_voice_session()
        settings = state / "speak-thinking.json"
        if request.method == "POST":
            if not request.content_length or request.content_length > 1024:
                abort(400)
            data = request.get_json(silent=True)
            if not isinstance(data, dict) or set(data) - {"enabled"}:
                abort(400)
            if "enabled" in data:
                if type(data["enabled"]) is not bool:
                    abort(400)
                write_setting(settings, data["enabled"])
        return jsonify({"enabled": read_setting(settings), "durable": True})

    @app.get("/api/harness/memory")
    def voice_memory_status():
        require_voice_session()
        if memory is None:
            return jsonify({"enabled": False})
        report = memory.snapshot(owner)
        snapshot = report["device"]
        from .runtime_observatory import read_events
        history = getattr(memory, "consolidation_history", None)
        recent = history() if callable(history) else []
        activity = [event for event in read_events(dreaming_root or state.parent, seconds=86400)
                    if event.get("event", "").startswith(("memory_consolidation_", "memory_encoding_", "memory_personality_",
                                                          "memory_dmn_", "neural_learning_"))][-12:]
        from .neural_memory import NeuralMemory
        try:
            learned_status = NeuralMemory(dreaming_root or state.parent).status()
        except (OSError, ValueError, RuntimeError):
            learned_status = {"available": False}
        dmn_status = getattr(memory, "dmn_status", None)
        return jsonify({"enabled": True, "cpu_embeddings": episodic_embeddings_cpu, "learned_memory": learned_status,
                        "self_directed": dmn_status() if callable(dmn_status) else None,
                        "encoding_active": report["encoding_active"], "idle_power": report["idle_power"],
                        "last_encoding_error": report["last_encoding_error"], "recent_consolidations": recent[:6],
                        "activity": activity, **{
            name: int(snapshot.get(name, 0)) for name in
            ("events", "episodes", "entities", "facts", "active_facts", "vectors", "pending")
        }})

    @app.get("/api/harness/memory/recall")
    def recall_voice_memory():
        require_voice_session()
        if memory is None:
            return jsonify({"enabled": False, "results": [], "facts": []})
        query = request.args.get("query", "").strip()
        if len(query) > 500:
            abort(400)
        return jsonify(memory.search(owner, query, limit=6))

    @app.post("/api/harness/memory")
    def remember_voice_turn():
        require_voice_session()
        if memory is None:
            return jsonify({"enabled": False}), 503
        if not request.content_length or request.content_length > 262_144:
            abort(400)
        data = request.get_json(silent=True)
        if (not isinstance(data, dict) or not {"id", "transcript", "reply", "tools"} <= set(data) <=
                {"id", "transcript", "reply", "tools", "recorded_validation"} or
                ("recorded_validation" in data and type(data["recorded_validation"]) is not bool)):
            abort(400)
        try:
            episode = str(UUID(data["id"]))
        except (AttributeError, TypeError, ValueError):
            abort(400)
        words, reply, calls = data["transcript"], data["reply"], data["tools"]
        if (not isinstance(words, str) or not 0 < len(words.strip()) <= 16_384
                or not isinstance(reply, str) or len(reply) > 18_000 or not isinstance(calls, list) or len(calls) > 32
                or any(not isinstance(call, dict) or not {"name", "ok"} <= set(call) <= {"name", "ok", "evidence"}
                       or not isinstance(call["name"], str) or not 1 <= len(call["name"]) <= 128
                       or type(call["ok"]) is not bool
                       or ("evidence" in call and (not isinstance(call["evidence"], dict)
                           or len(json.dumps(call["evidence"], ensure_ascii=False)) > 4000)) for call in calls)):
            abort(400)
        capture = MemoryCapture(memory, owner, episode, live_turn=True, media={"has_audio_input": True},
                                recorded_validation=data.get("recorded_validation", False))
        observation = {"transcript": words, "speech_addressee": "SELF"}
        capture.observation(observation)
        for call in calls:
            evidence = call.get("evidence", {})
            family = next((name for name, item in TOOL_FAMILIES.items() if call["name"] in item["tools"]), None)
            effects = {key: evidence[key] for key in ("task_evidence", "verified_effect") if key in evidence}
            capture.tool(call["name"], evidence, ok=call["ok"], family=family,
                         model_text=json.dumps(effects, ensure_ascii=False) if call["ok"] and effects else "")
        capture.response({"message": {"content": reply},
                          "adapter": {"speech_synthesized": bool(reply), "speech_addressee": "SELF"}})
        return jsonify({"recorded": True}), 201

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

    def current_cameras():
        if not enable_camera or host_cameras is None:
            return []
        stream = getattr(host_cameras, "stream", None)
        if stream is not None:
            try:
                return list(stream.available())
            except (OSError, RuntimeError, ValueError):
                return []
        return camera_nodes(camera_devices)

    @app.get("/api/harness/resources")
    def resource_inventory():
        require_voice_session()
        observations = {}
        resources = host_resources(camera_count=len(current_cameras()), observations=observations)
        resources["memory_status"] = 1
        resources["runtime_status"] = 1
        if task_store is not None and voice_task_owner():
            scope = hashlib.sha256(owner.encode()).hexdigest()
            tasks = [task for task in task_store.list() if task.get("origin_scope") == scope]
            observations["background_tasks"] = {
                "worker_ready": prism_task_worker_ready(state),
                "recent": [{"task_id": task["task_id"], "status": task["status"],
                            "objective": task.get("objective", "")[:360], "current_stage": task.get("current_stage")}
                           for task in sorted(tasks, key=lambda task: task.get("updated_at", 0), reverse=True)[:4]],
            }
        if memory is not None:
            resources["episodic_memory"] = 1
            try:
                report = memory.snapshot(owner)
                device = report["device"]
                observations["memory_state"] = {"enabled": True, "consolidating": report["encoding_active"],
                    "pending": device.get("pending", 0), "episodes": device.get("episodes", 0),
                    "last_error": report.get("last_encoding_error"), "idle_policy": report["idle_power"].get("status")}
                history = getattr(memory, "consolidation_history", None)
                if callable(history) and (recent := history()):
                    observations["memory_state"]["latest_completed_consolidation"] = {
                        key: recent[0][key] for key in ("encoded_at", "elapsed_s") if key in recent[0]}
                from .neural_memory import NeuralMemory
                observations["memory_state"]["learned_memory"] = NeuralMemory(dreaming_root or state.parent).status()
            except (OSError, ValueError, KeyError, TypeError):
                observations["memory_state"] = {"status": "unavailable"}
        else:
            observations["memory_state"] = {"enabled": False}
        return jsonify({"resources": resources, "observations": observations,
                        "working_directory": str(workspace.expanduser().resolve()),
                        "families": {name: item["tools"] for name, item in TOOL_FAMILIES.items()}})

    @app.get("/api/harness/camera-capability")
    def camera_capability():
        require_voice_session()
        return jsonify({"available": bool(current_cameras())})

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
        # Refresh candidate paths after hotplug, before any requested capture.
        if getattr(host_cameras, "stream", None) is None and hasattr(host_cameras, "_candidates"):
            candidates = current_cameras()
            with host_cameras._capture_lock:
                host_cameras._candidates = candidates
                host_cameras.devices = [device for device in host_cameras.devices if device in candidates]
            if not candidates:
                return jsonify({"ok": False, "error": "camera_unavailable",
                                "message": "No available imaging device was found."})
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
    parser.add_argument("--episodic-memory", action=argparse.BooleanOptionalAction,
                        help="Enable or disable the configured memory service (enabled by default)")
    parser.add_argument("--episodic-memory-root", type=Path, help="Reuse the local adapter's episodic memory store")
    parser.add_argument("--episodic-embeddings-cpu", action="store_true", help="Use the local Ollama CPU embedding worker for recall")
    parser.add_argument("--helper-url", help="Optional operator-configured Ollama-style text endpoint")
    parser.add_argument("--dreaming-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--backplane-context", type=int, default=8192, help=argparse.SUPPRESS)
    parser.add_argument("--backplane-url", help="Reuse the resident llama-server for adapter helper requests")
    for field in ("voice-python", "voice-suite", "voice-upstream", "voice-model"):
        parser.add_argument(f"--{field}", type=Path)
    args = parser.parse_args()
    if args.episodic_memory is None:
        from .preferences import installed_runtime_root, memory_preferences
        args.episodic_memory = memory_preferences(args.dreaming_root or installed_runtime_root())["memory"]
    enrollment = {"python": args.voice_python, "suite": args.voice_suite,
                  "upstream": args.voice_upstream, "model": args.voice_model}
    if any(enrollment.values()) and not all(enrollment.values()):
        parser.error("Voice enrollment requires Python, Fine-Tuning Suite, Sophon and the speech weights.")
    if args.camera_device and not args.camera:
        parser.error("--camera-device requires --camera")
    if (args.episodic_memory_root or args.episodic_embeddings_cpu) and not args.episodic_memory:
        parser.error("episodic memory settings require --episodic-memory")
    os.umask(0o077)
    state = args.state.resolve()
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    workspace = args.workspace.resolve(strict=True)
    app = make_app(args.adapters.resolve(strict=True), state, workspace,
                   enable_camera=args.camera, camera_devices=tuple(args.camera_device),
                   helper_url=args.helper_url, episodic_memory=args.episodic_memory,
                   episodic_root=args.episodic_memory_root, episodic_embeddings_cpu=args.episodic_embeddings_cpu,
                   backplane_url=args.backplane_url, dreaming_root=args.dreaming_root,
                   backplane_context=args.backplane_context,
                   voice_enrollment=enrollment if all(enrollment.values()) else None)
    print(f"Qwen Omni tool API listening at 127.0.0.1:{args.port}", flush=True)
    serve(app, host="127.0.0.1", port=args.port, threads=4)


if __name__ == "__main__":
    main()
