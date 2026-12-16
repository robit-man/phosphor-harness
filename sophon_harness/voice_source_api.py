"""Authenticated operator controls for local voice sources."""

import hmac
import os
import subprocess
from threading import Lock

from .voice_sources import MAX_UPLOAD, VoiceSources


def register_voice_sources(app, state, token, *, python, suite, upstream, model):
    from flask import abort, jsonify, request

    voices = VoiceSources(state)
    enrollment = Lock()

    def prepare(reference, output):
        result = subprocess.run(
            [str(python), "-m", "sophon_harness.voice_enrollment", "--reference", str(reference),
             "--upstream", str(upstream), "--model", str(model),
             "--frontend", str(voices.directory / "frontend"), "--output", str(output)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2",
                 "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2",
                 "PYTHONPATH": os.pathsep.join(filter(None, [str(suite), os.environ.get("PYTHONPATH")]))},
            capture_output=True, timeout=420, text=True,
        )
        if result.returncode:
            detail = result.stderr.strip().splitlines()
            raise ValueError(detail[-1][:300] if detail else "Sophon clone preparation failed.")

    @app.route("/api/harness/voices", methods=["GET", "PUT", "POST"])
    def voice_sources():
        if not hmac.compare_digest(request.headers.get("Authorization", ""), f"Bearer {token}"):
            abort(401)
        if request.method == "GET":
            return jsonify(voices.views())
        if request.method == "PUT":
            if not request.content_length or request.content_length > 1024:
                abort(400)
            data = request.get_json(silent=True)
            if not isinstance(data, dict) or set(data) != {"voice"} or not isinstance(data["voice"], str):
                abort(400)
            try:
                voices.select(data["voice"])
            except ValueError as error:
                return jsonify(error=str(error)), 400
            return jsonify(voices.views())
        if not request.content_length or request.content_length > MAX_UPLOAD + 8192:
            abort(413)
        if not enrollment.acquire(blocking=False):
            return jsonify(error="Phosphor is already preparing a voice clip."), 409
        try:
            clip = request.files.get("file")
            if clip is None or not clip.filename:
                return jsonify(error="Upload one audio clip in the file field."), 400
            voice = voices.import_clip(clip.stream, clip.filename, prepare)
            return jsonify({**voices.views(), "imported": voice}), 201
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            return jsonify(error=str(error)), 422
        finally:
            enrollment.release()
