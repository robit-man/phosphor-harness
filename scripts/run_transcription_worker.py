#!/usr/bin/env python3
"""Serve a locally pinned Faster Whisper model to the harness on loopback."""

from argparse import ArgumentParser
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import wave

import numpy as np
from faster_whisper import WhisperModel


MAX_REQUEST = 4 * 1024 * 1024


def decode_request(content_type, data):
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + data
    )
    if not message.is_multipart():
        raise ValueError("expected a multipart audio upload")
    files = [part for part in message.iter_parts()
             if part.get_param("name", header="content-disposition") == "file"]
    if len(files) != 1:
        raise ValueError("expected one audio upload")
    with wave.open(BytesIO(files[0].get_payload(decode=True)), "rb") as audio:
        if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (16_000, 2, 1):
            raise ValueError("expected 16 kHz mono PCM16 audio")
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--compute-type", required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--initial-prompt")
    parser.add_argument("--hotwords")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=18216)
    args = parser.parse_args()
    model = WhisperModel(str(args.weights.resolve(strict=True)), device=args.device,
                         compute_type=args.compute_type, cpu_threads=args.cpu_threads, local_files_only=True)

    class TranscriptionHandler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(30)
            super().setup()

        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self.reply({"ready": True, "device": args.device})

        def do_POST(self):
            if self.path != "/v1/audio/transcriptions":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST:
                    raise ValueError("invalid audio upload size")
                audio = decode_request(self.headers.get("Content-Type", ""), self.rfile.read(length))
            except (ValueError, TypeError, EOFError, wave.Error):
                self.send_error(400, "Invalid audio upload")
                return
            segments, _ = model.transcribe(audio, language=args.language, beam_size=5,
                                           condition_on_previous_text=False, initial_prompt=args.initial_prompt,
                                           hotwords=args.hotwords)
            self.reply({"text": "".join(segment.text for segment in segments).strip()})

        def reply(self, result):
            payload = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with HTTPServer(("127.0.0.1", args.port), TranscriptionHandler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
