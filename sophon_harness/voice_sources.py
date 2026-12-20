"""Local clone presets and the active reference shared by the API, tray and Talker."""

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import wave

if __package__:
    from .control import read_json, write_file
else:
    from control import read_json, write_file


DEFAULT = "phosphor"
PRESETS = {DEFAULT: "Phosphor default", "omni-female": "Omni Female", "omni-male": "Omni Male"}
PRESET_DIR = Path(__file__).with_name("voice_presets")
CUSTOM = re.compile(r"clip-[a-f0-9]{24}")
SUFFIXES = (".aac", ".flac", ".m4a", ".mp3", ".ogg", ".wav")
MAX_UPLOAD = 50 * 1024**2


def process_start(pid):
    """Identify an active Linux worker without accepting a reused PID."""
    if type(pid) is not int or pid <= 0:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


class VoiceSources(Mapping):
    def __init__(self, state):
        self.directory = Path(state) / "voice-sources"

    def __iter__(self):
        yield from (voice for voice in PRESETS if self.path(voice))
        for file in sorted(self.directory.glob("clip-*.label")):
            if self.path(file.stem):
                yield file.stem

    def __len__(self):
        return sum(1 for _ in self)

    def path(self, voice):
        if voice in PRESETS and voice != DEFAULT:
            path = PRESET_DIR / f"{voice}.safetensors"
        elif isinstance(voice, str) and CUSTOM.fullmatch(voice):
            path = self.directory / f"{voice}.safetensors"
            if not path.with_suffix(".label").is_file():
                return None
        else:
            return None
        return path if path.is_file() else None

    def __contains__(self, voice):
        return isinstance(voice, str) and self.path(voice) is not None

    def __getitem__(self, voice):
        from training_suite.sophon_voice_profiles import VoicePrompt

        path = self.path(voice)
        if path is None:
            raise KeyError(voice)
        return VoicePrompt.from_baked_payload(path.read_bytes())

    def selected(self):
        voice = read_json(self.directory / "active.json", {}).get("voice")
        return voice if voice in self else DEFAULT

    def views(self):
        selected = self.selected()
        return {
            "active": selected,
            "presets": [
                {"id": voice, "label": PRESETS.get(voice) or self.path(voice).with_suffix(".label").read_text().strip(),
                 "custom": voice not in PRESETS, "languages": ["en", "ja", "zh"] if voice == DEFAULT else ["en"]}
                for voice in (DEFAULT, *self)
            ],
        }


    def prism_available(self, acoustic_url):
        """Only show local voice controls for a worker that advertises them."""
        try:
            record = read_json(self.directory / "prism-ready.json", {})
            start = process_start(record.get("pid"))
            return bool(acoustic_url and record.get("acoustic_url") == acoustic_url
                        and start is not None and start == record.get("start"))
        except (OSError, ValueError, AttributeError):
            return False

    def advertise_prism(self, acoustic_url):
        self.prepare_directory()
        record = {"acoustic_url": acoustic_url, "pid": os.getpid(), "start": process_start(os.getpid())}
        if record["start"] is None:
            raise RuntimeError("Cannot identify the managed Prism speech worker.")
        path = self.directory / "prism-ready.json"
        write_file(path, json.dumps(record) + "\n")
        return path

    def select(self, voice):
        if voice != DEFAULT and voice not in self:
            raise ValueError("This voice source is unavailable.")
        self.prepare_directory()
        write_file(self.directory / "active.json", json.dumps({"voice": voice}) + "\n")

    def prepare_directory(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.directory.stat().st_mode & 0o077:
            raise ValueError("The voice sources directory must be private to the Phosphor user.")

    def import_clip(self, source, filename, enroll):
        suffix = Path(filename).suffix.lower()
        if suffix not in SUFFIXES:
            raise ValueError("Choose a WAV, MP3, M4A, FLAC, OGG or AAC audio clip.")
        self.prepare_directory()
        with TemporaryDirectory(prefix=".import-", dir=self.directory) as work:
            reference = Path(work) / "reference.wav"
            payload = source.read(MAX_UPLOAD + 1)
            if not payload or len(payload) > MAX_UPLOAD:
                raise ValueError("Choose an audio file up to 50 MiB.")
            uploaded = Path(work) / ("clip" + suffix)
            uploaded.write_bytes(payload)
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                 "-protocol_whitelist", "file", "-format_whitelist", "wav,mp3,mov,flac,ogg,aac",
                 "-threads", "1", "-i", str(uploaded), "-map", "0:a:0", "-t", "12", "-ac", "1",
                 "-ar", "16000", "-c:a", "pcm_s16le", "-map_metadata", "-1", str(reference)],
                capture_output=True, timeout=45,
            )
            if result.returncode:
                raise ValueError("Phosphor could not decode the audio clip.")
            with wave.open(str(reference), "rb") as clip:
                if clip.getnframes() < 5 * 16000:
                    raise ValueError("Choose at least five seconds of clear speech from one speaker.")
            voice = "clip-" + hashlib.sha256(reference.read_bytes()).hexdigest()[:24]
            if voice not in self:
                output = Path(work) / "prompt.safetensors"
                enroll(reference, output)
                prompt = self.directory / f"{voice}.safetensors"
                output.chmod(0o600)
                output.replace(prompt)
                label = " ".join(Path(filename).stem.split())[:80]
                write_file(prompt.with_suffix(".label"), (label or "Custom voice") + "\n")
            self.select(voice)
        return voice
