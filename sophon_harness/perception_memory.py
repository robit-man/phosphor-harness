"""Local cross-modal memory from explicitly enrolled identities and observed scenes."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from io import BytesIO
import json
import logging
import re
from pathlib import Path
import sqlite3
from threading import RLock
import time
from uuid import uuid4

from .voice_enrollment import fingerprint, frontend_assets

# Pinned CPU model assets. CLIP is for semantic scene retrieval; dedicated
# speaker and face embeddings provide separate identity observations.
ASSETS = {
    "yunet.onnx": ("opencv/face_detection_yunet", "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
                   "face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "sface.onnx": ("opencv/face_recognition_sface", "3d7082438a6e4551e840c9b2bb60b71e8da4b524",
                   "face_recognition_sface_2021dec.onnx", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
    "clip-image.onnx": ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523",
                        "onnx/vision_model_quantized.onnx", "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"),
    "clip-text.onnx": ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523",
                       "onnx/text_model_quantized.onnx", "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a"),
    "clip-tokenizer.json": ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523",
                            "tokenizer.json", None),
}


def prepare_assets(directory: Path):
    from huggingface_hub import hf_hub_download

    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    failures = []
    for name, (repository, revision, filename, digest) in ASSETS.items():
        try:
            destination = directory / name
            if destination.is_file() and (digest is None or fingerprint(destination) == digest):
                continue
            source = Path(hf_hub_download(repository, filename, revision=revision))
            if digest and fingerprint(source) != digest:
                raise ValueError(f"Perception asset failed verification: {name}")
            temporary = directory / f".{name}-{uuid4().hex}"
            temporary.symlink_to(source.resolve())
            temporary.replace(destination)
        except Exception as error:
            failures.append(name)
            logging.getLogger(__name__).warning("Perception asset %s unavailable: %s", name, type(error).__name__)
    try:
        frontend_assets(directory, names=("campplus.onnx",))
    except Exception as error:
        failures.append("campplus.onnx")
        logging.getLogger(__name__).warning("Speaker model unavailable: %s", type(error).__name__)
    if failures:
        raise RuntimeError("Unavailable perception assets: " + ", ".join(failures))


def normalized_vector(value):
    import numpy as np

    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not norm or not np.isfinite(norm):
        raise ValueError("Invalid perception embedding")
    return vector / norm


@dataclass
class Observation:
    captured_at: float = field(default_factory=time.time)
    faces: list = field(default_factory=list)
    voice: object = None
    face_evidence: list[dict] = field(default_factory=list)
    face_status: str = "unavailable"
    voice_evidence: dict | None = None
    scene_jpeg: bytes | None = None

    def summary(self):
        return {"observed_at": self.captured_at, "face_status": self.face_status, "faces": self.face_evidence,
                "observed_face_count": len(self.face_evidence) if self.face_status == "observed" else None,
                "visual_coverage": "captured_frames" if self.face_status == "observed" else "unavailable",
                "voice": self.voice_evidence, "voice_coverage": "current_utterance" if self.voice_evidence else "unavailable",
                "room_occupancy": "unmeasured", "coverage_note": "Face counts describe only the captured camera frames. "
                "The voice match describes one current utterance. The number and identities of people outside those observations remain unknown."}

    def identified_people(self):
        return list(dict.fromkeys(item["person_id"] for item in [*self.face_evidence, self.voice_evidence or {}]
                                  if item.get("person_id")))


class PerceptionMemory:
    """Keep bounded local identity samples and CLIP-indexed observations."""

    # Conservative open-set starting thresholds. Treat matches as candidates
    # and expose scores; names are enrolled explicitly, never inferred from faces.
    THRESHOLDS = {"face": (0.50, 0.08), "voice": (0.75, 0.10)}
    MODELS = {"face": "sface-2021dec", "voice": "sophon-campplus-5b0a4d1"}

    def __init__(self, state: Path, assets: Path):
        self.state = state
        self.assets = assets
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.database = state / "perception-memory.sqlite3"
        self.lock = RLock()
        self.sessions = {}
        self.detector = None
        self.face_encoder = None
        self.tokenizer = None
        with self.connection() as database:
            database.executescript("""
                CREATE TABLE IF NOT EXISTS person (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, normalized_name TEXT UNIQUE NOT NULL, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sample (
                    id INTEGER PRIMARY KEY, person_id TEXT NOT NULL REFERENCES person(id) ON DELETE CASCADE,
                    modality TEXT NOT NULL, model TEXT NOT NULL, vector BLOB NOT NULL, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS observation (
                    id TEXT PRIMARY KEY, occurred REAL NOT NULL, description TEXT NOT NULL,
                    people TEXT NOT NULL, image_vector BLOB
                );
                CREATE INDEX IF NOT EXISTS sample_person ON sample(person_id, modality, model);
                CREATE INDEX IF NOT EXISTS observation_time ON observation(occurred);
            """)
        self.database.chmod(0o600)

    @contextmanager
    def connection(self):
        database = sqlite3.connect(self.database, timeout=5)
        database.row_factory = sqlite3.Row
        database.execute("PRAGMA foreign_keys=ON")
        try:
            with database:
                yield database
        finally:
            database.close()

    def capabilities(self):
        return {"face": all((self.assets / item).is_file() for item in ("yunet.onnx", "sface.onnx")),
                "voice": (self.assets / "campplus.onnx").is_file(),
                "scene": all((self.assets / item).is_file() for item in ("clip-image.onnx", "clip-text.onnx", "clip-tokenizer.json"))}

    def _memory_available(self):
        from scripts.context_size import available_host_bytes

        try:
            return available_host_bytes(Path("/proc/meminfo")) >= 1_500 * 1024**2
        except (OSError, ValueError):
            return False

    def _session(self, name):
        import onnxruntime as ort

        if not self._memory_available():
            self.sessions.clear()
            raise RuntimeError("Perception memory budget is unavailable")
        if name not in self.sessions:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.enable_mem_pattern = False
            self.sessions[name] = ort.InferenceSession(str(self.assets / name), sess_options=options,
                                                      providers=["CPUExecutionProvider"])
        return self.sessions[name]

    def _face_samples(self, jpeg):
        import cv2
        import numpy as np

        if not self.capabilities()["face"] or not self._memory_available():
            return []
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return []
        with self.lock:
            if self.detector is None:
                self.detector = cv2.FaceDetectorYN.create(str(self.assets / "yunet.onnx"), "", (320, 320), 0.85, 0.3, 100)
                self.face_encoder = cv2.FaceRecognizerSF.create(str(self.assets / "sface.onnx"), "")
            height, width = image.shape[:2]
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(image)
            if faces is None:
                return []
            result = []
            for face in sorted(faces, key=lambda item: item[0])[:12]:
                if min(face[2:4]) < 48:
                    continue
                aligned = self.face_encoder.alignCrop(image, face)
                result.append(normalized_vector(self.face_encoder.feature(aligned)))
            return result

    def _voice_sample(self, pcm):
        import numpy as np
        import torch
        from torchaudio.compliance.kaldi import fbank

        if not self.capabilities()["voice"] or len(pcm) < 48_000 or not self._memory_available():
            return None
        samples = np.frombuffer(pcm[:960_000], dtype="<i2").astype(np.float32) / 32768
        if np.sqrt(np.mean(samples ** 2)) < 0.002:
            return None
        features = fbank(torch.from_numpy(samples)[None], num_mel_bins=80, dither=0, sample_frequency=16000)
        if features.shape[0] < 100:
            return None
        features -= features.mean(0, keepdim=True)
        with self.lock:
            session = self._session("campplus.onnx")
            return normalized_vector(session.run(None, {session.get_inputs()[0].name: features[None].numpy()})[0])

    def match(self, modality, vector):
        import numpy as np

        threshold, margin = self.THRESHOLDS[modality]
        if vector is None:
            return {"status": "unavailable"}
        with self.connection() as database:
            rows = database.execute("""SELECT person.id, person.name, sample.vector FROM sample
                JOIN person ON person.id=sample.person_id WHERE sample.modality=? AND sample.model=?""",
                                    (modality, self.MODELS[modality])).fetchall()
        scores = {}
        for row in rows:
            saved = np.frombuffer(row["vector"], dtype=np.float32)
            if saved.shape != vector.shape:
                continue
            similarity = float(saved @ vector)
            if row["id"] not in scores or similarity > scores[row["id"]][0]:
                scores[row["id"]] = (similarity, row["name"])
        ranked = sorted(scores.items(), key=lambda item: item[1][0], reverse=True)
        if ranked:
            person_id, (score, name) = ranked[0]
            second = ranked[1][1][0] if len(ranked) > 1 else -1.0
            if score >= threshold and score - second >= margin:
                return {"status": "candidate", "person_id": person_id, "name": name, "similarity": round(score, 3)}
            return {"status": "unknown", "best_similarity": round(score, 3)}
        return {"status": "unknown"}

    def observe_faces(self, observation, jpeg):
        try:
            if not self.capabilities()["face"] or not self._memory_available():
                return observation
            observation.faces = self._face_samples(jpeg)
            observation.face_status = "observed"
            observation.face_evidence = [{"index": index, **self.match("face", vector)}
                                         for index, vector in enumerate(observation.faces)]
            observation.captured_at = time.time()
        except Exception as error:
            logging.getLogger(__name__).warning("Face perception unavailable: %s", type(error).__name__)
            observation.face_status = "unavailable"
            observation.face_evidence = []
            observation.faces = []
        return observation

    def observe_voice(self, observation, pcm):
        try:
            observation.voice = self._voice_sample(pcm)
            observation.voice_evidence = self.match("voice", observation.voice)
        except Exception as error:
            logging.getLogger(__name__).warning("Voiceprint evidence unavailable: %s", type(error).__name__)
            observation.voice = None
            observation.voice_evidence = {"status": "unavailable"}
        return observation

    def enroll(self, observation, name, modalities, face_index=None):
        name = name.strip()
        if not name or len(name) > 100 or not modalities:
            raise ValueError("Supply the person's agreed name and modalities")
        samples = {}
        if "face" in modalities:
            if face_index is None and len(observation.faces) == 1:
                face_index = 0
            if type(face_index) is not int or not 0 <= face_index < len(observation.faces):
                raise ValueError("Select the observed face index or capture one clear face")
            samples["face"] = observation.faces[face_index]
        if "voice" in modalities:
            if observation.voice is None:
                raise ValueError("A sufficiently clear voiced utterance is needed for enrollment")
            samples["voice"] = observation.voice
        now = time.time()
        with self.connection() as database:
            person = database.execute("SELECT id FROM person WHERE normalized_name=?", (name.casefold(),)).fetchone()
            person_id = person["id"] if person else uuid4().hex
            if person is None:
                database.execute("INSERT INTO person VALUES (?,?,?,?)", (person_id, name, name.casefold(), now))
            for modality, vector in samples.items():
                database.execute("INSERT INTO sample(person_id,modality,model,vector,created) VALUES(?,?,?,?,?)",
                                 (person_id, modality, self.MODELS[modality], normalized_vector(vector).tobytes(), now))
                database.execute("""DELETE FROM sample WHERE person_id=? AND modality=? AND id NOT IN
                    (SELECT id FROM sample WHERE person_id=? AND modality=? ORDER BY created DESC LIMIT 12)""",
                                 (person_id, modality, person_id, modality))
        if "face" in samples:
            observation.face_evidence = [{"index": index, **self.match("face", vector)}
                                         for index, vector in enumerate(observation.faces)]
        if "voice" in samples:
            observation.voice_evidence = self.match("voice", observation.voice)
        return {"ok": True, "person_id": person_id, "name": name, "modalities": list(samples)}

    def _clip_image(self, jpeg):
        import numpy as np
        from PIL import Image, ImageOps

        image = Image.open(BytesIO(jpeg)).convert("RGB")
        image = ImageOps.fit(image, (224, 224), method=Image.Resampling.BICUBIC)
        pixels = np.asarray(image, dtype=np.float32) / 255
        pixels = (pixels - np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)) / np.array(
            [0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        with self.lock:
            session = self._session("clip-image.onnx")
            output = next((item.name for item in session.get_outputs() if "embed" in item.name), session.get_outputs()[0].name)
            return normalized_vector(session.run([output], {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0])

    def _clip_text(self, text):
        import numpy as np
        from tokenizers import Tokenizer

        with self.lock:
            if self.tokenizer is None:
                self.tokenizer = Tokenizer.from_file(str(self.assets / "clip-tokenizer.json"))
                self.tokenizer.enable_truncation(max_length=77)
                self.tokenizer.enable_padding(length=77, pad_id=49407, pad_token="<|endoftext|>")
            tokens = self.tokenizer.encode(text)
            session = self._session("clip-text.onnx")
            values = {"input_ids": np.asarray([tokens.ids], dtype=np.int64),
                      "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64)}
            inputs = {item.name: values[item.name] for item in session.get_inputs()}
            output = next((item.name for item in session.get_outputs() if "embed" in item.name), session.get_outputs()[0].name)
            return normalized_vector(session.run([output], inputs)[0])

    def remember(self, observation, description):
        people = observation.identified_people()
        scene = observation.scene_jpeg
        if not people and scene is None:
            return
        vector = None
        if scene and self.capabilities()["scene"]:
            try:
                vector = self._clip_image(scene).tobytes()
            except Exception as error:
                logging.getLogger(__name__).warning("Scene embedding unavailable: %s", type(error).__name__)
        with self.connection() as database:
            database.execute("INSERT INTO observation VALUES (?,?,?,?,?)",
                             (uuid4().hex, observation.captured_at, description[:1500], json.dumps(people), vector))

    def recall(self, query, limit=6):
        import numpy as np

        query = query.strip()[:500]
        embedding = None
        if query and self.capabilities()["scene"]:
            try:
                embedding = self._clip_text(query)
            except Exception as error:
                logging.getLogger(__name__).warning("Scene retrieval embedding unavailable: %s", type(error).__name__)
        words = set(re.findall(r"\w+", query.casefold()))
        maximum = max(1, min(12, limit))
        results = []
        with self.connection() as database:
            people = {row["id"]: row["name"] for row in database.execute("SELECT id,name FROM person")}
            for row in database.execute("SELECT * FROM observation ORDER BY occurred DESC"):
                names = [people[identity] for identity in json.loads(row["people"]) if identity in people]
                lexical = len(words & set(re.findall(r"\w+", (row["description"] + " " + " ".join(names)).casefold()))) / max(1, len(words))
                visual = None
                if embedding is not None and row["image_vector"]:
                    saved = np.frombuffer(row["image_vector"], dtype=np.float32)
                    if saved.shape == embedding.shape:
                        visual = float(saved @ embedding)
                if lexical or visual is not None or not query:
                    results.append({"description": row["description"], "people": names, "occurred_at": row["occurred"],
                                    "visual_similarity": round(visual, 3) if visual is not None else None,
                                    "score": max(lexical, visual or 0)})
                    results.sort(key=lambda item: (item["score"], item["occurred_at"]), reverse=True)
                    del results[maximum:]
        return {"ok": True, "results": results, "enrolled_people": list(people.values())}

    def forget(self, name):
        with self.connection() as database:
            person = database.execute("SELECT id FROM person WHERE normalized_name=?", (name.strip().casefold(),)).fetchone()
            if not person:
                return {"ok": True, "removed": False}
            database.execute("DELETE FROM person WHERE id=?", (person["id"],))
            for row in database.execute("SELECT id,people FROM observation").fetchall():
                ids = json.loads(row["people"])
                if person["id"] in ids:
                    ids.remove(person["id"])
                    database.execute("UPDATE observation SET people=? WHERE id=?", (json.dumps(ids), row["id"]))
        return {"ok": True, "removed": True}

    def close(self):
        with self.lock:
            self.sessions.clear()
            self.face_encoder = self.detector = self.tokenizer = None


if __name__ == "__main__":
    import sys
    prepare_assets(Path(sys.argv[1]))
