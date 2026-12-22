"""Model-bound, verified Neural Commit readouts for local conversational memory."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
from pathlib import Path
import re
import sqlite3
import time

from .control import read_json
from .preferences import read_preferences
from .runtime_observatory import publish_runtime_event

LOGGER = logging.getLogger(__name__)


def fingerprint(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def evidence_digest(fact):
    return "sha256:" + hashlib.sha256(json.dumps(fact, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def topics(predicate):
    return tuple(dict.fromkeys(word for word in re.findall(r"[a-z0-9]+", predicate.casefold()) if len(word) >= 3))


def is_procedure(fact):
    return "procedure" in topics(fact.get("predicate", ""))


def observed_procedure(source, context):
    """Represent an executed, verified action sequence as source-linked evidence."""
    if source.get("authority") != "tool_result":
        return None
    try:
        receipt = json.loads(source["text"])
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(receipt, dict):
        return None
    execution = receipt.get("executor_receipt", {})
    if (not isinstance(execution, dict) or receipt.get("tool") != "shell"
            or receipt.get("returned_ok") is not True or execution.get("exit_code") != 0
            or execution.get("filesystem_change_verified") is not True):
        return None
    forms = execution.get("observed_command_forms", [])
    method = execution.get("procedure_observation")
    if not method and isinstance(forms, list) and forms and all(isinstance(form, str) for form in forms):
        method = json.dumps(forms, ensure_ascii=False)
    if not isinstance(method, str) or not method or len(method) > 180 or method not in source["text"]:
        return None
    request = next((entry for entry in reversed(context) if entry.get("episode") == source.get("episode")
                    and entry.get("authority") in {"user_statement", "unattributed"}
                    and entry.get("modality") in {"speech", "text"} and entry.get("text")), None)
    if request is None:
        return None
    subject = request["text"].strip()[:160].rstrip()
    if len(request["text"].strip()) > 160 and " " in subject:
        subject = subject.rsplit(" ", 1)[0].rstrip()
    if not subject or subject not in request["text"]:
        return None
    return {"subject": subject, "predicate": "observed procedure", "object": method,
            "relation_type": "semantic", "epistemic_status": "explicit", "supersedes": [],
            "support": [{"event_id": source["event_id"], "quote": method},
                        {"event_id": request["event_id"], "quote": subject}]}


def reconcile_observed_procedures(store, facts):
    """Recover exact action observations from older source-linked interpretations."""
    recorded = {entry["event_id"] for fact in facts if fact.get("predicate") == "observed procedure"
                and fact.get("epistemic_status") == "explicit" for entry in fact.get("support", [])
                if entry.get("authority") == "tool_result"}
    sources = list(dict.fromkeys(entry["event_id"] for fact in facts if is_procedure(fact)
                                for entry in fact.get("support", []) if entry.get("authority") == "tool_result"
                                and entry["event_id"] not in recorded))
    for offset in range(0, len(sources), 16):
        for source in store.events(sources[offset:offset+16]):
            context = store.context([source["event_id"]], limit=8)
            procedure = observed_procedure(source, context)
            if procedure is not None:
                store.apply_encoding([source["event_id"]], {"facts": [procedure]},
                                     context_event_ids=[entry["event_id"] for entry in context], complete=False)


def procedure_similarity(query, fact):
    """Find a reusable method for a different instance of the same work."""
    if not is_procedure(fact):
        return 0.0
    common_words = {"the", "and", "for", "with", "from", "that", "this", "what", "when", "how", "your", "you", "into", "then", "can", "please", "procedure"}
    query_terms = set(topics(query)) - common_words
    method_terms = set(topics(fact["subject"] + " " + fact["object"])) - common_words
    overlap = len(query_terms & method_terms)
    if overlap < 2:
        return 0.0
    return overlap / (len(query_terms) * len(method_terms))**.5


def eligible_fact(fact):
    """Admit only explicit, source-linked text within the native readout's budget."""
    if fact.get("epistemic_status") != "explicit" or fact.get("valid_to") is not None:
        return False
    fields = [fact.get(key) for key in ("subject", "predicate", "object")]
    if not all(isinstance(value, str) and value.strip() and value.isascii() and value.isprintable() for value in fields):
        return False
    if max(map(len, fields)) > 180 or not topics(fields[1]):
        return False
    support = [entry for entry in fact.get("support", []) if isinstance(entry, dict)]
    matches = [entry for entry in support if fields[2].casefold() in str(entry.get("quote", "")).casefold()]
    if any(entry.get("provenance", {}).get("recorded_validation") is True for entry in support):
        return is_procedure(fact) and any(entry.get("authority") == "tool_result" for entry in matches)
    return bool(matches)


class NativeBridgeBackend:
    """Read a learned projector through the exact model's native tokenizer."""

    kind = "phosphor-gguf-projector-v1"

    def __init__(self, config, directory, *, native_decoder=None):
        self.config = config
        self.directory = directory
        self.origin = config["origin"]
        self.model = config["model_alias"]
        self.native_decoder = native_decoder

    def model_digest(self):
        from neural_commits_bridge.protocol import require, request_json

        model = Path(self.config["model"])
        require(fingerprint(model) == self.config["model_stat"], "Native model bytes may have changed", 409)
        if self.native_decoder is not None:
            # The fitting session has already verified the full GGUF digest.
            # Its own native vocabulary can qualify a readout without waking
            # a second copy of the same foundation on a unified-memory device.
            return self.config["model_sha256"]
        props = request_json(self.origin, "/props", timeout=4)
        require(props.get("model_alias") == self.model and Path(props["model_path"]).resolve() == model.resolve(),
                "Live native model binding changed", 409)
        return self.config["model_sha256"]

    def read(self, record, fields, *, question=None):
        import numpy as np
        from neural_commits_bridge.projector import consensus, sha_file
        from neural_commits_bridge.protocol import fields_of, require, request_json

        fields_of(fields)
        self.model_digest()
        identifier = record["projector"]
        path = self.directory / "projectors" / (identifier.removeprefix("sha256:") + ".npz")
        require(path.is_file() and path.stat().st_size < 64 * 1024**2 and sha_file(path) == identifier,
                "Learned projector digest differs", 409)
        with np.load(path, allow_pickle=False) as arrays:
            tokens = consensus(arrays["keys"], arrays["coefficients"], arrays["positions"], arrays["tokens"])
        if self.native_decoder is not None:
            decoded = self.native_decoder(tokens)
        else:
            decoded = request_json(self.origin, "/detokenize", {"tokens": tokens}, timeout=4)["content"]
        marker, separator, value = decoded.removesuffix("<|im_end|>").strip().partition(" ")
        status = {"VERIFIED": "verified", "UNVERIFIED": "reported"}.get(marker)
        require(separator and status == record["status"] and value == record["value"],
                "Learned token readout differs from its approved claim", 422)
        output = {"value": value, "status": status}
        return {field: output[field] for field in fields}


class NeuralMemory:
    def __init__(self, root: Path):
        self.root = root
        try:
            self.config = read_json(root / "neural-commits-runtime.json", {})
        except (OSError, ValueError):
            self.config = {}
        self.directory = root / "state/neural-commits" / self.config.get("binding", "unavailable")
        self.database = self.directory / "queue.sqlite3"

    def available(self):
        from .control import settings
        preferences = read_preferences(self.root)
        return bool(self.config and settings(self.root).get("model", "phosphor") == "phosphor"
                    and preferences.get("neural_memory", preferences.get("memory", False))
                    and Path(self.config["library"]).is_file())

    @contextmanager
    def connection(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        database = sqlite3.connect(self.database, timeout=5)
        database.row_factory = sqlite3.Row
        try:
            with database:
                database.execute("""CREATE TABLE IF NOT EXISTS learning (
                    fact_id TEXT PRIMARY KEY, fact TEXT NOT NULL, status TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1, scope TEXT, updated REAL NOT NULL, error TEXT
                )""")
                yield database
        finally:
            database.close()
            self.database.chmod(0o600)

    def enqueue(self, facts):
        if not self.available():
            return
        with self.connection() as database:
            for fact in facts:
                identifier = fact.get("fact_id")
                if not identifier:
                    continue
                if fact.get("valid_to") is not None:
                    database.execute("UPDATE learning SET active=0 WHERE fact_id=?", (identifier,))
                elif eligible_fact(fact):
                    database.execute("INSERT OR IGNORE INTO learning VALUES(?,?,?,1,NULL,?,NULL)",
                                     (identifier, json.dumps(fact, ensure_ascii=False), "pending", time.time()))

    def next_job(self):
        if not self.available():
            return None
        with self.connection() as database:
            facts = [json.loads(row["fact"]) for row in database.execute(
                "SELECT fact FROM learning WHERE active=1 AND status='pending' ORDER BY updated")]
            return next((fact for fact in facts if is_procedure(fact)), facts[0] if facts else None)

    def set_status(self, fact_id, status, *, scope=None, error=None):
        with self.connection() as database:
            database.execute("UPDATE learning SET status=?, scope=coalesce(?,scope),updated=?,error=? WHERE fact_id=?",
                             (status, scope, time.time(), error, fact_id))

    def status(self):
        if not self.available() or not self.database.exists():
            available = self.available()
            status = {"available": available, "ready": 0, "pending": 0}
            if not self.config:
                try:
                    reason = read_json(self.root / "neural-commits-unavailable.json", {}).get("reason")
                    if reason:
                        status["reason"] = reason
                except (OSError, ValueError):
                    pass
            return status
        try:
            with self.connection() as database:
                counts = {row[0]: row[1] for row in database.execute("SELECT status,count(*) FROM learning WHERE active=1 GROUP BY status")}
        except (OSError, sqlite3.Error):
            return {"available": False, "ready": 0, "pending": 0}
        return {"available": True, "ready": counts.get("ready", 0), "pending": counts.get("pending", 0),
                "failed": counts.get("failed", 0)}

    def procedure_catalog(self, limit=12):
        if not self.available() or not self.database.exists():
            return []
        try:
            with self.connection() as database:
                facts = [json.loads(row["fact"]) for row in database.execute(
                    "SELECT fact FROM learning WHERE active=1 AND status='ready' ORDER BY updated DESC")]
        except (OSError, sqlite3.Error, ValueError):
            return []
        return [{"subject": fact["subject"], "predicate": fact["predicate"]} for fact in facts if is_procedure(fact)][:limit]

    def bridge(self, *, create=False, native_decoder=None):
        from neural_commits_bridge.store import Store

        backend = NativeBridgeBackend(self.config, self.directory, native_decoder=native_decoder)
        home = self.directory / "bridge"
        if create and not home.exists():
            return Store.init_backend(home, backend=backend, port=18217)
        return Store(home, backend=backend)

    def recall(self, query):
        if not self.available() or not self.database.exists() or not (self.directory / "bridge").is_dir():
            return []
        try:
            from neural_commits.fact_head import Scope
            with self.connection() as database:
                rows = database.execute("SELECT fact,scope FROM learning WHERE active=1 AND status='ready' ORDER BY updated DESC").fetchall()
        except (ImportError, OSError, sqlite3.Error):
            return []
        matches = {}
        procedures = {}
        for row in rows:
            fact = json.loads(row["fact"])
            if Scope(fact["subject"], topics(fact["predicate"])).matches(query):
                matches.setdefault(row["scope"], []).append(fact)
            elif (similarity := procedure_similarity(query, fact)) >= .15:
                procedures.setdefault(row["scope"], []).append((similarity, fact))
        if len(matches) > 1:
            return []
        selected = [(scope, candidates, "exact_scope") for scope, candidates in matches.items()]
        if not selected:
            ranked = sorted(procedures.items(), key=lambda item: max(pair[0] for pair in item[1]), reverse=True)
            selected = [(scope, [pair[1] for pair in candidates], "related_procedure") for scope, candidates in ranked[:2]]
        result = []
        for scope, candidates, match in selected:
            if readout := self.read_scope(scope, candidates, match):
                result.append(readout)
        return result

    def read_scope(self, scope, candidates, match):
        started = time.monotonic()
        try:
            store = self.bridge()
            revision, claim = store.resolve(scope)
            fact = next((item for item in candidates if claim["source"] == "episodic:" + item["fact_id"]
                         and claim["evidence_digest"] == evidence_digest(item)), None)
            if fact is None:
                # An approved revision whose source is no longer active must
                # never supply stale knowledge to a subsequent session.
                return None
            result = store.backend.read(claim, ["value", "status"])
            publish_runtime_event(self.root, {"event": "neural_memory_recalled", "status": "ok", "reason": match,
                "fact_id": fact["fact_id"], "source_event_ids": [item["event_id"] for item in fact.get("support", [])],
                "elapsed_s": round(time.monotonic()-started, 4)})
            return {**result, "subject": fact["subject"], "predicate": fact["predicate"], "source": claim["source"],
                     "revision": revision["head"], "evidence_digest": claim["evidence_digest"],
                     "match": match, "provenance": "qualified learned token readout"}
        except Exception as error:
            LOGGER.warning("Neural readout unavailable: %s", type(error).__name__)
            publish_runtime_event(self.root, {"event": "neural_memory_recalled", "status": "error", "error_type": type(error).__name__})
            return None


def wait_for_learning(root, cancelled=None):
    """Wait for a terminated idle CPU learner before admitting a wake request."""
    import fcntl

    path = root / "state/neural-learning.lock"
    if not path.exists():
        return True
    deadline = time.monotonic() + 10
    with path.open("a") as stream:
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled.is_set():
                return False
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                return True
            except BlockingIOError:
                time.sleep(.05)
    raise RuntimeError("The idle native learner has not released its memory yet")


def start_idle_learning(root, memory_service, owner, budget, foreground_idle, *, encoding_pause=None, state=None):
    """Fit a bounded claim on CPU only during the existing idle-memory window."""
    import fcntl
    import os
    import subprocess
    import urllib.request
    from threading import Event, Thread
    from scripts.context_size import HOST_MEMORY_RESERVE, MIB, available_host_bytes

    memory = NeuralMemory(root)
    if not memory.config:
        return
    stop = memory_service._stop
    state = state if state is not None else root / "state"
    encoding_pause = encoding_pause if encoding_pause is not None else Event()
    try:
        sleep_seconds = int(os.environ.get("PHOSPHOR_NEURAL_IDLE_SLEEP_SECONDS", "0"))
    except ValueError:
        sleep_seconds = 0

    def idle():
        return not stop.is_set() and foreground_idle() and budget.can_start()

    def encoding_active():
        with memory_service._lock:
            return memory_service._active_cancel is not None

    def headroom_ready(reserve):
        if encoding_active() or (state / "dreaming.active").exists() or available_host_bytes(Path("/proc/meminfo")) < reserve:
            return False
        if sleep_seconds <= 0:
            return True
        # The pinned server serves /props from cached metadata while sleeping.
        # Available RAM alone can look adequate during an in-progress reload;
        # require actual released backplane state on constrained deployments.
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(memory.config["origin"] + "/props", timeout=1) as response:
                return json.load(response).get("is_sleeping") is True
        except (OSError, ValueError, TypeError):
            return False

    def work():
        waiting = False
        while not stop.wait(5):
            if not memory.available() or not idle():
                continue
            try:
                current = memory_service._scope("device-owner", create=False)
                if current is not None:
                    with current.lock:
                        if not current.closed:
                            facts = current.store.facts(limit=128, active_only=False)
                            reconcile_observed_procedures(current.store, facts)
                            memory.enqueue(current.store.facts(limit=128, active_only=False))
                fact = memory.next_job()
                if not fact:
                    continue
                reserve = Path(memory.config["model"]).stat().st_size + 2 * 1024**3
                if available_host_bytes(Path("/proc/meminfo")) < reserve and sleep_seconds <= 0:
                    if not waiting:
                        publish_runtime_event(root, {"event": "neural_learning_waiting", "reason": "memory_pressure"})
                    waiting = True
                    continue
                encoding_pause.set()
                try:
                    with (state / "neural-learning.lock").open("a") as gate:
                        fcntl.flock(gate.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        # Coordinate the whole release interval with the context
                        # growth watchdog. Its slot queries otherwise reset the
                        # server's idle sleep timer before memory is released.
                        # New foreground speech breaks the wait via idle().
                        deadline = None
                        if not headroom_ready(reserve):
                            publish_runtime_event(root, {"event": "neural_learning_waiting", "reason": "idle_backplane_memory" if sleep_seconds else "encoding_active",
                                                         "required_bytes": reserve, "available_bytes": available_host_bytes(Path("/proc/meminfo"))})
                        while idle() and not headroom_ready(reserve):
                            if encoding_active():
                                deadline = None
                            elif deadline is None:
                                deadline = time.monotonic() + max(55, sleep_seconds + 60)
                            elif time.monotonic() >= deadline:
                                break
                            stop.wait(.25)
                        if not idle() or not headroom_ready(reserve):
                            waiting = True
                            continue
                        waiting = False
                        started = time.monotonic()
                        activity = hashlib.sha256((fact["fact_id"] + str(started)).encode()).hexdigest()[:24]
                        publish_runtime_event(root, {"event": "neural_learning_started", "phase": "start", "activity_id": activity,
                                                     "available_bytes": available_host_bytes(Path("/proc/meminfo"))})
                        config = memory.config
                        code = root / "current"
                        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1",
                                       "PYTHONPATH": os.pathsep.join(str(item) for item in (code, config["source"], config["tools"], config["bridge"]))}
                        log = memory.directory / "worker.log"
                        if log.exists() and log.stat().st_size > 4 * 1024**2:
                            log.replace(log.with_suffix(".previous"))
                        interrupted = False
                        with log.open("ab") as stream:
                            process = subprocess.Popen([config["voice_python"], str(code / "scripts/neural_commit_worker.py"), str(root)],
                                                       env=environment, stdout=stream, stderr=stream, pass_fds=(gate.fileno(),))
                            try:
                                while process.poll() is None:
                                    if (stop.wait(.25) or not foreground_idle() or budget.should_suspend()
                                            or available_host_bytes(Path("/proc/meminfo")) < HOST_MEMORY_RESERVE + 512 * MIB):
                                        interrupted = True
                                        break
                            finally:
                                if process.poll() is None:
                                    process.terminate()
                                    try:
                                        process.wait(timeout=3)
                                    except subprocess.TimeoutExpired:
                                        process.kill()
                                        process.wait()
                finally:
                    encoding_pause.clear()
                budget.record_work(started)
                if not interrupted and process.returncode:
                    # Import/startup failures can precede the worker's own queue update.
                    with memory.connection() as database:
                        database.execute("UPDATE learning SET status='failed',error=? WHERE fact_id=? AND status='pending'",
                                         (f"worker_exit_{process.returncode}", fact["fact_id"]))
                publish_runtime_event(root, {"event": "neural_learning_finished", "phase": "end", "activity_id": activity,
                    "status": "interrupted" if interrupted else "ok" if process.returncode == 0 else "error",
                    "elapsed_s": round(time.monotonic()-started, 3)})
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                LOGGER.warning("Neural learning deferred: %s", type(error).__name__)

    Thread(target=work, name="phosphor-neural-learning", daemon=True).start()
