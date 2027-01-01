"""Persist settled voice history through the local adapter's episodic store."""

import json
from pathlib import PurePosixPath
from queue import Empty, Full, Queue
import re
import shlex
from threading import Event, Thread
import time
from uuid import uuid4

import httpx


def shell_action_forms(command):
    """Retain executable/flag shapes, never operands, stdin or inline scripts."""
    if not isinstance(command, str):
        return []
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return []
    forms = []
    current = []
    for token in tokens:
        if token.startswith("<<"):
            break
        if token and all(char in ";&|\n" for char in token):
            if current:
                forms.append(" ".join(current))
            current = []
        elif not current:
            name = PurePosixPath(token).name
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,31}", name):
                current = [name]
        elif re.fullmatch(r"(?:-[A-Za-z0-9]|--[a-z][a-z-]{0,23})", token) and len(current)<8:
            current.append(token)
    if current:
        forms.append(" ".join(current))
    return forms[:16]


class EpisodeRecorder:
    def __init__(self, tools, log, *, recorded_validation=False):
        self.tools = tools
        self.log = log
        self.recorded_validation = recorded_validation
        self.pending = Queue(maxsize=16)
        self.stop = Event()
        self.worker = Thread(target=self._write, name="phosphor-episodic-recording", daemon=True)

    def __enter__(self):
        status = self.tools.memory_status()
        if status.get("enabled") is not True:
            raise RuntimeError("the configured voice episode store is disabled")
        self.log(event="episodic_memory_ready", episodes=status.get("episodes", 0),
                 facts=status.get("facts", 0), cpu_embeddings=status.get("cpu_embeddings", False))
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join(timeout=5)

    def record(self, messages):
        transcript = messages[0]["content"]
        reply = " ".join(message["content"] for message in messages[1:]
                         if message["role"] == "assistant" and message.get("content"))
        receipts = []
        shell_receipts = []
        for message in messages[1:]:
            if message["role"] == "tool":
                receipt = json.loads(message["content"])
                entry = {"name": message["name"], "ok": receipt.get("status") == "ok"}
                result = receipt.get("data")
                if isinstance(result, dict):
                    # Keep the executor's source/verification evidence and
                    # compact verified effects, rather than raw output or secrets.
                    if message["name"] == "get_system_snapshot":
                        evidence = result
                    else:
                        evidence = {key: result[key] for key in ("executor_receipt", "mutation_receipt", "verification_receipt",
                                    "source_receipt", "task_evidence", "verified_effect", "action", "exit_code") if key in result}
                    if message["name"] == "shell" and type(result.get("exit_code")) is int:
                        forms = shell_action_forms(result.get("command"))
                        effect = result.get("effect_receipt") or {}
                        if not isinstance(effect, dict):
                            effect = {}
                        execution = {
                            "observed_command_forms": forms,
                            "intent": result.get("intent"), "exit_code": result["exit_code"],
                            "evidence_authority": result.get("evidence_authority"),
                            "filesystem_change_verified": effect.get("filesystem_change_verified") is True,
                        }
                        evidence["executor_receipt"] = execution
                        if entry["ok"] and result["exit_code"] == 0:
                            shell_receipts.append(execution)
                    if evidence and len(json.dumps(evidence, ensure_ascii=False)) <= 4000:
                        entry["evidence"] = evidence
                receipts.append(entry)
        # A reusable process is grounded in the ordered return receipts of an
        # actual episode. The learner can abstract from these bounded command
        # forms without retaining potentially sensitive operands or raw output.
        if shell_receipts and any(item["filesystem_change_verified"] for item in shell_receipts):
            # A composite shell invocation can perform and inspect a mutation
            # together. The executor's verified filesystem effect establishes
            # an observed process even without a separate verification call.
            # The sequence itself makes no claim about semantic task success.
            forms = [form for item in shell_receipts for form in item["observed_command_forms"]]
            observation = "Observed action sequence: " + "; ".join(forms)
            if forms and len(observation) <= 180:
                shell_receipts[-1]["procedure_observation"] = observation
                for receipt in receipts:
                    evidence = receipt.get("evidence", {})
                    if len(json.dumps(evidence,ensure_ascii=False)) > 4000:
                        evidence.pop("executor_receipt",None)
        if not transcript.strip():
            return
        try:
            episode_id = str(uuid4())
            episode = {"id": episode_id, "transcript": transcript[:16_384], "reply": reply[:18_000],
                       "tools": receipts[:32]}
            if self.recorded_validation:
                episode["recorded_validation"] = True
            self.pending.put_nowait(episode)
            self.log(event="episodic_memory_queued", activity_id=episode_id, pending=self.pending.qsize(),
                     completed_receipts=len(receipts))
        except Full:
            self.log(event="episodic_memory_write_failed", error_type="QueueFull")

    def _write(self):
        while not self.stop.is_set() or not self.pending.empty():
            try:
                episode = self.pending.get(timeout=0.25)
            except Empty:
                continue
            started = time.monotonic()
            self.log(event="episodic_memory_write_started", activity_id=episode["id"], phase="start",
                     pending=self.pending.qsize())
            try:
                if self.tools.remember_episode(episode).get("recorded") is not True:
                    raise ValueError("the episode store did not confirm the write")
            except (httpx.HTTPError, RuntimeError, ValueError) as error:
                self.log(event="episodic_memory_write_failed", activity_id=episode["id"], phase="end",
                         status="error", error_type=type(error).__name__, elapsed_s=time.monotonic()-started)
            else:
                self.log(event="episodic_memory_write_completed", activity_id=episode["id"], phase="end",
                         status="ok", elapsed_s=time.monotonic()-started)


def managed_prism_tools(base, root):
    """Record settled local Prism turns through the existing episode API."""
    from .preferences import memory_preferences
    from .runtime_observatory import publish_runtime_event

    class RecordingTools(base):
        recorder = None

        def __exit__(self, *args):
            try:
                if self.recorder is not None:
                    self.recorder.__exit__(*args)
            finally:
                super().__exit__(*args)

        def run_committed_turn(self, runtime, messages, **options):
            from training_suite.models.native_turn import NativeAssistantTurn
            from training_suite.sophon_runtime import NativeSpeechFailure, NativeToolResult

            retain = memory_preferences(root)["memory"]
            receipts = []
            reply = None
            for event in super().run_committed_turn(runtime, messages, **options):
                if retain:
                    if isinstance(event, NativeToolResult) and len(receipts) < 32:
                        receipts.append(event.as_message())
                    elif (isinstance(event, NativeAssistantTurn) and event.text and not event.calls
                          and event.disposition not in {"progress", "ignored"}):
                        reply = event.as_message()
                    elif isinstance(event, NativeSpeechFailure):
                        reply = None
                yield event
            cancelled = options.get("cancelled")
            if reply is None or (cancelled is not None and cancelled.is_set()) or not memory_preferences(root)["memory"]:
                return
            transcript = getattr(options.get("media"), "transcript_evidence", None)
            if not transcript and messages[-1].get("role") == "user":
                transcript = messages[-1].get("content")
            if not isinstance(transcript, str) or not transcript.strip():
                return
            if self.recorder is None:
                def log(**event):
                    publish_runtime_event(root, event)
                try:
                    self.recorder = EpisodeRecorder(self, log).__enter__()
                except (httpx.HTTPError, OSError, RuntimeError, ValueError) as error:
                    log(event="episodic_memory_write_failed", error_type=type(error).__name__)
                    return
            self.recorder.record([{"role": "user", "content": transcript}, *receipts, reply])

    return RecordingTools
