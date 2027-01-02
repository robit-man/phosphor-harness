"""Run the portal's durable workers on the resident Prism text backplane."""

from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time

from .context_compaction import compact_receipt_bodies
from .control import read_json, write_file
from .runtime_observatory import publish_runtime_event
from .task_inference import TaskInference


TASK_STORE = "native-voice-tasks.json"
TASK_READINESS = "native-voice-tasks.ready.json"
_LEASE_REFRESH_SECONDS = 15


def _renew_task_lease(store, task_id, owner):
    def renew(ledger):
        for record in ledger["tasks"]:
            if (record.get("task_id") == task_id and record.get("owner") == owner
                    and record.get("status") == "running"):
                record["lease_until"] = time.time() + 60
                return True
        return False

    return store._mutate(renew)


def _task_prompt(messages, tools, *, tool_required):
    from training_suite.sophon_runtime import _with_system_notice

    # The resident task decoder accepts structured observations. Browser
    # receipts can also carry an optional visual frame in a separate message.
    messages = [
        {"role": message["role"], "content": (
            "<computer_visual_evidence>Screenshot pixels are unavailable to this worker. "
            "Use structured tool receipts for screen state and targets.</computer_visual_evidence>"
        )} if message.get("images") else message
        for message in messages
    ]
    messages = compact_receipt_bodies(messages, tools, 12_000)
    clock = datetime.now().astimezone().isoformat(timespec="seconds")
    guidance = f"The device's current local time at this step is {clock}."
    if tool_required:
        guidance += " Use a listed native tool for the next step in the current task."
    return _with_system_notice(messages, None, guidance)[0]


def _task_message(turn):
    from training_suite.models.native_turn import NativeAssistantFormatError
    from training_suite.sophon_runtime import _ROLE_MARKUP

    if any(_ROLE_MARKUP.search(key) for call in turn.calls for key in call.arguments):
        raise NativeAssistantFormatError("Native control markup appeared in a tool parameter name.")
    return turn.as_message()


def _process_start(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def prism_task_worker_ready(state):
    try:
        marker = read_json(state / TASK_READINESS, {})
        pid = marker.get("pid") if isinstance(marker, dict) else None
        if type(pid) is not int or pid <= 0:
            return False
        return marker.get("start") == _process_start(pid)
    except (OSError, IndexError, ValueError):
        return False


def _task_modules(installed_root):
    installed = read_json(installed_root / "installed.json", {})
    checkout = Path(installed["sources"]) / "qwen_omni_adapters"
    sys.path.insert(0, str(checkout))
    try:
        worker = importlib.import_module("harness.background_agent")
        store = importlib.import_module("portal.background_tasks")
    finally:
        sys.path.remove(str(checkout))
    if any(not Path(module.__file__).resolve().is_relative_to(checkout.resolve()) for module in (worker, store)):
        raise ImportError("Prism durable tasks require the pinned portal and worker sources")
    return worker, store.BackgroundTaskStore


class PrismTaskService:
    def __init__(self, root, backplane, settings, *, workers=2):
        self.root = root
        self.settings = settings
        self.workers = workers
        self.admission = TaskInference()
        self._task_complete = backplane.complete_turn
        for name in ("complete_turn", "_conversation_assessment", "prepare_conversation_media",
                     "observe_camera", "locate_screen_control", "conversation_visual"):
            method = getattr(backplane, name, None)
            if callable(method):
                setattr(backplane, name, self.admission.foreground(method))

    @contextmanager
    def running(self):
        from .native_recovery import _BUDGET_ERROR
        from training_suite.models.qwen4_audio_backplane import TURN_REASONING
        from training_suite.models.native_turn import NativeAssistantFormatError
        from training_suite.sophon_acoustic_websocket import read_acoustic_token

        worker_module, store_type = _task_modules(self.root)
        token_file = Path(self.settings["token_file"])
        token = read_acoustic_token(token_file)
        owner_session = sha256(b"omni-voice-session\0" + token.encode()).hexdigest()
        task_state = token_file.parent
        store = store_type(task_state / TASK_STORE)
        marker = task_state / TASK_READINESS
        service = self

        class ResidentWorker(worker_module.BackgroundAgent):
            task_id = None

            def _require_claim(self):
                if self.stop.is_set() or (self.task_id and not _renew_task_lease(self.store, self.task_id, self.owner)):
                    raise worker_module._ForegroundPreempted("The task no longer has this worker's lease")

            def _execute(self, task):
                finished = Event()
                self.task_id = task["task_id"]

                def refresh():
                    while not finished.wait(_LEASE_REFRESH_SECONDS) and not self.stop.is_set():
                        if not _renew_task_lease(self.store, task["task_id"], self.owner):
                            return

                heartbeat = Thread(target=refresh, name="prism-task-lease", daemon=True)
                heartbeat.start()
                try:
                    return super()._execute(task)
                finally:
                    finished.set()
                    heartbeat.join(timeout=1)
                    self.task_id = None

            def _post(self, path, payload):
                self._require_claim()
                return super()._post(path, payload)

            def _chat(self, payload):
                self._require_claim()
                tools = payload.get("tools") or []
                messages = _task_prompt(
                    payload["messages"], tools, tool_required=bool(tools and payload.get("tool_choice") == "required"),
                )
                with service.admission.background(self.stop) as cancelled:
                    if cancelled.is_set():
                        raise worker_module._ForegroundPreempted("Task decoder is stopping")
                    reasoning = TURN_REASONING.set("low" if payload.get("think") else "off")
                    try:
                        turn = service._task_complete(
                            messages, media=None, tools=tools, audio_index=None,
                            max_new_tokens=payload["options"]["num_predict"], cancelled=cancelled,
                            trace_decode=lambda timing: publish_runtime_event(service.root, {
                                "event": "background_task_decode", "channel": "INFERENCE", "task_id": self.task_id,
                                **{key: timing[key] for key in ("prompt_tokens", "generated_tokens", "stop_reason")
                                   if key in timing},
                            }),
                        )
                        message = _task_message(turn) if turn is not None else None
                    except NativeAssistantFormatError as error:
                        raise worker_module._MalformedToolCall(str(error)) from error
                    except RuntimeError as error:
                        if str(error) != _BUDGET_ERROR:
                            raise
                        raise worker_module._MalformedToolCall(
                            "The native draft exhausted its output budget. Choose one smaller, complete action."
                        ) from error
                    finally:
                        TURN_REASONING.reset(reasoning)
                    if cancelled.is_set() or message is None:
                        raise worker_module._ForegroundPreempted("Task decoder yielded to live speech")
                return {"message": message, "done": True}

        def announce(event, task):
            publish_runtime_event(self.root, {
                "event": event, "channel": "TASKS", "task_id": task.get("task_id"),
                "status": task.get("status"), "stage": task.get("current_stage"),
            })

        workers = []
        try:
            for _ in range(self.workers):
                agent = ResidentWorker(
                    store=store, portal_url=self.settings["url"], token=token, portal_session_id=owner_session,
                    model="prism-native", foreground_active=self.admission.live, stop=Event(),
                    on_complete=lambda task: announce("background_task_finished", task),
                    on_progress=lambda task: announce("background_task_progress", task),
                    manage_execute_audit=False,
                )
                agent.start()
                workers.append(agent)
            identity = {"pid": os.getpid(), "start": _process_start(os.getpid())}
            write_file(marker, json.dumps(identity) + "\n")
            yield
        finally:
            for agent in workers:
                agent.stop.set()
            self.admission.cancel_background()
            for agent in workers:
                agent.close()
            if (status := read_json(marker, {})).get("pid") == os.getpid():
                marker.unlink(missing_ok=True)
