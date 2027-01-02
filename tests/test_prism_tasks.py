from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from threading import Event

from sophon_harness.task_inference import TaskInference


def test_tool_portal_can_load_task_state_without_native_decoder_dependencies(tmp_path):
    from portal import app as adapter_app

    adapter = Path(adapter_app.__file__).resolve().parent.parent
    subprocess.run([sys.executable, "-c", """
import sys
from pathlib import Path
from importlib.abc import MetaPathFinder

class PortalWithoutDecoder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "training_suite" or fullname.startswith("training_suite."):
            raise ModuleNotFoundError("the tool portal has no native decoder package")

sys.meta_path.insert(0, PortalWithoutDecoder())
from harness.location import BrowserLocationProvider
from sophon_harness.portal_server import make_app
BrowserLocationProvider.start = lambda self: None
state = Path(sys.argv[2])
make_app(Path(sys.argv[1]), state, state, enable_camera=False, episodic_memory=False)
""", str(adapter), str(tmp_path)], check=True, timeout=20)


def test_durable_task_prompt_carries_the_actual_device_date(monkeypatch):
    from sophon_harness import prism_tasks

    actual = datetime(2027, 1, 1, 17, 0, tzinfo=timezone(timedelta(hours=-8)))

    class DeviceClock:
        @staticmethod
        def now():
            return actual

    monkeypatch.setattr(prism_tasks, "datetime", DeviceClock)
    request = {"role": "user", "content": "Write today's date in the report."}
    prompt = prism_tasks._task_prompt([request], [], tool_required=False)
    assert prompt[-1] == request
    assert actual.astimezone().isoformat(timespec="seconds") in prompt[0]["content"]


def test_durable_worker_rejects_control_markup_in_native_parameter_names():
    import pytest
    from sophon_harness.prism_tasks import _task_message
    from training_suite.models.native_turn import NativeAssistantFormatError, NativeAssistantTurn, NativeToolCall

    malformed = NativeAssistantTurn("", (
        NativeToolCall("one", "terminal_session", {"action>create\n</parameter": "<parameter=command>"}),
    ))
    with pytest.raises(NativeAssistantFormatError):
        _task_message(malformed)

    text = "Example syntax: <parameter=action>."
    valid = NativeAssistantTurn("", (NativeToolCall("two", "workspace_file", {"content": text}),))
    assert _task_message(valid) == valid.as_message()


def test_task_prompt_keeps_browser_receipt_when_visual_pixels_are_unavailable():
    from sophon_harness.prism_tasks import _task_prompt

    receipt = {"role": "tool", "content": '{"url":"https://example.org/","title":"Example"}'}
    frame = {"role": "user", "content": "Inspect the screenshot.", "images": [{"data": "pixels"}]}
    prompt = _task_prompt([{"role": "system", "content": "Work on the task."}, receipt, frame],
                          [], tool_required=False)
    assert receipt in prompt
    assert all("images" not in message for message in prompt)
    assert "Screenshot pixels are unavailable" in prompt[-1]["content"]
    assert frame["images"] == [{"data": "pixels"}]


def test_live_speech_preempts_a_task_decode_and_allows_it_to_continue():
    admission = TaskInference()
    stop = Event()
    live_started = Event()
    release_live = Event()
    task_started = Event()
    second_called = Event()

    def first_task():
        with admission.background(stop) as cancelled:
            task_started.set()
            assert cancelled.wait(2)

    @admission.foreground
    def live():
        live_started.set()
        assert release_live.wait(2)

    def next_step():
        second_called.set()
        with admission.background(stop) as cancelled:
            return cancelled.is_set()

    with ThreadPoolExecutor(max_workers=3) as workers:
        first = workers.submit(first_task)
        assert task_started.wait(2)
        speaking = workers.submit(live)
        assert live_started.wait(2)
        first.result(timeout=2)
        following = workers.submit(next_step)
        assert second_called.wait(2)
        assert not following.done()
        release_live.set()
        speaking.result(timeout=2)
        assert following.result(timeout=2) is False
    assert not admission.live.is_set()


def test_live_task_controls_and_task_local_leases_share_durable_state(tmp_path, monkeypatch):
    from harness.location import BrowserLocationProvider
    from portal import app as adapter_app
    from portal.background_tasks import BackgroundTaskStore
    from sophon_harness.portal_server import make_app
    from sophon_harness.prism_tasks import TASK_STORE

    monkeypatch.setattr(BrowserLocationProvider, "start", lambda self: None)
    adapter = Path(adapter_app.__file__).resolve().parent.parent
    state = tmp_path / "state"
    state.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    app = make_app(adapter, state, workspace, enable_camera=False, episodic_memory=False)
    token = (state / "portal.token").read_text().strip()
    owner = sha256(b"omni-voice-session\0" + token.encode()).hexdigest()
    headers = {"Authorization": "Bearer " + token}
    path = "/api/tools/background_task/call"
    voice = app.test_client()
    voice.set_cookie("omni_portal_session", owner)
    other = app.test_client()
    other.set_cookie("omni_portal_session", "separate-test-user")
    assert other.post(path, headers=headers, json={"action": "list"}).status_code == 403

    initial = voice.post(path, headers=headers, json={
        "action": "start", "objective": "Build a page with two sourced records.",
        "completion_criteria": "A local page contains both records.",
    }).get_json()["result"]
    assert initial["accepted"] is True
    assert initial["status"] == "pending"
    assert initial["worker_ready"] is False
    following = voice.post(path, headers=headers, json={
        "action": "start", "objective": "Organize the requested report.", "independent": True,
    }).get_json()["result"]
    store = BackgroundTaskStore(state / TASK_STORE)
    assert store.claim_next("worker-a")["task_id"] == initial["task_id"]
    assert store.claim_next("worker-b")["task_id"] == following["task_id"]
    assert store.claim_next("worker-c") is None

    guidance = voice.post(path, headers=headers, json={
        "action": "update", "task_id": initial["task_id"], "guidance": "Use a light theme.",
    }).get_json()["result"]
    assert guidance["accepted"] is True
    assert "Use a light theme." in str(store.get(initial["task_id"])["guidance"])
    assert "guidance" not in store.get(following["task_id"])
    assert store.release_owner("worker-a") == 1
    reopened = BackgroundTaskStore(state / TASK_STORE)
    resumed = reopened.claim_next("restarted-worker")
    assert resumed["task_id"] == initial["task_id"]
    assert "Use a light theme." in str(resumed["guidance"])
    observations = voice.get("/api/harness/resources", headers=headers).get_json()["observations"]
    assert {task["task_id"] for task in observations["background_tasks"]["recent"]} == {
        initial["task_id"], following["task_id"],
    }


def test_installed_prism_workers_share_an_owner_but_keep_task_local_sessions(tmp_path, monkeypatch):
    from harness.background_agent import BackgroundAgent, _background_portal_session, _background_step_token_limit
    from portal import app as adapter_app
    from sophon_harness.portal_server import read_token
    from sophon_harness.prism_tasks import PrismTaskService, prism_task_worker_ready

    monkeypatch.delenv("OMNI_BACKGROUND_STEP_TOKENS", raising=False)
    adapter = Path(adapter_app.__file__).resolve().parent.parent
    (tmp_path / "installed.json").write_text(json.dumps({"sources": str(adapter.parent)}))
    token_file = tmp_path / "portal.token"
    token = read_token(token_file, create=True)
    expected = sha256(b"omni-voice-session\0" + token.encode()).hexdigest()
    sessions = []
    output_budgets = []
    initialize = BackgroundAgent.__init__

    def record_session(agent, **options):
        initialize(agent, **options)
        sessions.append(agent._portal_session_seed)
        output_budgets.append([_background_step_token_limit(
            agent.step_token_limit, tools, 16_384, allow_expansion=not agent._step_token_limit_explicit,
        ) for tools in (["tool_search"], ["workspace_file"])])

    monkeypatch.setattr(BackgroundAgent, "__init__", record_session)

    class IdleBackplane:
        def complete_turn(self, *_args, **_options):
            raise AssertionError("An empty task queue must not invoke inference")

    service = PrismTaskService(tmp_path, IdleBackplane(), {
        "url": "http://127.0.0.1:9", "token_file": token_file,
    })
    with service.running():
        assert prism_task_worker_ready(tmp_path)
        assert sessions == [expected, expected]
        assert all(discovery < writing == 3_072 for discovery, writing in output_budgets)
        assert _background_portal_session(sessions[0], "task-a") == _background_portal_session(sessions[1], "task-a")
        assert _background_portal_session(sessions[0], "task-a") != _background_portal_session(sessions[1], "task-b")
    assert not prism_task_worker_ready(tmp_path)


def test_task_lease_renewal_preserves_progress_and_respects_owner(tmp_path, monkeypatch):
    from portal.background_tasks import BackgroundTaskStore
    from sophon_harness import prism_tasks

    store = BackgroundTaskStore(tmp_path / prism_tasks.TASK_STORE)
    clock = [10.0]
    monkeypatch.setattr(prism_tasks.time, "time", lambda: clock[0])
    task_id = store.create("Run the slow build.")["task_id"]
    first = store.claim_next("worker-a")
    assert first["task_id"] == task_id
    clock[0] = 55.0
    assert not prism_tasks._renew_task_lease(store, task_id, "worker-b")
    assert prism_tasks._renew_task_lease(store, task_id, "worker-a")
    clock[0] = 80.0
    assert store.claim_next("worker-b") is None
    current = store.get(task_id)
    assert current["round"] == first["round"]
    assert current["progress"] == first["progress"]
    assert store.release_owner("worker-a") == 1
    assert not prism_tasks._renew_task_lease(store, task_id, "worker-a")
    assert store.claim_next("worker-b")["task_id"] == task_id
