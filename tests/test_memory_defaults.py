from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest

from scripts.prune_runtime_cache import prune
from scripts.run_prism_backend import advertised_prism_system_message, compact_live_prompt, compact_round_prompt
from sophon_harness import control, preferences
from sophon_harness.dmn import DefaultModeNetwork
from sophon_harness.episode_recording import managed_prism_tools


@pytest.mark.parametrize(("profile", "explicit", "expected"), [
    ({}, {}, (True, True, True)),
    ({"episodic_memory": False}, {}, (False, True, False)),
    ({}, {"memory": False, "neural_memory": True, "perception_memory": False}, (False, False, True)),
    ({"episodic_memory": False}, {"memory": True}, (True, True, True)),
])
def test_memory_defaults_match_voice_launcher_and_preferences(tmp_path, profile, explicit, expected):
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    preferences.save_preferences(tmp_path, explicit, restart=False)
    resolved = preferences.memory_preferences(tmp_path, profile)
    assert tuple(resolved[name] for name in ("memory", "perception_memory", "neural_memory")) == expected
    assert preferences.voice_profile(tmp_path, profile)["episodic_memory"] == expected[0]
    output = subprocess.check_output(
        [sys.executable, "-m", "sophon_harness.preferences", str(tmp_path), str(profile_path)], text=True,
    )
    assert output.splitlines()[3] == ("yes" if expected[0] else "no")
    assert preferences.read_preferences(tmp_path) == explicit


def test_prism_system_message_is_bound_and_applies_to_next_generation(tmp_path, monkeypatch):
    root = tmp_path
    state = root / "state"
    state.mkdir()
    token = root / "portal.token"
    token.touch()
    (state / "managed-prism-backend.json").write_text(json.dumps({
        "runtime_managed": True, "portal_service": "phosphor-prism-portal.service",
    }))
    selection = {"model": "prism", "prism": {"url": "ws://127.0.0.1:19695/acoustic", "token_file": str(token)}}
    (root / "selection.json").write_text(json.dumps(selection))
    default = "Speak concisely."
    managed = advertised_prism_system_message(root, {"system_prompt": default}, 19695, token)
    assert preferences.prism_system_message(root) == default
    base = [{"role": "system", "content": compact_live_prompt(default) + "\n\nNative delivery context."},
            {"role": "user", "content": "Hello."}]

    def message():
        return compact_round_prompt(base, [], 1, personality_root=root, managed_system_message=managed)[0]["content"]

    assert message() == base[0]["content"]
    preferences.save_preferences(root, {"prism_system_prompt": "Speak calmly."}, restart=False)
    assert message().endswith("Speak calmly.\n\nNative delivery context.")
    assert "Speak concisely." not in message()
    preferences.save_preferences(root, {"prism_system_prompt": None}, restart=False)
    assert message() == base[0]["content"]

    calls = []
    monkeypatch.setattr(preferences, "systemctl", lambda *args: calls.append(args))
    preferences.save_preferences(root, {"memory": False})
    assert calls == [("try-restart", "phosphor-prism-portal.service")]
    selection["prism"]["url"] = "ws://127.0.0.1:19696/acoustic"
    (root / "selection.json").write_text(json.dumps(selection))
    assert preferences.prism_system_message(root) is None


def test_managed_prism_records_only_settled_turns_with_caller_text(tmp_path):
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeSpeechFailure

    class FakeTools:
        def __init__(self):
            self.saved = []
            self.events = []
            self.closed = False

        def __exit__(self, *_):
            self.closed = True

        def run_committed_turn(self, *_args, **_kwargs):
            yield from self.events

        def memory_status(self):
            return {"enabled": True}

        def remember_episode(self, episode):
            self.saved.append(episode)
            return {"recorded": True}

    fake = managed_prism_tools(FakeTools, tmp_path)()
    try:
        audio = SimpleNamespace(transcript_evidence="The bike is in the garage.")
        messages = [{"role": "user", "content": ""}]
        reply = NativeAssistantTurn("I’ll remember where it is.", ())
        fake.events = [reply]
        assert list(fake.run_committed_turn(None, messages, media=audio, cancelled=Event())) == [reply]
        fake.events = [reply, NativeSpeechFailure("Playback failed.")]
        list(fake.run_committed_turn(None, messages, media=audio))
        fake.events = [reply]
        list(fake.run_committed_turn(None, messages))
        preferences.save_preferences(tmp_path, {"memory": False}, restart=False)
        list(fake.run_committed_turn(None, messages, media=audio))
    finally:
        fake.__exit__()
    assert fake.closed
    assert len(fake.saved) == 1
    assert fake.saved[0]["transcript"] == audio.transcript_evidence
    assert fake.saved[0]["reply"] == reply.text


def test_upgrade_keeps_portal_recall_and_dmn_state(tmp_path, monkeypatch):
    from harness.location import BrowserLocationProvider
    from portal import app as adapter_app
    from sophon_harness.portal_server import make_app

    monkeypatch.setattr(BrowserLocationProvider, "start", lambda self: None)
    monkeypatch.setattr("sophon_harness.tray_reload.reload_running_trays", lambda root: None)
    adapter = Path(adapter_app.__file__).resolve().parent.parent
    state = tmp_path / "state"
    workspace = state / "workspace"
    workspace.mkdir(parents=True)
    releases = [tmp_path / "releases" / f"0.4.{i}" for i in range(1, 6)]
    for release in releases:
        release.mkdir(parents=True)
    control.install_desktop(tmp_path, releases[0], tmp_path / "config", "0.4.1", [])

    def client_and_memory():
        app = make_app(adapter, state, workspace, enable_camera=False)
        client = app.test_client()
        token = (state / "portal.token").read_text().strip()
        digest = sha256(b"omni-voice-session\0" + token.encode()).hexdigest()
        client.set_cookie("omni_portal_session", digest)
        client.environ_base["HTTP_AUTHORIZATION"] = "Bearer " + token
        return client, app.extensions["episodic_memory"]

    before, memory = client_and_memory()
    try:
        body = {"id": str(uuid4()), "transcript": "The greenhouse valve uses a square handle.",
                "reply": "I’ll keep that detail.", "tools": []}
        assert before.post("/api/harness/memory", json=body).status_code == 201
    finally:
        memory.close()
    archive = state / "dmn.json"
    dmn = DefaultModeNetwork(archive)
    packet = dmn.begin([{"id": "fact", "knowledge": body["transcript"]}])
    dmn.complete(packet, {"reflection": "The handle shape identifies the valve.",
                          "association": "The handle may distinguish greenhouse fittings.",
                          "assessment": "The source supplies a shape.", "source_ids": ["fact"],
                          "progress_estimate": 0, "challenges": []})

    preferences.save_preferences(tmp_path, {"perception_memory": False}, restart=False)
    control.install_desktop(tmp_path, releases[-1], tmp_path / "config", "0.4.5", ["--update-install"])
    retired, _ = prune(tmp_path, process_paths=[])
    assert retired == 2 and not releases[0].exists()
    assert preferences.read_preferences(tmp_path) == {"perception_memory": False}
    assert DefaultModeNetwork(archive).status()["cycles"] == 1
    after, memory = client_and_memory()
    try:
        response = after.get("/api/harness/memory/recall?query=greenhouse")
        assert response.status_code == 200
        assert any(body["transcript"] == item["text"] for item in response.json["results"])
    finally:
        memory.close()
