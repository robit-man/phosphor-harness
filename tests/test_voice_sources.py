import io

from flask import Flask

from sophon_harness.voice_source_api import register_voice_sources
from sophon_harness.voice_sources import VoiceSources


def test_voice_selection_is_local_and_persists_between_instances(tmp_path):
    first = VoiceSources(tmp_path)
    assert first.selected() == "phosphor"
    assert [choice["id"] for choice in first.views()["presets"]] == ["phosphor", "omni-female", "omni-male"]
    first.select("omni-female")
    second = VoiceSources(tmp_path)
    assert second.selected() == "omni-female"
    assert first.directory.stat().st_mode & 0o077 == 0
    second.select("phosphor")
    assert first.selected() == "phosphor"


def test_voice_api_rejects_unknown_selection_and_failed_import_keeps_voice(tmp_path):
    app = Flask(__name__)
    token = "test-voice-source-token"
    register_voice_sources(app, tmp_path, token, python="", suite="", upstream="", model="")
    client = app.test_client()
    route = "/api/harness/voices"
    auth = {"Authorization": f"Bearer {token}"}

    assert client.get(route).status_code == 401
    selected = client.put(route, headers=auth, json={"voice": "omni-male"})
    assert selected.status_code == 200 and selected.json["active"] == "omni-male"
    assert client.put(route, headers=auth, json={"voice": "../../voice"}).status_code == 400
    upload = {"file": (io.BytesIO(b"broken"), "broken.xyz")}
    assert client.post(route, data=upload, headers=auth).status_code == 422
    assert client.get(route, headers=auth).json["active"] == "omni-male"
