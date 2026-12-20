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


def test_managed_prism_availability_requires_matching_endpoint_and_live_worker(tmp_path):
    import json

    sources = VoiceSources(tmp_path)
    url = "ws://127.0.0.1:19695/acoustic"
    assert not sources.prism_available(url)
    ready = sources.advertise_prism(url)
    assert sources.prism_available(url)
    assert not sources.prism_available("ws://127.0.0.1:19696/acoustic")
    record = json.loads(ready.read_text())
    ready.write_text(json.dumps(record | {"start": record["start"] - 1}))
    assert not sources.prism_available(url)


def test_managed_prism_stock_request_follows_local_voice_at_session_creation(tmp_path):
    from sophon_harness.talker import follow_selected_voice

    class StockSession:
        def __init__(self, core, lang, voice_key, emit):
            self.called_with = voice_key

    def session_factory(stock, profiles, prompt_kv, affect_profile):
        return stock

    sources = VoiceSources(tmp_path)
    session = follow_selected_voice(session_factory)(StockSession, sources)
    assert session(None, "en", "brand_en", None).called_with == "brand_en"
    sources.select("omni-male")
    assert session(None, "en", "brand_en", None).called_with == "omni-male"
    assert session(None, "en", "brand_en\x1fcalm\x1f2", None).called_with == "omni-male\x1fcalm\x1f2"
    assert session(None, "en", "omni-female", None).called_with == "omni-female"
    assert session(None, "ja", "brand_ja", None).called_with == "brand_ja"
    sources.select("omni-female")
    assert session(None, "en", "brand_en", None).called_with == "omni-female"
