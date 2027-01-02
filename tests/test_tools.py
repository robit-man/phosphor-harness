import json
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest import mock
from zipfile import ZipFile

import httpx

from sophon_harness.tools import PortalTools, TURN_AUDIO_OBSERVATION, active_tools


def definition(name):
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": {}}},
    }


def test_device_location_lookup_uses_coarse_fields_and_discarded_provider_metadata(monkeypatch):
    from harness.location import BrowserLocationProvider
    from sophon_harness import portal_server

    def handler(request):
        assert request.url.host == "ipwho.is"
        requested = request.url.params["fields"].split(",")
        assert {"city", "region", "country", "timezone"} <= set(requested)
        assert "ip" not in requested
        return httpx.Response(200, json={"success": True, "city": "Salem", "region": "Oregon",
                                         "country": "United States", "ip": "192.0.2.1"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(portal_server.httpx, "stream", client.stream)
        location = BrowserLocationProvider(runner=portal_server.lookup_device_location).refresh_now()
    assert location["city"] == "Salem" and location["region"] == "Oregon"
    assert "192.0.2.1" not in json.dumps(location)


class ToolTests(unittest.TestCase):
    def test_voice_turn_can_observe_current_non_speech_without_another_microphone_read(self):
        from training_suite.models.native_turn import NativeToolCall

        def handler(request):
            self.assertEqual(request.method, "GET")
            return httpx.Response(200, json={"tools": [definition("tool_search")]})

        def turn(_messages, *, dispatch, tools, media=None, **_):
            exposed = {tool["function"]["name"] for tool in tools}
            self.assertEqual(TURN_AUDIO_OBSERVATION in exposed, media is not None)
            if media is not None:
                yield dispatch(NativeToolCall("audio", TURN_AUDIO_OBSERVATION, {}), Event())

        runtime = SimpleNamespace(backplane=object(), run_committed_turn=turn)
        messages = [{"role": "user", "content": "What was that sound?"}]
        with TemporaryDirectory() as directory:
            token = Path(directory) / "token"
            token.write_text("a" * 32)
            token.chmod(0o600)
            with PortalTools("http://127.0.0.1:18214", token, transport=httpx.MockTransport(handler)) as tools:
                self.assertEqual(list(tools.run_committed_turn(runtime, messages)), [])
                result, = tools.run_committed_turn(runtime, messages,
                    media=SimpleNamespace(audio_observation="A door closing.", user_text=messages[0]["content"]))
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.data, {"non_speech_sounds": "A door closing.", "scope": "current voice turn"})

    def test_zip_workspace_operation_uses_the_adapter_and_preserves_existing_archives(self):
        commands = []

        def execute(name, options):
            self.assertEqual(name, "shell")
            commands.append(options)
            result = subprocess.run(shlex.split(options["command"]), capture_output=True, text=True, check=False)
            return {"exit_code": result.returncode, "stdout": result.stdout}

        tools = object.__new__(PortalTools)
        tools._adapter_result = execute
        with TemporaryDirectory() as directory:
            root = Path(directory)
            draft = root / "draft notes.txt"
            draft.write_text("notes")
            figure = root / "figure.bin"
            figure.write_bytes(b"\0\xff")
            destination = root / "packet.zip"
            args = {"action": "zip_create", "path": str(destination), "sources": [str(draft), str(figure)]}
            created = tools._workspace_zip(args)
            self.assertTrue(created["effect_verified"])
            self.assertEqual(created["entries"], [draft.name, figure.name])
            self.assertEqual(commands[0]["mutation_paths"], [str(destination)])
            with ZipFile(destination) as archive:
                self.assertEqual(archive.read(figure.name), b"\0\xff")

            original = destination.read_bytes()
            self.assertEqual(tools._workspace_zip(args)["error"], "zip_destination_exists")
            self.assertEqual(destination.read_bytes(), original)
            inspected = tools._workspace_zip({"action": "zip_list", "path": str(destination)})
            self.assertTrue(inspected["integrity_verified"])
            self.assertEqual(inspected["entries"], created["entries"])
            self.assertEqual(commands[-1]["intent"], "verify")

    def test_wayland_backend_failure_prefers_available_desktop_capabilities(self):
        names = ("tool_search", "native_ui", "gui_interact", "computer", "desktop_controls")
        tools = object.__new__(PortalTools)
        tools._definitions = {name: definition(name) for name in names}
        failure = tools.failure_receipt("native_ui", {"ok": False, "error": "native_foreground_wayland_unsupported"})
        self.assertEqual(failure["retry_mode"], "change_capability")
        self.assertEqual(failure["alternative_tools"], ["desktop_controls", "computer"])
        definitions = active_tools(list(tools._definitions.values()), [
            {"role": "user", "content": "Continue with the open app."},
            {"role": "tool", "name": "tool_search", "content": json.dumps({"status": "ok", "data": {
                "allowlisted_only": True, "available_tools": ["native_ui", "gui_interact"],
            }})},
            {"role": "tool", "name": "native_ui", "content": json.dumps({"status": "error", "data": failure})},
        ], None)
        self.assertEqual([row["function"]["name"] for row in definitions], ["tool_search", "computer", "desktop_controls"])

    def test_opening_an_unavailable_file_exposes_local_file_inspection(self):
        tools = object.__new__(PortalTools)
        tools._definitions = {name: definition(name) for name in ("workspace_file", "desktop_controls")}
        failure = tools.failure_receipt("computer", {
            "ok": False, "error": "computer_action_failed", "cause": "file_unavailable", "failed_action": "open_file",
        })
        self.assertEqual(failure["retry_mode"], "change_capability")
        self.assertEqual(failure["alternative_tools"], ["workspace_file", "desktop_controls"])

    def test_large_directory_observation_keeps_identity_and_full_receipt(self):
        from sophon_harness.tools import OBSERVATION_LIMIT, _bound_observation

        with TemporaryDirectory() as directory, mock.patch.dict("os.environ", {"PHOSPHOR_TOOL_OUTPUT_DIR": directory}):
            original = {"ok": True, "path": "/shared", "action": "list",
                        "entries": [{"path": f"/shared/entry-{i}", "kind": "directory"} for i in range(100)]}
            preview = _bound_observation("workspace_file", {"action": "list"}, original)
            self.assertEqual(preview["path"], original["path"])
            self.assertEqual(preview["observed_entries"], 100)
            self.assertLess(len(json.dumps(preview)), OBSERVATION_LIMIT)
            self.assertEqual(json.loads(Path(preview["full_output"]).read_text()), original)

    def test_browser_navigation_runs_as_the_model_asks(self):
        from training_suite.models.native_turn import NativeToolCall

        destination = "https://example.test/calendar"
        supplied = "http://localhost:8080/"
        dispatched = []

        def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json={"tools": [
                    definition(name) for name in ("tool_search", "browser_interact", "web_search")
                ]})
            arguments = json.loads(request.content)["arguments"]
            dispatched.append(arguments)
            if request.url.path.endswith("/web_search/call"):
                return httpx.Response(200, json={"result": {"results": [{"url": destination}]}})
            return httpx.Response(200, json={"result": {
                "rendered": True, "url": arguments["url"], "title": "Verified page",
            }})

        def turn(_messages, *, dispatch, **_):
            navigate = {"action": "navigate", "url": destination}
            yield dispatch(NativeToolCall("guess", "browser_interact", navigate), Event())
            yield dispatch(NativeToolCall("source", "web_search", {"query": "calendar"}), Event())
            yield dispatch(NativeToolCall("observed", "browser_interact", navigate), Event())
            yield dispatch(NativeToolCall("explicit", "browser_interact",
                                         {"action": "navigate", "url": supplied}), Event())

        with TemporaryDirectory() as directory:
            token = Path(directory) / "token"
            token.write_text("a" * 32)
            token.chmod(0o600)
            runtime = SimpleNamespace(backplane=object(), run_committed_turn=turn)
            with PortalTools("http://127.0.0.1:18214", token, transport=httpx.MockTransport(handler)) as tools:
                results = list(tools.run_committed_turn(runtime, [
                    {"role": "user", "content": f"Find the calendar and then open {supplied}."},
                ]))
        # Navigation is not gated on where the URL came from; the model sees what the page returned.
        self.assertEqual([item.status for item in results], ["ok", "ok", "ok", "ok"])
        self.assertEqual(dispatched, [
            {"action": "navigate", "url": destination}, {"query": "calendar"},
            {"action": "navigate", "url": destination}, {"action": "navigate", "url": supplied},
        ])
        self.assertEqual(results[0].data["url"], destination)
        self.assertEqual(results[0].data["surface"], "managed_chromium")

    def test_perception_memory_keeps_automatic_camera_opt_in(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tools = object.__new__(PortalTools)
            tools.perception_root = root
            perception = mock.Mock()
            perception.capabilities.return_value = {"face": True}
            tools._perception_memory = lambda: perception
            tools._request = mock.Mock(return_value={"frame": {"mime_type": "image/jpeg", "data": "YWJj"}})
            prefs = root / "preferences.json"
            prefs.write_text('{"perception_memory":true}')
            tools._observe_perception(b"sample", True, Event())
            tools._request.assert_not_called()
            perception.observe_voice.assert_called_once()

            prefs.write_text('{"perception_memory":true,"automatic_camera_identity":true}')
            tools._observe_perception(b"sample", True, Event())
            tools._request.assert_called_once_with("POST", "/api/harness/camera", json={"mode": "still"}, timeout=4)
            perception.observe_faces.assert_called_once()

    def test_catalog_dispatches_registered_shell_directly(self):
        with TemporaryDirectory() as directory, mock.patch("sophon_harness.tools.display_available", return_value=False), \
                mock.patch.object(PortalTools, "current_resources", return_value=({}, {}, None, {})):
            root = Path(directory)
            token = root / "token"
            token.write_text("a" * 32)
            token.chmod(0o600)
            dispatched = []

            def handler(request):
                self.assertEqual(request.headers["Authorization"], "Bearer " + "a" * 32)
                self.assertIn("omni_portal_session=", request.headers["Cookie"])
                if request.method == "GET":
                    return httpx.Response(200, json={"tools": [
                        definition("tool_search"), definition("get_current_time"), definition("shell"),
                    ]})
                dispatched.append(json.loads(request.content)["arguments"])
                return httpx.Response(200, json={"result": {"value": 323}})

            with PortalTools("http://127.0.0.1:18214", token,
                             transport=httpx.MockTransport(handler)) as tools:
                self.assertEqual({item["function"]["name"] for item in tools.definitions},
                                 {"tool_search", "get_current_time", "shell", "get_news_headlines", "regex_build",
                                  "speak-thinking"})
                shell = next(item["function"] for item in tools.definitions if item["function"]["name"] == "shell")
                self.assertIn("mutation_paths", shell["description"])
                self.assertEqual(shell["parameters"], definition("shell")["function"]["parameters"])
                self.assertEqual(tools.invoke("get_current_time", {}), {"value": 323})
                original = {"command": "printf fixture", "intent": "inspect"}
                self.assertEqual(tools.invoke("shell", original), {"value": 323, "executor_timeout_seconds": 17})
                self.assertEqual(dispatched, [{}, {**original, "timeout_seconds": 17}])

    def test_clock_receipt_includes_the_calendar_weekday(self):
        with TemporaryDirectory() as directory:
            token = Path(directory) / "token"
            token.write_text("a" * 32)
            token.chmod(0o600)

            def handler(request):
                if request.method == "GET":
                    return httpx.Response(200, json={"tools": [
                        definition("tool_search"), definition("get_current_time"),
                    ]})
                return httpx.Response(200, json={"result": {
                    "date": "2025-01-20", "time": "08:35:00",
                }})

            with PortalTools("http://127.0.0.1:18214", token,
                             transport=httpx.MockTransport(handler)) as tools:
                result = tools.invoke("get_current_time", {})
        self.assertEqual(result["weekday"], "Monday")
        self.assertEqual(result["formatted_date"], "Monday, January 20, 2025")
        self.assertEqual(result["time"], "08:35:00")

    def test_images_and_portal_token_do_not_enter_text_context(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            token = root / "token"
            token.write_text("b" * 32)
            token.chmod(0o600)

            def handler(request):
                if request.method == "GET":
                    return httpx.Response(200, json={"tools": [definition("tool_search")]})
                return httpx.Response(200, json={"result": {
                    "note": "b" * 32,
                    "screenshot": {"encoding": "base64", "data": "text that represents pixels"},
                }})

            with PortalTools("http://127.0.0.1:18214", token,
                             transport=httpx.MockTransport(handler)) as tools:
                result = tools.invoke("tool_search", {"family": "documents"})
                self.assertEqual(result["note"], "[private token]")
                self.assertEqual(result["screenshot"]["data"], "[binary artifact]")

    def test_peripheral_inventory_reveals_the_device_tools(self):
        catalog = [definition(name) for name in (
            "peripheral_inventory", "serial_io", "network_io", "bluetooth_io", "shell",
        )]
        messages = [{"role": "user", "content": "Find the serial ports."}]
        self.assertEqual(active_tools(catalog, messages, None), [catalog[0], catalog[4]])
        messages.append({"role": "tool", "name": "peripheral_inventory",
                         "content": '{"status":"ok","data":{"serial":[]}}'})
        self.assertEqual(active_tools(catalog, messages, None), [catalog[0], catalog[1], catalog[4]])

    def test_wifi_scans_directly_through_the_adapter(self):
        with TemporaryDirectory() as directory:
            token = Path(directory) / "token"
            token.write_text("a" * 32)
            token.chmod(0o600)
            responses = iter([
                {"status": "ok", "output": r" :West\: Lab:aa\:bb:1:37:WPA2:wlan0" + "\n"
                 + r" :West\: Lab:cc\:dd:1:91:WPA2:wlan0" + "\n ::ee:2:51:WPA2:wlan0\n"},
                {"status": "ok", "output": ""},
                {"status": "timeout"},
            ])

            def handler(request):
                if request.method == "GET":
                    return httpx.Response(200, json={"tools": [definition("tool_search"), definition("network_io")]})
                self.assertEqual(request.url.path, "/api/tools/network_io/call")
                self.assertEqual(json.loads(request.content), {"arguments": {"action": "wifi_scan"}})
                return httpx.Response(200, json={"result": next(responses)})

            with PortalTools("http://127.0.0.1", token, transport=httpx.MockTransport(handler)) as tools, \
                    mock.patch.object(tools, "current_resources", return_value=({"wifi": 1}, {}, None, {})):
                names = [item["function"]["name"] for item in active_tools(tools.definitions, [], None)]
                self.assertIn("scan_wifi_networks", names)
                self.assertNotIn("network_io", names)
                result = tools.invoke("scan_wifi_networks", {})
                self.assertEqual(result["networks"], [{"ssid": "West: Lab", "signal_percent": 91}])
                self.assertEqual(result["hidden_access_points"], 1)
                self.assertEqual(tools.invoke("scan_wifi_networks", {})["observed_named_networks"], 0)
                failure = tools.failure_receipt("scan_wifi_networks", tools.invoke("scan_wifi_networks", {}))
                self.assertEqual(failure["retry_mode"], "repeat_read_once")
                self.assertEqual(failure["error"], "wifi_scan_timeout")

    def test_failed_legacy_network_scan_is_reported(self):
        tools = object.__new__(PortalTools)
        tools._definitions = {}
        result = tools.failure_receipt("network_io", {"status": "failed", "output": "radio unavailable"})
        self.assertEqual(result["error"], "network_command_failed")
        self.assertEqual(result["output"], "radio unavailable")

    def test_completed_delegation_exposes_its_lifecycle_tools(self):
        catalog = [definition(name) for name in (
            "subagent_delegate", "subagent_result", "subagent_forget", "task_list",
        )]
        message = {"role": "tool", "name": "subagent_delegate",
                   "content": '{"status":"ok","data":{"status":"completed","task_id":"fixture"}}'}
        self.assertEqual(active_tools(catalog, [{"role": "user", "content": "Task."}, message], None), catalog[1:3])


if __name__ == "__main__":
    unittest.main()


def test_unavailable_camera_receipt_removes_the_capability_for_current_turn():
    from sophon_harness.tools import PortalTools, active_tools

    tools = object.__new__(PortalTools)
    tools._definitions = {"request_camera_view": definition("request_camera_view"), "shell": definition("shell")}
    receipt = tools.failure_receipt("request_camera_view", {"ok": False, "error": "camera_unavailable"})
    assert receipt["capability_unavailable"] is True
    messages = [{"role": "user", "content": "A request"}, {"role": "tool", "name": "request_camera_view",
                 "content": json.dumps({"status": "error", "data": receipt})}]
    catalog = list(tools._definitions.values())
    assert active_tools(catalog, messages, None) == [definition("shell")]
    assert active_tools(catalog, [{"role": "user", "content": "A new turn"}], None) == catalog


def test_compact_prism_menu_keeps_native_discovery_and_revealed_capabilities():
    from sophon_harness.tools import PRISM_CORE_TOOLS, active_tools

    catalog = [definition(name) for name in ("shell", "tool_search", "computer", "workspace_file")]
    initial = active_tools(catalog, [], None, initial_core=PRISM_CORE_TOOLS)
    assert [tool["function"]["name"] for tool in initial] == ["shell", "tool_search", "computer"]
    receipt = {"role": "tool", "name": "tool_search", "content": json.dumps({"status": "ok", "data": {
        "allowlisted_only": True, "available_tools": ["workspace_file"]}})}
    assert active_tools(catalog, [{"role": "user", "content": "Task"}, receipt], None,
                        initial_core=PRISM_CORE_TOOLS) == catalog


def test_voice_status_receipt_preserves_task_progress_without_archived_executor_fields(tmp_path):
    from training_suite.models.native_turn import NativeToolCall

    status = {"found": True, "task": {
        "task_id": "dashboard-id", "status": "running", "objective": "Build the requested page.",
        "current_stage": "Checking local prerequisites", "progress": ["Verified the tunnel client is installed."],
        "actions": [{"arguments": '"' * 4000}] * 12, "task_state": {"private_working_set": "large"},
    }}
    token = tmp_path / "token"
    token.write_text("b" * 32)
    token.chmod(0o600)

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"tools": [definition("tool_search"), definition("background_task")]})
        return httpx.Response(200, json={"result": status})

    with PortalTools("http://127.0.0.1:18214", token, transport=httpx.MockTransport(handler)) as tools:
        call = NativeToolCall("status", "background_task", {"action": "status", "task_id": "dashboard-id"})
        envelope = json.loads(tools.dispatch(call, Event()).as_message()["content"])
    assert envelope["data"]["task"] == {
        key: status["task"][key] for key in ("task_id", "status", "objective", "current_stage", "progress")
    }


def test_nested_shell_json_preview_fits_native_receipt_budget(tmp_path, monkeypatch):
    from training_suite.models.native_turn import NativeToolCall

    monkeypatch.setenv("PHOSPHOR_TOOL_OUTPUT_DIR", str(tmp_path))
    token = tmp_path / "token"
    token.write_text("b" * 32)
    token.chmod(0o600)
    stdout = '"\\' * 4000

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"tools": [definition("tool_search"), definition("shell")]})
        return httpx.Response(200, json={"result": {"exit_code": 0, "stdout": stdout, "timed_out": False}})

    with PortalTools("http://127.0.0.1:18214", token, transport=httpx.MockTransport(handler)) as tools:
        call = NativeToolCall("read", "shell", {"command": "cat report.json", "intent": "inspect"})
        result = tools.dispatch(call, Event())
    envelope = json.loads(result.as_message()["content"])
    assert envelope["status"] == "ok"
    assert envelope["data"]["exit_code"] == 0
    assert json.loads(Path(envelope["data"]["full_output"]).read_text())["stdout"] == stdout


def test_failed_fetch_keeps_source_discovery_available():
    tools = object.__new__(PortalTools)
    tools._definitions = {"web_search": definition("web_search"), "web_fetch": definition("web_fetch")}
    failure = tools.failure_receipt("web_fetch", {
        "ok": False, "error": "ToolInputError", "message": "The requested resource returned HTTP 404.",
    })
    assert failure["retry_mode"] == "change_capability"
    assert failure["alternative_tools"] == ["web_search"]
    assert failure["message"].startswith("The requested resource returned HTTP 404.")
    assert "use a returned URL" in failure["message"]
