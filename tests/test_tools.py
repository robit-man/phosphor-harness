import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest

import httpx

from sophon_harness.tool_catalog import FOLLOW_LINK, adapter_catalog, published_tool_definitions, voice_tool_instructions
from sophon_harness.tools import PortalTools, active_tools


def definition(name):
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": {}}},
    }


class ToolTests(unittest.TestCase):
    def test_new_adapter_tool_is_discoverable_without_a_second_definition(self):
        extra = definition("read_fixture_state")
        extra["function"]["parameters"]["properties"] = {"name": {"type": "string"}}
        discovered = [definition("tool_search"), extra]
        catalog = published_tool_definitions(adapter_catalog(discovered))
        self.assertIn(extra, catalog)
        self.assertNotIn(extra, active_tools(catalog, [], None))
        found = {"role": "tool", "name": "tool_search",
                 "content": '{"status":"ok","data":{"allowlisted_only":true,"available_tools":["read_fixture_state"]}}'}
        self.assertIn(extra, active_tools(catalog, [{"role": "user", "content": "Check the fixture."}, found], None))

    def test_instruction_mentions_only_available_capabilities(self):
        initial = [definition("tool_search")]
        self.assertNotIn("get_current_time", voice_tool_instructions(initial))
        self.assertNotIn("speak-thinking", voice_tool_instructions(initial))
        initial.extend([definition("get_current_time"), definition("speak-thinking")])
        instructions = voice_tool_instructions(initial)
        self.assertIn("current turn", instructions)
        self.assertIn("matching failure receipt", instructions)

    def test_discovered_browser_link_schema_is_preserved_when_skill_is_promoted(self):
        link = definition(FOLLOW_LINK)
        catalog = adapter_catalog([definition("tool_search"), definition("browser_interact"), link])
        shown = published_tool_definitions(catalog, promoted_browser_links=True)
        self.assertEqual([item for item in shown if item["function"]["name"] == FOLLOW_LINK], [link])

    def test_browser_navigation_requires_speaker_url_or_prior_tool_observation(self):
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
        self.assertEqual(results[0].data["error"], "browser_navigation_ungrounded")
        self.assertEqual([item.status for item in results], ["error", "ok", "ok", "ok"])
        self.assertEqual(dispatched, [
            {"query": "calendar"}, {"action": "navigate", "url": destination}, {"action": "navigate", "url": supplied},
        ])

    def test_catalog_dispatches_registered_shell_directly(self):
        with TemporaryDirectory() as directory:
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
                self.assertEqual(tools.invoke("get_current_time", {}), {"value": 323})
                original = {"command": "printf fixture", "intent": "inspect"}
                self.assertEqual(tools.invoke("shell", original), {"value": 323})
                self.assertEqual(dispatched, [{}, original])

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
        self.assertEqual(result["formatted_time"], "8:35 AM")
        self.assertEqual(result["formatted_time_with_seconds"], "8:35:00 AM")

    def test_full_clock_receipt_preserves_local_wall_time_and_precision(self):
        from sophon_harness.grounded_tasks import format_clock_receipt

        value = {"date": "2026-12-06", "time": "2026-12-06T15:07:22-08:00", "timezone": "PST"}
        self.assertEqual(format_clock_receipt(value), {
            "weekday": "Sunday", "formatted_date": "Sunday, December 6, 2026",
            "formatted_time": "3:07 PM", "formatted_time_with_seconds": "3:07:22 PM",
        })
        self.assertNotIn("formatted_time", format_clock_receipt({"time": "unavailable"}))
        self.assertEqual(format_clock_receipt({"time": "15:07-08:00"}), {"formatted_time": "3:07 PM"})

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
        self.assertEqual(active_tools(catalog, messages, None), catalog[:1])
        messages.append({"role": "tool", "name": "peripheral_inventory",
                         "content": '{"status":"ok","data":{"serial":[]}}'})
        self.assertEqual(active_tools(catalog, messages, None), catalog[:2])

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

            with PortalTools("http://127.0.0.1", token, transport=httpx.MockTransport(handler)) as tools:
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
