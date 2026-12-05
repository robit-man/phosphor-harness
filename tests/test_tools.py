import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import httpx

from sophon_harness.tools import PortalTools, active_tools


def definition(name):
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": {}}},
    }


class ToolTests(unittest.TestCase):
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
                self.assertEqual(len(tools.definitions), 4)
                self.assertEqual(tools.invoke("get_current_time", {}), {"value": 323})
                original = {"command": "printf fixture", "intent": "inspect"}
                self.assertEqual(tools.invoke("shell", original), {"value": 323})
                self.assertEqual(dispatched, [{}, original])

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
        self.assertEqual(active_tools(catalog, messages, None), catalog[:4])


if __name__ == "__main__":
    unittest.main()
