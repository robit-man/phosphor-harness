import json
from types import SimpleNamespace
import unittest

from sophon_harness.validation_effects import evidence_reference, receipt_evidence


class ValidationEffectTests(unittest.TestCase):
    def test_arithmetic_evidence_binds_arguments_without_logging_expression(self):
        call = SimpleNamespace(name="safe_math_eval", arguments={"expression": "17 * 24"})
        reference = evidence_reference(call)
        receipt = receipt_evidence(call, {"expression": "17*24", "result": 408, "private": "sample"})
        self.assertEqual(receipt["expression_tree_sha256"], reference["expression_tree_sha256"])
        self.assertEqual(receipt["result"], 408)
        self.assertEqual(set(receipt), {"expression_tree_sha256", "result"})
        self.assertEqual(receipt_evidence(call, {"expression": "[", "result": True}), {})

    def test_inventory_projection_rejects_partial_output_and_discards_identifiers(self):
        call = SimpleNamespace(name="peripheral_inventory", arguments={"scope": "all"})
        data = {
            "usb": [{"usb_path": "1-1", "idVendor": "1234", "idProduct": "abcd", "serial": "secret-serial"}],
            "bluetooth_controllers": {
                "status": "ok", "exit_code": 0, "truncated": False,
                "output": "Controller 12:34:AA:BB:CC:DD Personal Bluetooth name\n",
            },
            "network": {
                "status": "ok", "exit_code": 0, "truncated": True,
                "output": '[{"ifname": "wlan0", "addr_info": [{"local": "192.0.2.8"}]}]',
            },
        }
        receipt = receipt_evidence(call, data)
        self.assertEqual(set(receipt), {"usb", "bluetooth"})
        self.assertEqual(receipt["bluetooth"]["count"], 1)
        packed = json.dumps(receipt)
        for identity in ("secret-serial", "12:34", "Personal", "192.0.2.8"):
            self.assertNotIn(identity, packed)
        self.assertEqual(receipt_evidence(call, {**data, "truncated": True}), {})

    def test_other_tool_data_stays_outside_validation_evidence(self):
        call = SimpleNamespace(name="terminal_session", arguments={"password": "private"})
        self.assertEqual(evidence_reference(call), {})
        self.assertEqual(receipt_evidence(call, {"output": "private"}), {})
