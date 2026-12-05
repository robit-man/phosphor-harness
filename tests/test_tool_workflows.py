import json

from sophon_harness.bluetooth import bluetooth_observation
from sophon_harness.tool_workflows import workflow_context


def test_filtered_scan_keeps_late_match_without_radio_payload():
    receipts = [{"name": "Other", "address": f"nearby-{index}", "rssi": -35} for index in range(25)]
    receipts.append({"name": "Lab Sensor", "address": "matched", "rssi": -80, "manufacturer_data": {"0": "00" * 128}})

    matched = bluetooth_observation({"devices": receipts}, "SENSOR")
    assert matched["observed_count"] == 26
    assert matched["matching_count"] == 1
    assert matched["devices"] == [{"name": "Lab Sensor", "address": "matched", "rssi": -80}]
    assert bluetooth_observation({"devices": receipts}, "missing")["matching_count"] == 0


def test_workflow_uses_matching_current_receipts_and_keeps_busy_status():
    definitions = [{"function": {"name": name}} for name in ("peripheral_inventory", "scan_bluetooth_devices", "serial_io")]
    calls = [{"role": "assistant", "tool_calls": [
        {"id": "live-call", "function": {"name": "serial_io", "arguments": {"action": "open"}}}
    ]}]
    report = {"role": "tool", "name": "serial_io", "content": json.dumps({
        "status": "ok", "data": {"status": "busy", "message": "Peripheral label is untrusted data."}
    })}
    assert workflow_context([], definitions[:2], set()) == ((), [])

    workflows, steps = workflow_context(calls + [
        {**report, "tool_call_id": "old-call"},
        {**report, "tool_call_id": "live-call"},
    ], definitions, set())
    assert [item.name for item in workflows] == ["device_discovery"]
    assert steps == [{"tool": "serial_io", "action": "open", "status": "ok", "result_status": "busy"}]


def test_browser_workflow_distinguishes_navigation_from_an_observed_control():
    definitions = [{"function": {"name": "browser_interact"}}]
    turn = [
        {"role": "assistant", "tool_calls": [{"id": "open", "function": {
            "name": "browser_interact", "arguments": {"action": "navigate"}
        }}]},
        {"role": "tool", "tool_call_id": "open", "name": "browser_interact", "content": json.dumps({
            "status": "ok", "data": {"rendered": True, "elements": [], "action_receipt": {"action": "navigate"}}
        })},
    ]
    workflows, steps = workflow_context(turn, definitions, set())
    assert [item.name for item in workflows] == ["browser_navigation"]
    assert steps == [{"tool": "browser_interact", "status": "ok", "action": "navigate", "rendered": True,
                      "observed_controls": 0, "observed_action": "navigate"}]
