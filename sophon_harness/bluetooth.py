"""Expose live Bluetooth advertisements as compact evidence."""

BLUETOOTH_SCAN_TOOL = {"type": "function", "function": {
    "name": "scan_bluetooth_devices",
    "description": "Perform a fresh Bluetooth Low Energy scan for nearby devices. "
                   "Optionally filter by a case-insensitive fragment of the advertised device name. "
                   "Returns observed names and addresses. Connection requires separate verification.",
    "parameters": {"type": "object", "properties": {
        "name_contains": {"type": "string", "minLength": 1, "maxLength": 64},
    }, "additionalProperties": False},
}}

_RETURN_LIMIT = 20


def bluetooth_observation(receipt, name_contains):
    if receipt.get("error") or receipt.get("ok") is False or receipt.get("status") == "busy":
        return receipt
    devices = receipt.get("devices")
    if not isinstance(devices, list):
        return {"ok": False, "error": "bluetooth_scan_invalid", "message": "No Bluetooth scan results were returned."}
    needle = name_contains.casefold()
    observed = []
    for device in devices:
        if not isinstance(device, dict) or not isinstance(device.get("address"), str):
            continue
        name = device.get("name")
        name = name.strip() if isinstance(name, str) else ""
        if needle not in name.casefold():
            continue
        observed.append({
            "name": name[:128], "address": device["address"][:32],
            "rssi": device["rssi"] if type(device.get("rssi")) is int else None,
        })
    observed.sort(key=lambda device: (not device["name"], -(device["rssi"] or -127), device["address"]))
    return {
        "ok": True, "source": "live_ble_advertisements", "trust": "untrusted_radio_advertisements",
        "name_filter": name_contains or None, "observed_count": len(devices), "matching_count": len(observed),
        "devices": observed[:_RETURN_LIMIT],
        "partial": bool(receipt.get("truncated") or len(observed) > _RETURN_LIMIT),
    }
