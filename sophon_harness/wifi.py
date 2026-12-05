"""Turn the adapter's NetworkManager scan output into concise observations."""

import re


WIFI_SCAN_TOOL = {
    "type": "function",
    "function": {
        "name": "scan_wifi_networks",
        "description": "Scan this device for Wi-Fi networks, wireless access points, or SSIDs in range. "
                       "Works while Wi-Fi is disconnected. Returns observed network names without joining a network.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}

_FIELD_SEPARATOR = re.compile(r"\\.|:")
MAX_NETWORK_NAMES = 20


def _fields(line):
    fields = []
    field = ""
    offset = 0
    for match in _FIELD_SEPARATOR.finditer(line):
        field += line[offset:match.start()]
        if match.group() == ":":
            fields.append(field)
            field = ""
        else:
            field += match.group()[1:]
        offset = match.end()
    return [*fields, field + line[offset:]]


def wifi_observation(receipt):
    """Interpret the seven escaped columns emitted by the adapter's wifi_scan."""
    status = receipt.get("status")
    output = receipt.get("output", "")
    if status != "ok" or not isinstance(output, str):
        return {
            "ok": False, "error": f"wifi_scan_{status}" if status in {"timeout", "unavailable"} else "wifi_scan_failed",
            "message": output.strip()[:400] if isinstance(output, str) and output.strip()
            else "The Wi-Fi scan did not return an observation.",
            "retryable": status == "timeout",
        }
    networks = {}
    hidden = malformed = 0
    for line in output.splitlines():
        if not line:
            continue
        fields = _fields(line)
        if len(fields) != 7 or not re.fullmatch(r"[0-9]{1,3}", fields[4]) or int(fields[4]) > 100:
            malformed += 1
            continue
        _, ssid, _, _, signal, _, _ = fields
        if not ssid:
            hidden += 1
            continue
        networks[ssid] = max(int(signal), networks.get(ssid, 0))
    if malformed and not (networks or hidden):
        return {"ok": False, "error": "wifi_scan_unparseable", "message": "The scan returned unreadable network rows."}
    strongest = sorted(networks.items(), key=lambda item: (-item[1], item[0]))[:MAX_NETWORK_NAMES]
    return {
        "ok": True, "observed_named_networks": len(networks), "hidden_access_points": hidden,
        "networks": [{"ssid": name, "signal_percent": signal} for name, signal in strongest],
        "partial": bool(receipt.get("truncated") or malformed or len(networks) > len(strongest)),
    }
