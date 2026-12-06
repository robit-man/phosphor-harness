"""Bounded receipt evidence for controlled live voice evaluation."""

import ast
from hashlib import sha256
import json
import math


TOOLS = frozenset({"get_current_time", "safe_math_eval", "get_system_snapshot", "peripheral_inventory"})


def _digest(value):
    return sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def evidence_reference(call):
    if call.name not in TOOLS:
        return {}
    reference = {"arguments_sha256": _digest(call.arguments)}
    if call.name == "safe_math_eval" and call.arguments.keys() == {"expression"}:
        if digest := _expression_digest(call.arguments["expression"]):
            reference["expression_tree_sha256"] = digest
    if call.name == "peripheral_inventory":
        scope = call.arguments.get("scope", "all")
        if scope in ("all", "serial", "usb", "wireless", "network", "system"):
            reference["inventory_scope"] = scope
    return reference


def _expression_digest(expression):
    if isinstance(expression, str) and 0 < len(expression) <= 500:
        try:
            return _digest(ast.dump(ast.parse(expression.strip(), mode="eval")))
        except (SyntaxError, ValueError):
            pass
    return None


def _text(value, limit=160):
    return value if isinstance(value, str) and 0 < len(value) <= limit and value.isprintable() else None


def _number(value):
    return value if type(value) in (int, float) and abs(value) <= 1e100 and math.isfinite(value) else None


def _fields(data, names):
    return {name: value for name in names if (value := _text(data.get(name))) is not None}


def _observation(rows):
    if any(row is None for row in rows) or len(set(rows)) != len(rows):
        return None
    return {"count": len(rows), "sha256": _digest(sorted(rows))}


def _command_output(data):
    if (isinstance(data, dict) and data.get("status") == "ok" and data.get("exit_code") == 0
            and data.get("truncated") is False and isinstance(data.get("output"), str)):
        return data["output"]
    return None


def _inventory(data):
    observed = {}
    for key, fields in (("serial", ("device",)), ("usb", ("usb_path", "idVendor", "idProduct"))):
        rows = data.get(key)
        if isinstance(rows, list) and len(rows) < 64 and all(isinstance(row, dict) for row in rows):
            values = [tuple(_text(row.get(field), 128) for field in fields) for row in rows]
            if (receipt := _observation([value if all(value) else None for value in values])) is not None:
                observed[key] = receipt

    if (output := _command_output(data.get("bluetooth_controllers"))) is not None:
        lines = [line.split() for line in output.splitlines() if line.strip()]
        if all(len(line) >= 2 and line[0] == "Controller" for line in lines):
            addresses = [line[1].lower() for line in lines]
            if all(len(address.split(":")) == 6 and all(
                len(octet) == 2 and all(char in "0123456789abcdef" for char in octet)
                for octet in address.split(":")
            ) for address in addresses):
                if (receipt := _observation(addresses)) is not None:
                    observed["bluetooth"] = receipt

    # Use only structured interface names. Never include addresses or raw tool output.
    if (output := _command_output(data.get("network"))) is not None:
        try:
            interfaces = json.loads(output)
        except ValueError:
            interfaces = None
        if isinstance(interfaces, list) and all(isinstance(row, dict) for row in interfaces):
            if (receipt := _observation([_text(row.get("ifname"), 128) for row in interfaces])) is not None:
                observed["network"] = receipt
    return observed


def receipt_evidence(call, data):
    """Project the result reinjected into the model, omitting sensitive or incomplete fields."""
    if call.name not in TOOLS or not isinstance(data, dict) or data.get("truncated"):
        return {}
    if call.name == "get_current_time":
        return _fields(data, ("date", "time", "utc_offset", "weekday"))
    if call.name == "safe_math_eval":
        result = _number(data.get("result"))
        digest = _expression_digest(data.get("expression"))
        return {"expression_tree_sha256": digest, "result": result} if digest and result is not None else {}
    if call.name == "get_system_snapshot":
        platform, cpu, memory = (data.get(key) for key in ("platform", "cpu", "memory"))
        facts = _fields(platform, ("system", "release", "architecture")) if isinstance(platform, dict) else {}
        if isinstance(cpu, dict) and (model := _text(cpu.get("model"))) is not None:
            facts["cpu_model"] = model
        if isinstance(memory, dict) and (total := _number(memory.get("total_gib"))) is not None:
            facts["memory_total_gib"] = total
        return facts
    return _inventory(data)
