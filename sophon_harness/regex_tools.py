"""Build complete-line Python regex patterns from typed components."""

from __future__ import annotations

import re


KINDS = ("literal", "choice", "shape", "date_format", "unsigned_integer", "quoted_text")
REGEX_BUILD_TOOL = {
    "type": "function",
    "function": {
        "name": "regex_build",
        "description": ("Build a complete-line Python regex from ordered components. Shape uses A for an uppercase "
                        "ASCII letter, a for lowercase, and 0 for a digit. Date format supports %Y %m %d %H %M %S. "
                        "Quoted text accepts ordinary text, escaped delimiter, and escaped backslash."),
        "parameters": {
            "type": "object", "required": ["parts"], "additionalProperties": False,
            "properties": {"parts": {
                "type": "array", "minItems": 1, "maxItems": 24,
                "items": {"type": "object", "required": ["kind"], "additionalProperties": False, "properties": {
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "value": {"type": "string", "maxLength": 128,
                              "description": "Literal, shape, date format, or quote delimiter."},
                    "choices": {"type": "array", "minItems": 1, "maxItems": 12,
                                "items": {"type": "string", "maxLength": 128}},
                    "capture": {"type": "string", "maxLength": 40, "description": "Optional named capture."},
                }},
            }},
        },
    },
}
_SHAPE = {"A": "[A-Z]", "a": "[a-z]", "0": "[0-9]"}
_DATE = {"Y": r"[0-9]{4}", **dict.fromkeys("mdHMS", r"[0-9]{2}"), "%": "%"}


def _date_format(value):
    fragments = []
    characters = iter(value)
    for char in characters:
        if char != "%":
            fragments.append(re.escape(char))
            continue
        directive = next(characters, None)
        if directive not in _DATE:
            raise ValueError("unsupported date format directive")
        fragments.append(_DATE[directive])
    return "".join(fragments)


def _component(part):
    kind = part["kind"]
    value = part.get("value", "")
    if not isinstance(value, str) or len(value) > 128:
        raise ValueError("component value must be a short string")
    if kind == "literal":
        return re.escape(value)
    if kind == "choice":
        choices = part.get("choices")
        if not isinstance(choices, list) or not 1 <= len(choices) <= 12 or any(
            not isinstance(choice, str) or len(choice) > 128 for choice in choices
        ):
            raise ValueError("choice requires one or more short literals")
        return "(?:" + "|".join(re.escape(choice) for choice in choices) + ")"
    if kind == "shape":
        return "".join(_SHAPE.get(char, re.escape(char)) for char in value)
    if kind == "date_format":
        return _date_format(value)
    if kind == "unsigned_integer":
        return r"(?:0|[1-9][0-9]*)"
    if kind == "quoted_text":
        if value not in {"'", '"'}:
            raise ValueError("quoted_text requires a single or double quote delimiter")
        quote = re.escape(value)
        return rf"{quote}(?:[^{quote}\\\r\n]|\\[{quote}\\])*{quote}"
    raise ValueError("unsupported regex component")


def build_regex(arguments):
    parts = arguments.get("parts")
    if not isinstance(parts, list) or not 1 <= len(parts) <= 24:
        return {"ok": False, "error": "ToolInputError", "message": "Provide one to 24 ordered parts."}
    fragments = []
    names = set()
    try:
        for part in parts:
            fragment = _component(part)
            name = part.get("capture")
            if name is not None:
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,39}", name) or name in names:
                    raise ValueError("capture names must be unique Python identifiers")
                names.add(name)
                fragment = f"(?P<{name}>{fragment})"
            fragments.append(fragment)
        pattern = r"\A" + "".join(fragments) + r"\Z"
        re.compile(pattern)
    except (KeyError, AttributeError, ValueError, TypeError, re.error) as error:
        return {"ok": False, "error": "ToolInputError", "message": str(error)}
    return {"pattern": pattern, "flavor": "python-re", "captures": sorted(names)}
