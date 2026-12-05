"""Build complete-line Python regex patterns from typed components."""

from __future__ import annotations

import json
import re
import subprocess
import sys


KINDS = ("literal", "choice", "shape", "date_format", "unsigned_integer", "quoted_text")
REGEX_BUILD_TOOL = {
    "type": "function",
    "function": {
        "name": "regex_build",
        "description": ("Build a complete-line Python regex from typed components. With an actual valid example, "
                        "give the verbatim span for each varying field and the tool preserves all other text. "
                        "Shape uses A for uppercase ASCII, a for lowercase, and 0 for a digit, such as AA-0000. "
                        "Date format accepts strftime directives. Quoted text takes the quote delimiter as its value."),
        "parameters": {
            "type": "object", "required": ["parts"], "additionalProperties": False,
            "properties": {"example": {"type": "string", "maxLength": 512,
                                      "description": "An observed valid line which the complete pattern must match."},
                           "parts": {
                "type": "array", "minItems": 1, "maxItems": 24,
                "items": {"type": "object", "required": ["kind"], "additionalProperties": False, "properties": {
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "value": {"type": "string", "maxLength": 128,
                              "description": "Literal, shape, date format, or quote delimiter."},
                    "choices": {"type": "array", "minItems": 1, "maxItems": 12,
                                "items": {"type": "string", "maxLength": 128}},
                    "capture": {"type": "string", "maxLength": 40, "description": "Optional named capture."},
                    "span": {"type": "string", "minLength": 1, "maxLength": 128,
                             "description": "Verbatim example substring this component replaces."},
                    "after": {"type": "string", "maxLength": 128,
                              "description": "Optional fixed prefix immediately before a repeated example span."},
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
        example = arguments.get("example")
        if example is not None and (not isinstance(example, str) or len(example) > 512):
            raise ValueError("provide one valid example of at most 512 characters")
        spans = any(isinstance(part, dict) and "span" in part for part in parts)
        if spans and not example:
            raise ValueError("provide the actual example when using spans")
        for part in parts:
            fragment = _component(part)
            name = part.get("capture")
            if name is not None:
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,39}", name) or name in names:
                    raise ValueError("capture names must be unique Python identifiers")
                names.add(name)
                fragment = f"(?P<{name}>{fragment})"
            if spans:
                span, after = part.get("span"), part.get("after", "")
                if not isinstance(span, str) or not span or len(span) > 128 or not isinstance(after, str):
                    raise ValueError("each component needs a verbatim example span")
                anchor = after + span
                start = example.find(anchor)
                if start == -1 or example.find(anchor, start + 1) != -1:
                    raise ValueError(f"span {span!r} must occur once; use the preceding literal to distinguish repeats")
                start += len(after)
                fragments.append((start, start + len(span), fragment))
            else:
                fragments.append(fragment)
        if spans:
            assembled = []
            cursor = 0
            for start, end, fragment in sorted(fragments):
                if start < cursor:
                    raise ValueError("example spans must not overlap")
                assembled.extend((re.escape(example[cursor:start]), fragment))
                cursor = end
            fragments = [*assembled, re.escape(example[cursor:])]
        pattern = r"\A" + "".join(fragments) + r"\Z"
        re.compile(pattern)
        if example is not None:
            check = subprocess.run([
                sys.executable, "-c", "import json,re,sys; p,s=json.load(sys.stdin); sys.exit(re.fullmatch(p,s) is None)",
            ], input=json.dumps([pattern, example]), text=True, capture_output=True, timeout=2)
            if check.returncode:
                raise ValueError("the pattern does not match the example; compare each literal and component in input order")
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "ToolInputError", "message": "The regex example check timed out."}
    except (KeyError, AttributeError, ValueError, TypeError, re.error) as error:
        return {"ok": False, "error": "ToolInputError", "message": str(error)}
    return {"pattern": pattern, "flavor": "python-re", "captures": sorted(names),
            "example_matched": example is not None}
