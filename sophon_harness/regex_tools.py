"""Build complete-line Python regex patterns from typed components."""

from __future__ import annotations

import json
from pathlib import PurePath
import re
import subprocess
import sys


KINDS = ("literal", "choice", "shape", "date_format", "unsigned_integer", "quoted_text")
REGEX_EXAMPLE_TOOL = {
    "type": "function", "function": {
        "name": "regex_example",
        "description": "Read one representative positive example from a named fixture in the current workspace.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}
REGEX_FIELDS_TOOL = {
    "type": "function", "function": {
        "name": "regex_infer_fields",
        "description": ("Infer a regex for structured key=value records from positive workspace examples. "
                        "Omit captures to use the workspace specification. For explicit captures, use number for digits before a unit."),
        "parameters": {"type": "object", "additionalProperties": False, "properties": {
            "captures": {"type": "array", "maxItems": 16, "items": {
                "type": "object", "additionalProperties": False, "required": ["field", "name", "part"],
                "properties": {"field": {"type": "string"}, "name": {"type": "string"},
                               "part": {"type": "string", "enum": ["value", "number"]}},
            }},
        }},
    },
}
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
_UTC = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"
_UINT = r"(?:0|[1-9][0-9]*)"
_NUMBER = re.compile(r"(0|[1-9][0-9]*)([A-Za-z%]{0,12})\Z")
_FIELD = re.compile(r'(?:(?P<key>[A-Za-z_][\w.-]*)=)?(?P<value>"(?:[^"\\\r\n]|\\["\\])*"|[^\s"]+)(?P<gap> +|$)')
_DECLARED_CAPTURE = re.compile(r"\bcapture\s+(?:the\s+)?([A-Za-z_][\w.-]*)([^.?!\n]{0,150}?)"
                               r"\bgroup\s+[`'\"]?([A-Za-z_][A-Za-z0-9_]{0,39})", re.I)


def _read_workspace_fixture(invoke, specifications=False):
    listing = invoke("workspace_file", {"action": "list", "path": ".", "depth": 1})
    root = listing.get("path")
    if not isinstance(root, str):
        return {"available": False, "reason": "workspace listing unavailable"}
    candidates = []
    for entry in listing.get("entries", ()):
        if not isinstance(entry, dict) or entry.get("kind") != "file" or not isinstance(entry.get("path"), str):
            continue
        path = PurePath(entry["path"])
        if (path.is_absolute() or len(path.parts) != 1 or path.suffix.lower() not in {".txt", ".log", ".csv", ".tsv", ".jsonl"}
                or re.search(r"negative|invalid|reject|bad", path.name, re.I)):
            continue
        if specifications and re.search(r"\b(?:spec(?:ification)?|requirements?|contract)\b", path.stem, re.I):
            candidates.append((2, str(path)))
        elif not specifications and re.search(r"positive|valid", path.name, re.I):
            candidates.append((2, str(path)))
        elif not specifications and re.search(r"examples?|samples?", path.name, re.I):
            candidates.append((1, str(path)))
    if not candidates:
        return {"available": False, "reason": "no matching named fixture in the workspace"}
    _, path = max(candidates)
    selected = invoke("workspace_file", {"action": "read", "path": path, "max_chars": 4096 if specifications else 2048})
    source = selected.get("path")
    if not isinstance(source, str) or PurePath(source).parent != PurePath(root):
        return {"available": False, "reason": "the listed example did not resolve inside the workspace"}
    return selected | {"source": path}


def read_regex_example(invoke):
    selected = _read_workspace_fixture(invoke)
    content = selected.get("content", "")
    lines = [line for line in content.splitlines() if line.strip() and len(line) <= 512] if isinstance(content, str) else []
    if selected.get("truncated") and lines:
        lines.pop()
    if lines:
        return {"available": True, "example": lines[0], "examples": lines[:16], "source": selected["source"]}
    return {"available": False, "reason": "no complete example line within the preview"}


def _split_fields(line):
    result = []
    cursor = 0
    for match in _FIELD.finditer(line):
        if cursor != match.start():
            raise ValueError("records must contain space-separated fields with consistent quoting")
        result.append((match["key"], match["value"], match["gap"]))
        cursor = match.end()
    if cursor != len(line) or not result:
        raise ValueError("a record could not be tokenized")
    return result


def _shape_of(value):
    return "".join("A" if "A" <= c <= "Z" else "a" if "a" <= c <= "z" else "0" if "0" <= c <= "9" else c
                   for c in value)


def _infer_value(values, capture):
    name, part = capture or (None, "value")
    if all(re.fullmatch(_UTC, value) for value in values):
        expression = _UTC
    elif all(value.startswith('"') and value.endswith('"') for value in values):
        expression = _component({"kind": "quoted_text", "value": '"'})
    else:
        numbers = [_NUMBER.fullmatch(value) for value in values]
        if all(numbers) and len({match[2] for match in numbers}) == 1 and (part == "number" or len(set(values)) > 1):
            suffix = re.escape(numbers[0][2])
            if part == "number":
                return f"(?P<{name}>{_UINT})" + suffix
            expression = _UINT + suffix
        elif part == "number":
            raise ValueError("a number capture needs canonical integer prefixes and a shared literal suffix")
        elif (len({_shape_of(value) for value in values}) == 1 and len(set(values)) > 1
              and all(re.search(r"[A-Za-z]", value) and re.search(r"[0-9]", value) for value in values)):
            expression = _component({"kind": "shape", "value": _shape_of(values[0])})
        else:
            options = sorted(set(values))
            expression = re.escape(options[0]) if len(options) == 1 else "(?:" + "|".join(map(re.escape, options)) + ")"
    return expression if name is None else f"(?P<{name}>{expression})"


def _requested_captures(specification, fields):
    captures = []
    for label, wording, name in _DECLARED_CAPTURE.findall(specification):
        keys = [key for key in fields if label.casefold() == key.casefold()]
        if not keys:
            keys = [key for key in fields if len(key) >= 3 and label.casefold().startswith(key.casefold())]
        if len(keys) != 1:
            raise ValueError(f"capture {name!r} does not identify a unique field")
        part = "number" if re.search(r"\b(?:digits|integer|numeric)\b", wording, re.I) else "value"
        captures.append({"field": keys[0], "name": name, "part": part})
    return captures


def infer_field_regex(arguments, source, specification=None):
    try:
        examples = source.get("examples", [])
        if not 2 <= len(examples) <= 16:
            raise ValueError("provide at least two positive records")
        records = [_split_fields(line) for line in examples]
        layout = [(key, gap) for key, _, gap in records[0]]
        if any([(key, gap) for key, _, gap in record] != layout for record in records[1:]):
            raise ValueError("positive records must share the same field order and spacing")
        captures = {}
        names = set()
        fields = {key for key, _ in layout if key is not None}
        requested = arguments.get("captures")
        if requested is None:
            if not isinstance(specification, str):
                raise ValueError("give captures explicitly or supply a workspace specification")
            requested = _requested_captures(specification, fields)
        for item in requested:
            field, name, part = item["field"], item["name"], item["part"]
            if (field not in fields or field in captures or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,39}", name)
                    or name in names or part not in {"value", "number"}):
                raise ValueError("captures must name unique known fields and unique group names")
            captures[field] = (name, part)
            names.add(name)
        parts = []
        for index, (key, gap) in enumerate(layout):
            prefix = "" if key is None else re.escape(f"{key}=")
            parts.append(prefix + _infer_value([record[index][1] for record in records], captures.get(key)) + re.escape(gap))
        pattern = r"\A" + "".join(parts) + r"\Z"
        rule = re.compile(pattern)
        if not all(rule.fullmatch(example) for example in examples):
            raise ValueError("the inferred pattern did not match all positive records")
        return {"pattern": pattern, "flavor": "python-re", "captures": sorted(names),
                "example_matched": True, "examples_checked": len(examples), "source": source.get("source")}
    except (KeyError, TypeError, ValueError, re.error) as error:
        return {"ok": False, "error": "ToolInputError", "message": str(error)}


def infer_workspace_field_regex(arguments, invoke):
    source = read_regex_example(invoke)
    spec = _read_workspace_fixture(invoke, specifications=True) if "captures" not in arguments else {}
    return infer_field_regex(arguments, source, spec.get("content"))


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
        if choices is None and "|" in value:
            choices = value.split("|")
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


def tighten_quoted_escapes(pattern):
    """Restrict a unique quoted field's wildcard escape to its delimiter and backslash."""
    replacements = []
    for delimiter in ('"', "'"):
        quote = re.escape(delimiter)
        allowed = rf"\\[{quote}\\]"
        quoted = _component({"kind": "quoted_text", "value": delimiter})
        for strict in (quoted, quoted.replace(r"\r\n", "")):
            loose = strict.replace(allowed, r"\\.")
            if pattern.count(loose) == 1:
                replacements.append((loose, strict))
    if len(replacements) != 1:
        return None
    loose, strict = replacements[0]
    replacement = pattern.replace(loose, strict)
    try:
        re.compile(replacement)
    except re.error:
        return None
    return replacement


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
            if (spans and part.get("kind") == "literal" and part.get("capture") is None
                    and part.get("value", part.get("span")) == part.get("span")):
                continue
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
