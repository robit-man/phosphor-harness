import re
import unittest

from sophon_harness.regex_tools import build_regex


class RegexToolsTests(unittest.TestCase):
    def test_typed_parts_match_and_capture_complete_line(self):
        result = build_regex({"parts": [
            {"kind": "literal", "value": "Batch+["},
            {"kind": "shape", "value": "A00", "capture": "batch"},
            {"kind": "literal", "value": "] "},
            {"kind": "choice", "choices": ["red", "blue+"], "capture": "tag"},
            {"kind": "literal", "value": " "},
            {"kind": "quoted_text", "value": "'"},
        ]})
        rule = re.compile(result["pattern"])
        match = rule.fullmatch(r"Batch+[X90] blue+ 'it\'s \\ fine'")
        self.assertEqual(match.groupdict(), {"batch": "X90", "tag": "blue+"})
        self.assertIsNone(rule.search(r"Batch+[X90] blue+ 'bad\x'"))
        self.assertIsNone(rule.search("Batch+[X90] blue+ 'ok' trailing"))

    def test_error_receipt_for_duplicate_groups(self):
        part = {"kind": "shape", "value": "AA", "capture": "reference"}
        self.assertEqual(build_regex({"parts": [part, part]})["error"], "ToolInputError")
