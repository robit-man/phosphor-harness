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

    def test_sample_spans_preserve_fixed_text_and_reject_matching_errors(self):
        example = "Ref+[N3] Qty=12 Group=blue Qty=12"
        result = build_regex({"example": example, "parts": [
            {"kind": "choice", "span": "blue", "choices": ["blue", "green"]},
            {"kind": "unsigned_integer", "span": "12", "after": "] Qty=", "capture": "number"},
            {"kind": "shape", "value": "A0", "span": "N3", "capture": "reference"},
        ]})
        self.assertTrue(result["example_matched"])
        rule = re.compile(result["pattern"])
        self.assertEqual(rule.fullmatch("Ref+[K8] Qty=5 Group=green Qty=12").groupdict(),
                         {"reference": "K8", "number": "5"})
        self.assertIsNone(rule.fullmatch("Ref+[K8] Qty=05 Group=green Qty=12"))
        wrong = {"example": example, "parts": [{"kind": "shape", "value": "AA", "span": "N3"}]}
        self.assertIn("does not match the example", build_regex(wrong)["message"])
