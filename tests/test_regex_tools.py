import re
import unittest

from sophon_harness.regex_tools import build_regex, infer_field_regex, read_regex_example, tighten_quoted_escapes


class RegexToolsTests(unittest.TestCase):
    def test_quoted_escape_repair_preserves_the_surrounding_pattern(self):
        loose = r'code=(?P<code>[A-Z]{2}) msg="(?:[^"\\]|\\.)*" count=[0-9]+'
        fixed = tighten_quoted_escapes(loose)
        rule = re.compile(fixed)
        self.assertEqual(rule.fullmatch(r'code=XY msg="a \"quote\" and \\ slash" count=87').group("code"), "XY")
        self.assertIsNone(rule.fullmatch(r'code=XY msg="a \q" count=87'))
        self.assertIsNone(rule.fullmatch(r'code=XY msg="a" count=87x'))
        self.assertIsNone(tighten_quoted_escapes(loose + " " + loose))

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

    def test_example_reader_uses_a_positive_workspace_fixture(self):
        calls = []

        def invoke(name, arguments):
            calls.append((name, arguments))
            if arguments["action"] == "list":
                return {"path": "/work/session", "entries": [
                    {"path": "negative.txt", "kind": "file"},
                    {"path": "observations-valid.log", "kind": "file"},
                    {"path": "../positive-secret.txt", "kind": "file"},
                ]}
            return {"path": "/work/session/observations-valid.log", "content": "\nRecord 123\nRecord 456\n"}

        self.assertEqual(read_regex_example(invoke), {"available": True, "example": "Record 123",
                                                      "examples": ["Record 123", "Record 456"],
                                                      "source": "observations-valid.log"})
        self.assertEqual(calls[-1], ("workspace_file", {"action": "read", "path": "observations-valid.log",
                                                        "max_chars": 2048}))

    def test_structured_records_infer_fields_and_numeric_capture(self):
        result = infer_field_regex({"captures": [
            {"field": "code", "name": "reference", "part": "value"},
            {"field": "volume", "name": "amount", "part": "number"},
        ]}, {"examples": [
            'row code=XR-120 tier=red volume=0KB comment="note"',
            'row code=NN-009 tier=blue volume=14KB comment="more text"',
        ]})
        rule = re.compile(result["pattern"])
        match = rule.fullmatch('row code=HJ-208 tier=blue volume=7KB comment="hello \\"world\\""')
        self.assertEqual(match.groupdict(), {"reference": "HJ-208", "amount": "7"})
        self.assertIsNone(rule.fullmatch('row code=HJ-208 tier=yellow volume=7KB comment=""'))
        self.assertIsNone(rule.fullmatch('row code=HJ-208 tier=blue volume=07KB comment=""'))

    def test_structured_records_can_read_explicit_captures_from_specification(self):
        source = {"examples": ["ref=YT-12 bytes=4kb", "ref=JD-44 bytes=10kb"]}
        spec = "Capture ref in the named group code. Capture the bytes digits in the group amount before the unit."
        result = infer_field_regex({}, source, spec)
        matched = re.fullmatch(result["pattern"], "ref=RA-70 bytes=6kb")
        self.assertEqual(matched.groupdict(), {"code": "RA-70", "amount": "6"})
