import unittest

from scripts.context_size import select_orin_context


class ContextSizingTests(unittest.TestCase):
    def test_automatic_orin_context_respects_memory_thresholds(self):
        for available, expected in (
            (17_000_000, 8_192), (21_499_999, 8_192), (21_500_000, 16_384),
            (23_499_999, 16_384), (23_500_000, 32_768), (49_000_000, 32_768),
        ):
            with self.subTest(available=available):
                self.assertEqual(select_orin_context(available), expected)
