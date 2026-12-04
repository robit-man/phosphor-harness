from datetime import datetime, timezone
import unittest

from sophon_harness.news import parse_headlines


class NewsTest(unittest.TestCase):
    def test_expired_and_unsafe_feed_items_are_excluded(self):
        payload = b"""<rss><channel>
        <item><title>Fixture</title><link>https://example.com/article</link>
        <pubDate>Fri, 04 Dec 2026 12:00:00 GMT</pubDate></item>
        <item><title>Expired</title><link>https://example.com/old</link>
        <pubDate>Sun, 01 Nov 2026 12:00:00 GMT</pubDate></item>
        <item><title>Unsafe</title><link>file:///private</link>
        <pubDate>Fri, 04 Dec 2026 12:00:00 GMT</pubDate></item>
        </channel></rss>"""
        rows = parse_headlines(payload, provider="Fixture", limit=3,
                               now=datetime(2026, 12, 4, 15, tzinfo=timezone.utc))
        self.assertEqual([row["headline"] for row in rows], ["Fixture"])
        self.assertEqual(rows[0]["publisher"], "Fixture")


if __name__ == "__main__":
    unittest.main()
