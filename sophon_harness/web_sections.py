"""Read a linked section before the adapter truncates a long public page."""

from html.parser import HTMLParser
import time
from urllib.parse import unquote, urlsplit, urlunsplit


_VOID = frozenset(("area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
                   "param", "source", "track", "wbr"))


class _SectionText(HTMLParser):
    def __init__(self, fragment):
        super().__init__(convert_charrefs=True)
        self.fragment = fragment
        self.stack = []
        self.target_depth = None
        self.complete = False
        self.text = []

    def handle_starttag(self, tag, attrs):
        if self.complete:
            return
        if tag not in _VOID:
            self.stack.append(tag)
        if self.target_depth is not None:
            return
        identifiers = dict(attrs)
        if self.fragment not in (identifiers.get("id"), identifiers.get("name") if tag == "a" else None):
            return
        self.target_depth = len(self.stack)
        if tag in {"a", "span"} and len(self.stack) > 1:
            self.target_depth -= 1
        if tag == "dt" and self.stack[-2:-1] == ["dl"]:
            self.target_depth -= 1

    def handle_endtag(self, tag):
        if self.complete or tag not in self.stack:
            return
        while self.stack.pop() != tag:
            pass
        if self.target_depth is not None and len(self.stack) < self.target_depth:
            self.complete = True

    def handle_data(self, data):
        if self.target_depth is not None and not self.complete and not {"script", "style"}.intersection(self.stack):
            self.text.append(data)


def _section_text(html, fragment):
    parser = _SectionText(fragment)
    parser.feed(html)
    parser.close()
    return " ".join("".join(parser.text).split())


def section_web_tools(base):
    """Keep the pinned adapter's public URL checks, authenticated route and fetch cache."""
    class SectionWebTools(base):
        def fetch(self, session_id, url, max_length=None, response_format=None):
            result = super().fetch(session_id, url, max_length, response_format)
            requested = urlsplit(url.strip())
            if not requested.fragment or result.get("format") != "text":
                return result
            with self._lock:
                session = self._session_locked(session_id, time.monotonic())
                entry = session.fetch_cache.get(url.strip())
            if entry is None or not entry.is_html:
                return result
            excerpt = _section_text(entry.raw_html, unquote(requested.fragment))
            if not excerpt:
                return {**result, "section_found": False}
            limit = int(max_length or 6000)
            destination = urlsplit(result["url"])
            source = urlunsplit(destination._replace(fragment=requested.fragment))
            provenance = {**result["provenance"], "source_url": source}
            return {**result, "url": source, "provenance": provenance, "content": excerpt[:limit],
                    "section_found": True, "section_fragment": requested.fragment,
                    "truncated": len(excerpt) > limit}

    return SectionWebTools
