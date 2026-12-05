"""Read current headlines from a small, bounded public RSS provider."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree

import httpx

BBC_FEED = "https://feeds.bbci.co.uk/news/rss.xml"
BING_FEED = "https://www.bing.com/news/search"
NEWS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_news_headlines",
        "description": "Read current news headlines with source and publication time. Omit query for top news. "
                       "For current conditions or reference facts, use web search or fetch instead.",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "query": {"type": "string", "maxLength": 200,
                          "description": "Optional news topic or place."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 5},
            },
        },
    },
}


def _article_url(link: str) -> str:
    parts = urlsplit(link)
    if parts.hostname == "www.bing.com" and parts.path == "/news/apiclick.aspx":
        link = parse_qs(parts.query).get("url", [""])[0]
        parts = urlsplit(link)
    return link if parts.scheme in {"https", "http"} and parts.hostname and not parts.username else ""


def parse_headlines(payload: bytes, *, provider: str, limit: int, now: datetime) -> list[dict]:
    source_text = payload.decode("utf-8-sig")
    if "<!DOCTYPE" in source_text.upper() or "<!ENTITY" in source_text.upper():
        raise ValueError("unsupported declarations in the news feed")
    root = ElementTree.fromstring(source_text)
    headlines = []
    seen = set()
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = _article_url((item.findtext("link") or "").strip())
        published = (item.findtext("pubDate") or "").strip()
        try:
            instant = parsedate_to_datetime(published)
        except (ValueError, TypeError):
            continue
        if instant.tzinfo is None or instant < now - timedelta(days=7) or instant > now + timedelta(minutes=15):
            continue
        if not title or not link or link in seen:
            continue
        seen.add(link)
        publisher = next(
            ((element.text or "").strip() for element in item if element.tag.rsplit("}", 1)[-1].lower() == "source"),
            "",
        )
        headlines.append({
            "headline": title[:260], "url": link, "publisher": publisher or provider,
            "published_at": instant.astimezone(timezone.utc).isoformat(),
        })
        if len(headlines) == limit:
            break
    return headlines


def get_headlines(arguments: dict) -> dict:
    query = arguments.get("query", "")
    limit = arguments.get("limit", 3)
    if not isinstance(query, str) or len(query) > 200 or type(limit) is not int or not 1 <= limit <= 5:
        return {"ok": False, "error": "invalid_news_arguments"}
    query = query.strip()
    url, provider = (BING_FEED, "Bing News") if query else (BBC_FEED, "BBC News")
    params = {"q": query, "format": "rss", "setlang": "en-US"} if query else None
    try:
        with httpx.stream("GET", url, params=params, follow_redirects=False, timeout=8,
                          trust_env=False, headers={"Accept": "application/rss+xml, application/xml, text/xml"}) as response:
            response.raise_for_status()
            payload = bytearray()
            for chunk in response.iter_bytes():
                if len(payload) + len(chunk) > 1024 * 1024:
                    raise ValueError("oversize feed")
                payload.extend(chunk)
        results = parse_headlines(bytes(payload), provider=provider, limit=limit,
                                  now=datetime.now(timezone.utc))
    except (httpx.HTTPError, ValueError, ElementTree.ParseError):
        return {"ok": False, "error": "news_feed_unavailable", "provider": provider}
    if not results:
        return {"ok": False, "error": "no_recent_headlines", "provider": provider}
    return {"ok": True, "provider": provider, "results": results,
            "evidence": "Current feed headlines with publication times. Attribute each story to its publisher."}
