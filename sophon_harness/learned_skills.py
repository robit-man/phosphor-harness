"""Induce a browser procedure from independently verified tool effects."""

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
from unicodedata import normalize
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx


FOLLOW_LINK = "follow_verified_browser_link"
FOLLOW_LINK_SCHEMA = {
    "type": "function", "function": {
        "name": FOLLOW_LINK,
        "description": "Open a visible same-site browser link by its exact label. This call handles inspection, "
                       "clicking, and independent verification and returns the verified page title. "
                       "For a requested sequence, set then_follow to the remaining labels in order. "
                       "The browser verifies each hop before continuing.",
        "parameters": {"type": "object", "properties": {
            "label": {"type": "string", "minLength": 1, "maxLength": 160},
            "then_follow": {
                "type": "array", "maxItems": 2,
                "items": {"type": "string", "minLength": 1, "maxLength": 160},
                "description": "Subsequent named links the user asked to follow. Repeat a label when requested.",
            },
            "final_action": {
                "type": "boolean",
                "description": "Set true if this is the last requested browser action. Other requested tools can still run.",
            },
        }, "required": ["label"], "additionalProperties": False},
    },
}
PLAN = ("snapshot", "click_observed_link", "verify_destination")
_LOGGER = logging.getLogger(__name__)
_BROWSER_ERRORS = (httpx.HTTPError, KeyError, TypeError, ValueError)


def _page_url(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 2048:
        return None
    try:
        url = urlsplit(value)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.password is not None):
            return None
        return urlunsplit((url.scheme, url.netloc.lower(), url.path or "/", url.query, ""))
    except ValueError:
        return None


def _resolve(base, href):
    """Resolve a page-relative link such as /robotaxi against the page it appeared on."""
    if not isinstance(href, str) or not href or not isinstance(base, str):
        return href
    from urllib.parse import urljoin

    try:
        return urljoin(base, href)
    except ValueError:
        return href


def _page(receipt):
    if (receipt.get("rendered") is True and not receipt.get("error") and not receipt.get("navigation_error")
            and receipt.get("ok") is not False and receipt.get("title")):
        return _page_url(receipt.get("url"))
    return None


def _label(value):
    return normalize("NFC", " ".join(value.split())).casefold() if isinstance(value, str) else ""


@dataclass(frozen=True)
class LinkEvidence:
    source: str
    destination: str
    element_id: str
    label: str = ""


def _links(receipt):
    source = _page(receipt)
    elements = receipt.get("elements")
    if not source or not isinstance(elements, list):
        return {}
    origin = urlsplit(source)[:2]
    found = {}
    for row in elements:
        if not isinstance(row, dict) or row.get("tag") != "a":
            continue
        target = _page_url(_resolve(source, row.get("href")))
        element = row.get("id")
        if not target or urlsplit(target)[:2] != origin or target == source or not isinstance(element, str) or not element:
            continue
        labels = [row.get(key) for key in ("text", "label", "name") if _label(row.get(key))]
        if labels:
            names = {_label(label) for label in labels}
            found[element] = (names, LinkEvidence(source, target, element, labels[0]))
    return found


class SkillStore:
    """Owner-local evidence, promotion, and retirement for compiled procedures."""

    def __init__(self, path: Path, scope: str):
        self.path, self.scope = path, scope
        self.suspended = False

    def _open(self):
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        db = sqlite3.connect(self.path, timeout=2)
        db.executescript("""
            CREATE TABLE IF NOT EXISTS skill_effects(
                scope TEXT, name TEXT, source TEXT, destination TEXT, turn_id TEXT, observed_at REAL,
                PRIMARY KEY(scope, name, source, destination)
            );
            CREATE TABLE IF NOT EXISTS skill_replays(
                scope TEXT, name TEXT, verified INTEGER, checked_at REAL
            );
            CREATE INDEX IF NOT EXISTS skill_replays_recent ON skill_replays(scope, name, verified, checked_at);
        """)
        return db

    def _fingerprint(self, url):
        # Query variations do not create new supporting pages.
        resource = urlunsplit((*urlsplit(url)[:3], "", ""))
        return sha256((self.scope + "\0" + resource).encode()).hexdigest()

    def observe(self, evidence, turn_id):
        if self.suspended:
            self.replay(False)
        with closing(self._open()) as db, db:
            db.executemany("""
                INSERT INTO skill_effects VALUES(?,?,?,?,?,?)
                ON CONFLICT(scope, name, source, destination) DO UPDATE SET
                    turn_id=excluded.turn_id, observed_at=excluded.observed_at
                WHERE skill_effects.observed_at <= (
                    SELECT coalesce(max(checked_at),0) FROM skill_replays
                    WHERE scope=excluded.scope AND name=excluded.name AND verified=0
                ) AND excluded.observed_at > skill_effects.observed_at
            """, ((self.scope, FOLLOW_LINK, self._fingerprint(link.source),
                   self._fingerprint(link.destination), turn_id, observed_at) for link, observed_at in evidence))

    def replay(self, verified):
        if not verified:
            self.suspended = True
        with closing(self._open()) as db, db:
            db.execute("INSERT INTO skill_replays VALUES(?,?,?,?)",
                       (self.scope, FOLLOW_LINK, int(verified), time.time()))
        self.suspended = False

    def status(self):
        empty = {"name": FOLLOW_LINK, "plan": list(PLAN), "evidence": 0, "promoted": False, "stage": "unobserved",
                 "verified_replays": 0, "failed_verifications": 0}
        if self.suspended:
            return {**empty, "stage": "suspended"}
        if not self.path.exists():
            return empty
        try:
            with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as db:
                verified, failed, cutoff = db.execute("""
                    SELECT coalesce(sum(verified),0), coalesce(sum(1-verified),0),
                           coalesce(max(CASE WHEN verified=0 THEN checked_at END),0)
                    FROM skill_replays WHERE scope=? AND name=?
                """, (self.scope, FOLLOW_LINK)).fetchone()
                count, pair_verified = db.execute("""
                    WITH eligible AS (
                        SELECT source, destination, turn_id FROM skill_effects
                        WHERE scope=? AND name=? AND observed_at>?
                    )
                    SELECT (SELECT count(*) FROM eligible), EXISTS (
                        SELECT 1 FROM eligible first JOIN eligible second
                        ON first.source <> second.source AND first.destination <> second.destination
                        AND first.turn_id <> second.turn_id
                    )
                """, (self.scope, FOLLOW_LINK, cutoff)).fetchone()
            # The first trusted case induces a candidate. Distinct pages and
            # destinations supply a prospective confirmation before exposure.
            promoted = bool(pair_verified)
            stage = "promoted" if promoted else "candidate" if count else "retired" if failed else "unobserved"
            return {**empty, "evidence": count, "promoted": promoted, "stage": stage,
                    "verified_replays": verified, "failed_verifications": failed}
        except (OSError, sqlite3.Error):
            _LOGGER.warning("Could not read the local browser skill store")
            return empty


def _verify(link, clicked, browser, cancelled):
    action_receipt = clicked.get("action_receipt")
    if (cancelled.is_set() or _page(clicked) != link.destination
            or not isinstance(action_receipt, dict) or action_receipt.get("action") != "click"):
        return None
    try:
        verified = browser({"action": "snapshot"})
    except _BROWSER_ERRORS:
        return None
    if not cancelled.is_set() and _page(verified) == link.destination and verified.get("title") == clicked.get("title"):
        return verified
    return None


class BrowserLearningTurn:
    def __init__(self, browser, store):
        self.browser, self.store = browser, store
        self.turn_id = uuid4().hex
        self.links = {}
        self.evidence = []
        self.observed_urls = set()

    def grounded_navigation(self, url, user_text):
        target = _page_url(url)
        if not target:
            return False
        if target in self.observed_urls:
            return True
        if not isinstance(user_text, str):
            return False
        tokens = user_text.split()
        punctuation = ".,;!?()[]<>\"'`"
        for token in tokens:
            if _page_url(token.rstrip(".,;!?")) == target:
                return True
            literal = token.strip(punctuation)
            if _page_url(literal) == target:
                return True
            if "://" not in literal and "." in literal and "@" not in literal:
                domain_url = urlsplit(target).scheme + "://" + literal
                if _page_url(domain_url) == target:
                    return True
        # Speech recognition can render the explicitly spoken port as a
        # separate field. That grounds the endpoint, with no path or query.
        address = urlsplit(target)
        try:
            port_number = address.port
        except ValueError:
            return False
        if address.path != "/" or address.query or not port_number:
            return False
        for host, field, value in zip(tokens, tokens[1:], tokens[2:]):
            port = value.strip(punctuation)
            if (host.strip(punctuation).casefold() == address.hostname.casefold()
                    and field.strip(punctuation).casefold() == "port"
                    and port.isascii() and port.isdecimal() and len(port) <= 5 and int(port) == port_number):
                return True
        return False

    def remember_urls(self, receipt, *, fields=(), elements=()):
        for name in fields:
            if url := _page_url(receipt.get(name)):
                self.observed_urls.add(url)
        for key, field in elements:
            rows = receipt.get(key)
            if isinstance(rows, list):
                self.observed_urls.update(url for row in rows if isinstance(row, dict)
                                          and (url := _page_url(row.get(field))))

    def observe(self, arguments, receipt, cancelled):
        if page := _page(receipt):
            self.remember_urls(receipt, fields=("url",))
            elements = receipt.get("elements")
            if isinstance(elements, list):
                self.observed_urls.update(url for row in elements if isinstance(row, dict)
                                          and (url := _page_url(_resolve(page, row.get("href")))))
        action = arguments.get("action", "snapshot")
        if action == "snapshot":
            self.links = _links(receipt)
            return
        identifier = arguments.get("element_id")
        entry = self.links.get(identifier) if action == "click" and isinstance(identifier, str) else None
        self.links = {}
        if entry is not None and _verify(entry[1], receipt, self.browser, cancelled) is not None:
            self.evidence.append((entry[1], time.time()))
            receipt["skill_effect_verified"] = True

    def settle(self):
        if self.evidence:
            try:
                self.store.observe(self.evidence, self.turn_id)
            except (OSError, sqlite3.Error):
                _LOGGER.warning("Could not persist verified browser workflow evidence")


def _record_replay(store, verified):
    try:
        store.replay(verified)
    except (OSError, sqlite3.Error):
        _LOGGER.warning("Could not record the learned browser workflow replay")


def follow_link(arguments, store, browser, cancelled):
    remaining = arguments.get("then_follow", [])
    final_action = arguments.get("final_action", False)
    if (set(arguments) - {"label", "then_follow", "final_action"} or type(final_action) is not bool
            or not isinstance(remaining, list) or len(remaining) > 2):
        return {"ok": False, "error": "ToolInputError", "message": "Supply up to three visible link labels in order."}
    labels = [arguments.get("label"), *remaining]
    if any(not isinstance(label, str) or not _label(label) or len(label) > 160 for label in labels):
        return {"ok": False, "error": "ToolInputError", "message": "Supply the visible link label for each hop."}
    if not store.status()["promoted"]:
        return {"ok": False, "error": "skill_unavailable", "message": "No verified link workflow is active."}
    if cancelled.is_set():
        return {"ok": False, "error": "skill_cancelled"}
    try:
        snapshot = browser({"action": "snapshot"})
    except _BROWSER_ERRORS:
        return {"ok": False, "error": "skill_browser_unavailable", "message": "The browser did not return a usable receipt."}
    verified_hops = []
    for label in labels:
        if cancelled.is_set():
            return {"ok": False, "error": "skill_cancelled", "verified_hops": verified_hops}
        normalized = _label(label)
        observed_links = _links(snapshot)
        matches = [link for names, link in observed_links.values() if normalized in names]
        if len(matches) != 1:
            observed_labels = list(dict.fromkeys(link.label for _, link in observed_links.values()
                                                  if len(link.label) <= 100))[:8]
            return {"ok": False, "error": "skill_link_unconfirmed", "matching_links": len(matches),
                    "observed_link_labels": observed_labels, "verified_hops": verified_hops,
                    "message": "No click was made for this hop. Use a unique matching label. "
                               "If the spoken label is unclear or ambiguous, ask for confirmation."}
        target = matches[0]
        try:
            clicked = browser({"action": "click", "element_id": target.element_id})
            verified = _verify(target, clicked, browser, cancelled)
        except _BROWSER_ERRORS:
            verified = None
        if cancelled.is_set():
            return {"ok": False, "error": "skill_cancelled", "verified_hops": verified_hops}
        if verified is None:
            _record_replay(store, False)
            return {"ok": False, "error": "skill_destination_unverified", "verified_hops": verified_hops,
                    "message": "The browser could not independently confirm this destination."}
        snapshot = verified
        verified_hops.append({"title": verified["title"], "url": verified["url"]})
    _record_replay(store, True)
    return {"ok": True, "skill_effect_verified": True, **verified_hops[-1], "verified_hops": verified_hops,
            "verified_steps": list(PLAN), "final_action": final_action}
