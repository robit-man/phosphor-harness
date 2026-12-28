"""Small, source-linked historical observations for the first native voice request."""
import re


# Ignore conversational function words when finding shared topics. The
# adapter's lexical and graph ranks still determine the order of the hits.
_COMMON = frozenset("""
a an and are as at be but can could did do does for from had has have he her here
him his how i if in is it its just me my of on or our please she so that the their
them there these they this those to us was we were what when where which who why
will with would you your about tell say said know remember recall
""".split())


def terms(text):
    return set(re.findall(r"\w+", text.casefold())) - _COMMON


def eligible(source):
    provenance = source.get("provenance", {})
    return (source.get("modality") == "speech"
            and source.get("authority") == "unattributed"
            and provenance.get("speech_addressee") == "SELF"
            and provenance.get("conversation_eligible") is True
            and not provenance.get("recorded_validation")
            and source.get("annotations", {}).get("conversation_eligible") is True)


def recall_for_speech(memory, owner, transcript):
    """Search the existing owner index. Never scan dense vectors or call a model."""
    query = terms(transcript)
    if not query:
        return []
    scope = memory._scope(memory._key(owner), create=False)
    if scope is None:
        return []
    with scope.lock:
        if scope.closed:
            return []
        result = scope.store.search(" ".join(sorted(query)), conversation_only=True,
                                    modalities=("speech",), limit=8)
    sources = {row["event_id"]: row for row in result["results"] if eligible(row)}
    blocked = set()
    facts = {}
    for fact in result["facts"]:
        support = fact["support"]
        ids = {item["event_id"] for item in support}
        if fact["valid_to"] is not None:
            blocked.update(ids)
            continue
        if (fact["epistemic_status"] != "explicit" or not ids <= sources.keys()
                or not all(eligible(item) for item in support)):
            continue
        key = (fact["subject"].casefold(), fact["predicate"].casefold())
        facts.setdefault(key, []).append(fact)

    items = []
    for group in facts.values():
        if len({fact["object"].casefold() for fact in group}) != 1:
            # An unresolved correction must not turn into a confident assertion.
            blocked.update(item["event_id"] for fact in group for item in fact["support"])
            continue
        fact = max(group, key=lambda row: row["valid_from"])
        if not (query & terms(fact["subject"] + " " + fact["predicate"])):
            continue
        for source in fact["support"]:
            if source["event_id"] in blocked:
                continue
            quote = source["quote"]
            if fact["object"].casefold() in quote.casefold() and len(quote) <= 180:
                items.append({"event_id": source["event_id"], "quote": quote})
                break

    for event_id, row in sources.items():
        if event_id in blocked or "lexical" not in row["channels"] or row["text_truncated"]:
            continue
        text = row["text"].strip()
        shared = query & terms(text)
        if len(shared) < 2 and not any(len(word) >= 5 for word in shared):
            continue
        if len(text) <= 180 and text.casefold() != transcript.strip().casefold():
            items.append({"event_id": event_id, "quote": text})
    unique = {}
    for item in items:
        unique.setdefault(item["quote"].casefold(), item)
    return list(unique.values())[:2]
