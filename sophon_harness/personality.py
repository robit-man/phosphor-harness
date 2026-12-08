"""Editable response-style preferences with traceable learned values."""

import json

if __package__:
    from .control import read_json, write_file
else:
    from control import read_json, write_file


STYLE = {
    "tone": ("neutral", "warm", "direct", "playful"),
    "detail": ("concise", "balanced", "detailed"),
    "formality": ("casual", "neutral", "formal"),
}
SUBJECT = "Phosphor response style"


def manual_profile(root):
    return read_json(root / "personality.json", {"learn": True, "overrides": {}})


def learned_profile(root):
    return read_json(root / "state/personality-learned.json", {})


def save_personality(root, learn, overrides):
    if type(learn) is not bool or any(key not in STYLE or value not in STYLE[key]
                                     for key, value in overrides.items()):
        raise ValueError("Choose a supported preference for each response style.")
    write_file(root / "personality.json", json.dumps({"learn": learn, "overrides": overrides}) + "\n")


def prompt_suffix(root):
    if root is None:
        return ""
    values = {key: item.get("value") for key, item in learned_profile(root).items()}
    values.update(manual_profile(root).get("overrides", {}))
    active = [f"{key} is {values.get(key)}" for key, choices in STYLE.items() if values.get(key) in choices]
    return "\n\nResponse style preferences: " + "; ".join(active) + "." if active else ""


def update_from_facts(root, facts):
    if not manual_profile(root).get("learn", True):
        return
    previous = learned_profile(root)
    learned = dict(previous)
    for fact in sorted(facts, key=lambda item: item["valid_from"]):
        field, value = fact["predicate"].casefold(), fact["object"].casefold()
        if (fact["subject"].casefold() != SUBJECT.casefold() or fact["epistemic_status"] != "explicit"
                or fact["relation_type"] != "semantic"):
            continue
        if value not in STYLE.get(field, ()):
            matching = [key for key, choices in STYLE.items() if value in choices]
            if len(matching) != 1:
                continue
            field = matching[0]
        for source in fact["support"]:
            provenance = source["provenance"]
            if not (source["authority"] == "user_statement" or (
                source["modality"] == "speech" and provenance.get("speech_addressee") == "SELF"
                and provenance.get("conversation_eligible") is True
            )):
                continue
            if source["occurred_at"] <= learned.get(field, {}).get("at", 0):
                continue
            learned[field] = {"value": value, "quote": source["quote"][:240],
                              "event_id": source["event_id"], "at": source["occurred_at"]}
    if learned != previous:
        write_file(root / "state/personality-learned.json", json.dumps(learned) + "\n")
