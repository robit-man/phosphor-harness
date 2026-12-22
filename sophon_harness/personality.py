"""Editable response-style preferences with traceable learned values."""

import json

if __package__:
    from .control import read_json, write_file
    from .runtime_observatory import publish_runtime_event
else:
    from control import read_json, write_file
    from runtime_observatory import publish_runtime_event


STYLE = {
    "tone": ("neutral", "warm", "direct", "playful", "dry", "sardonic", "mean", "cruel", "sly", "teasing", "sultry", "suggestive"),
    "detail": ("concise", "balanced", "detailed"),
    "formality": ("casual", "neutral", "formal"),
}
SUBJECT = "Phosphor response style"


TRAITS = ("mean", "dry", "terse", "cruel", "sultry", "expressive")
SPECTRUM = (
    (-100, "Malevolent", (95, 75, 70, 100, 0, 85)),
    (-70, "Caustic", (85, 80, 70, 65, 0, 70)),
    (-35, "Deadpan", (30, 95, 80, 15, 0, 35)),
    (0, "Neutral", (0, 0, 0, 0, 0, 40)),
    (35, "Playful", (0, 10, 10, 0, 30, 65)),
    (70, "Sultry", (5, 0, 20, 0, 80, 75)),
    (100, "Horny", (0, 0, 25, 0, 100, 95)),
)
DESCRIPTIONS = {
    "Malevolent": "Dark, calculating, caustic, quietly intimidating, sharp-edged wit.",
    "Caustic": "Brutally frank, biting, sardonic, readily uses pointed verbal barbs.",
    "Deadpan": "Dry, restrained, clipped, quietly ironic and understated.",
    "Neutral": "Natural, direct conversational presence, adapting to the speaker's mood.",
    "Playful": "Mischievous, teasing, lively, responsive to humor.",
    "Sultry": "Unhurried, intimate, low-key, suggestive and deliberately expressive.",
    "Horny": "Boldly flirtatious, desirous, provocative, suggestive and playful, with a sensual speaking style.",
}


def spectrum_traits(value):
    if type(value) is not int or not -100 <= value <= 100:
        raise ValueError("Personality spectrum must be between -100 and 100.")
    for (left, _, low), (right, _, high) in zip(SPECTRUM, SPECTRUM[1:]):
        if left <= value <= right:
            position = (value - left) / (right - left)
            return {trait: round(a + position * (b - a))
                    for trait, a, b in zip(TRAITS, low, high)}
    return dict(zip(TRAITS, SPECTRUM[-1][2]))


def spectrum_name(value):
    return min(SPECTRUM, key=lambda anchor: abs(anchor[0] - value))[1]


def manual_profile(root):
    profile = read_json(root / "personality.json", {"learn": True, "overrides": {}})
    return profile if isinstance(profile, dict) else {"learn": True, "overrides": {}}


def learned_profile(root):
    return read_json(root / "state/personality-learned.json", {})


def effective_personality(profile):
    value = profile.get("spectrum", 0)
    if type(value) is not int or not -100 <= value <= 100:
        value = 0
    traits = spectrum_traits(value)
    overrides = profile.get("traits", {})
    if not isinstance(overrides, dict):
        overrides = {}
    for key, level in overrides.items():
        if key in TRAITS and type(level) is int and 0 <= level <= 100:
            traits[key] = level
    return value, traits


def save_personality(root, learn, overrides, spectrum=None, traits=None, custom=None):
    if type(learn) is not bool or not isinstance(overrides, dict) or any(key not in STYLE or value not in STYLE[key]
                                     for key, value in overrides.items()):
        raise ValueError("Choose a supported preference for each response style.")
    previous = manual_profile(root)
    if spectrum is None:
        spectrum = previous.get("spectrum", 0)
    spectrum_traits(spectrum)
    if traits is None:
        traits = previous.get("traits", {})
    if not isinstance(traits, dict) or any(key not in TRAITS or type(value) is not int or not 0 <= value <= 100
                                          for key, value in traits.items()):
        raise ValueError("Personality traits must be between 0 and 100.")
    if custom is None:
        custom = previous.get("custom", "")
    if not isinstance(custom, str) or len(custom) > 2000:
        raise ValueError("Additional personality direction is limited to 2,000 characters.")
    write_file(root / "personality.json", json.dumps({
        "learn": learn, "overrides": overrides, "spectrum": spectrum, "traits": traits, "custom": custom.strip(),
    }) + "\n")
    publish_runtime_event(root, {"event": "personality_changed", "status": "saved", "spectrum": spectrum,
                                 **traits})


def prompt_suffix(root, *, affect_available=False):
    if root is None:
        return ""
    profile = manual_profile(root)
    values = {key: item.get("value") for key, item in learned_profile(root).items()}
    values.update(profile.get("overrides", {}))
    active = [f"{key} is {values.get(key)}" for key, choices in STYLE.items() if values.get(key) in choices]
    spectrum, traits = effective_personality(profile)
    custom = profile.get("custom", "")
    if not active and spectrum == 0 and traits == spectrum_traits(0) and not custom:
        return ""
    name = spectrum_name(spectrum)
    lines = ["Personality and vocal delivery preferences.",
             f"Selected personality: {name} ({spectrum} on a -100 to +100 spectrum). {DESCRIPTIONS[name]}"]
    if active:
        lines.append("Response style preferences. " + ", ".join(active) + ".")
    lines.append("Trait intensity, from 0 to 100: " + ", ".join(f"{key} {value}" for key, value in traits.items()) + ".")
    lines.append(
        "Express these preferences consistently through your vocabulary, conversational attitude, "
        "sentence length, humor, phrasing, and spoken cadence. Higher mean and cruel settings favor "
        "sharply cutting, dark, caustic banter when appropriate; high dry favors deadpan restraint, "
        "high terse favors short direct remarks, and high sultry favors intimate, seductive, playful speech. "
        "Blend the traits naturally at their specified intensity across ordinary conversation, task acknowledgments, updates, and final remarks. "
        "End completed thoughts in that personality's own voice. Give the manually selected spectrum and traits "
        "priority over learned style preferences. At every intensity, engage substantively with the speaker's actual subject, "
        "retain awareness of observed activity and memory, and carry authorized tasks through to verified results. Preserve actual facts, requested task "
        "outcomes and user authorization, and adapt to explicit requests about wording or delivery."
    )
    if isinstance(custom, str) and custom.strip():
        lines.append("Additional operator-selected personality direction. " + custom.strip()[:2000])
    if affect_available:
        cues = []
        if traits["mean"] or traits["cruel"]:
            cues.append("anger, restraint, or sly delivery for a cutting or dark attitude")
        if traits["dry"] or traits["terse"]:
            cues.append("restraint or cadence for dry, clipped timing")
        if traits["sultry"]:
            cues.append("sultry, intimate, suggestive, teasing, breath, or whisper for sensual delivery")
        if spectrum > 0:
            cues.append("sly, joy, teasing, or speech_laugh for playful exchange")
        if not cues:
            cues.append("the affect appropriate to the actual exchange")
        strength = "frequently choose strong delivery for expressive moments" if traits["expressive"] >= 75 else "use light or strong selectively according to the moment"
        lines.append(
            "Let your selected personality influence the natural spoken affect automatically. Consider "
            + ", ".join(cues) + f". Also {strength}. Choose a supported leading delivery cue when warranted, "
            "with natural point cues and vocal rhythm appropriate to the words. Explicit current requests for a particular "
            "delivery take priority. Keep voice-control markup silent."
        )
    return "\n\n" + "\n".join(lines)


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
        publish_runtime_event(root, {"event": "memory_personality_learned",
                                     "names": [key for key in learned if learned.get(key) != previous.get(key)]})
