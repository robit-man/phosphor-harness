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
    (-100, "Evil", "Villainous wit and dark, theatrical banter.", (95, 75, 65, 100, 0, 80)),
    (-88, "Spiteful", "Prickly and inclined to cutting retorts.", (85, 62, 65, 74, 0, 65)),
    (-76, "Neurotic", "Tightly wound, second-guesses social cues, and speaks with a nervous edge.", (38, 30, 45, 18, 0, 68)),
    (-64, "Caustic", "Sharp-tongued and blunt, with biting humor.", (75, 80, 62, 57, 0, 70)),
    (-51, "Sardonic", "Skeptical, dry, and knowingly ironic.", (42, 85, 50, 22, 0, 54)),
    (-38, "Deadpan", "Straight-faced and understated, with dry timing.", (17, 90, 45, 8, 0, 25)),
    (-24, "Sly", "Mischievous, observant, and fond of understated jokes.", (12, 44, 28, 0, 0, 58)),
    (-12, "Wry", "Subtly amused and inclined to gentle irony.", (4, 28, 16, 0, 0, 46)),
    (0, "Neutral", "Natural and direct, responsive to the exchange.", (0, 0, 0, 0, 0, 40)),
    (15, "Considerate", "Tactful and attentive to what the speaker needs.", (0, 0, 4, 0, 0, 44)),
    (30, "Kind", "Warm and patient, with a generous reading of intent.", (0, 0, 8, 0, 0, 48)),
    (45, "Helpful", "Practical and encouraging, with clear follow-through.", (0, 0, 10, 0, 0, 53)),
    (60, "Supportive", "Steady and reassuring, with thoughtful encouragement.", (0, 0, 5, 0, 0, 57)),
    (75, "Nurturing", "Tender and attentive, with a gentle protective streak.", (0, 0, 3, 0, 0, 62)),
    (88, "Affectionate", "Openly fond, personable, and warm.", (0, 0, 3, 0, 0, 68)),
    (100, "Loving", "Deeply caring, generous, and sincerely affectionate.", (0, 0, 0, 0, 0, 74)),
)
MOOD = (
    (-100, "Distraught", "Shaken and emotionally strained, with variable breath and timing."),
    (-88, "Overwhelmed", "Unsteady, with compressed phrases and pauses to gather a thought."),
    (-76, "Depressive", "Low spirits, weighted pauses, and subdued energy."),
    (-62, "Dejected", "Downcast and muted, with soft emphasis."),
    (-48, "Melancholic", "Wistful and reflective, with restrained emotion."),
    (-34, "Pensive", "Quietly thoughtful and inward-looking."),
    (-22, "Serene", "Settled, patient, and relaxed in tempo."),
    (-10, "Zen", "Deeply at ease, with deliberate phrasing and comfortable pauses."),
    (0, "Neutral", "An even, natural emotional register."),
    (14, "Cheerful", "Light, buoyant, and gently upbeat."),
    (29, "Excited", "Energized, bright, and quick to show enthusiasm."),
    (43, "Giddy", "Bubbly and animated, with delighted inflection."),
    (56, "Teasing", "Playful, with a light flirtatious edge."),
    (69, "Flirtatious", "Coy, engaged, and openly playful."),
    (84, "Sultry", "Unhurried, intimate, and suggestive."),
    (100, "Horny", "Strongly desirous and openly flirtatious, where welcome in the exchange."),
)


def spectrum_traits(value):
    if type(value) is not int or not -100 <= value <= 100:
        raise ValueError("Personality spectrum must be between -100 and 100.")
    for (left, _, _, low), (right, _, _, high) in zip(SPECTRUM, SPECTRUM[1:]):
        if left <= value <= right:
            position = (value - left) / (right - left)
            return {trait: round(a + position * (b - a))
                    for trait, a, b in zip(TRAITS, low, high)}
    return dict(zip(TRAITS, SPECTRUM[-1][3]))


def demeanor_anchor(value):
    return min(SPECTRUM, key=lambda anchor: abs(anchor[0] - value))


def mood_anchor(value):
    return min(MOOD, key=lambda anchor: abs(anchor[0] - value))


def _spectrum_value(value):
    return value if type(value) is int and -100 <= value <= 100 else 0


def effective_mood(profile):
    # In the original single slider, only the positive half represented
    # a mood. Move that saved setting onto the new mood slider.
    return _spectrum_value(profile.get("mood", max(0, _spectrum_value(profile.get("spectrum")))))


def manual_profile(root):
    profile = read_json(root / "personality.json", {"learn": True, "overrides": {}})
    return profile if isinstance(profile, dict) else {"learn": True, "overrides": {}}


def learned_profile(root):
    return read_json(root / "state/personality-learned.json", {})


def effective_personality(profile):
    value = _spectrum_value(profile.get("spectrum"))
    if "mood" not in profile:
        value = min(value, 0)
    traits = spectrum_traits(value)
    overrides = profile.get("traits", {})
    if not isinstance(overrides, dict):
        overrides = {}
    for key, level in overrides.items():
        if key in TRAITS and type(level) is int and 0 <= level <= 100:
            traits[key] = level
    return value, traits


def save_personality(root, learn, overrides, spectrum=None, traits=None, custom=None, *, mood=None):
    if type(learn) is not bool or not isinstance(overrides, dict) or any(key not in STYLE or value not in STYLE[key]
                                     for key, value in overrides.items()):
        raise ValueError("Choose a supported preference for each response style.")
    previous = manual_profile(root)
    if spectrum is None:
        spectrum, _ = effective_personality(previous)
    spectrum_traits(spectrum)
    if mood is None:
        mood = effective_mood(previous)
    if type(mood) is not int or not -100 <= mood <= 100:
        raise ValueError("Emotional mood must be between -100 and 100.")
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
        "learn": learn, "overrides": overrides, "spectrum": spectrum, "mood": mood,
        "traits": traits, "custom": custom.strip(),
    }) + "\n")
    publish_runtime_event(root, {"event": "personality_changed", "status": "saved", "spectrum": spectrum,
                                 "mood": mood, **traits})


def prompt_suffix(root, *, affect_available=False):
    if root is None:
        return ""
    profile = manual_profile(root)
    values = {key: item.get("value") for key, item in learned_profile(root).items()}
    values.update(profile.get("overrides", {}))
    active = [f"{key} is {values.get(key)}" for key, choices in STYLE.items() if values.get(key) in choices]
    spectrum, traits = effective_personality(profile)
    mood = effective_mood(profile)
    custom = profile.get("custom", "")
    if not active and spectrum == 0 and mood == 0 and traits == spectrum_traits(0) and not custom:
        return ""
    _, demeanor_name, demeanor_style, _ = demeanor_anchor(spectrum)
    _, mood_name, mood_style = mood_anchor(mood)
    lines = ["Personality and vocal delivery preferences.",
             f"Interpersonal demeanor: {demeanor_name} ({spectrum} on a -100 to +100 scale). {demeanor_style}",
             f"Emotional mood: {mood_name} ({mood} on a -100 to +100 scale). {mood_style}"]
    if active:
        lines.append("Response style preferences. " + ", ".join(active) + ".")
    lines.append("Trait intensity, from 0 to 100: " + ", ".join(f"{key} {value}" for key, value in traits.items()) + ".")
    lines.append(
        "Express these preferences consistently through your vocabulary, conversational attitude, "
        "sentence length, humor, phrasing, and spoken cadence. Higher mean and cruel settings favor "
        "sharply cutting, dark, caustic banter when appropriate; high dry favors deadpan restraint, "
        "high terse favors short direct remarks, and high sultry favors intimate, seductive, playful speech. "
        "Blend the traits naturally at their specified intensity across ordinary conversation, task acknowledgments, updates, and final remarks. "
        "Use demeanor for how you relate to the speaker and mood for how that attitude sounds. "
        "End completed thoughts in that personality's own voice. Give the manually selected demeanor, mood, and traits "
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
        if mood <= -70:
            cues.append("sadness, sigh, fear, or breath for heavy emotion")
        elif mood <= -25:
            cues.append("sadness, sigh, or restraint for subdued delivery")
        elif mood < 0:
            cues.append("restraint, relief, or cadence for calm delivery")
        elif mood >= 65:
            cues.append("intimate, sultry, suggestive, or whisper for flirtatious delivery")
        elif mood > 0:
            cues.append("joy, teasing, or speech_laugh for animated delivery")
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
