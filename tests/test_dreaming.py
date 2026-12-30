from sophon_harness.dreaming import DreamPower, power_facts
from sophon_harness.personality import learned_profile, prompt_suffix, save_personality, update_from_facts
from sophon_harness.preferences import save_preferences


class Budget:
    def __init__(self, *_args, **_kwargs):
        self.runs = 0

    def can_start(self):
        self.runs += 1
        return True

    def should_suspend(self):
        return False


def test_battery_reserve_and_external_power(tmp_path):
    now = [0]
    facts = {"available": True, "external": False, "percentage": 75}
    power = DreamPower(tmp_path, lambda: dict(facts), Budget, clock=lambda: now[0])
    assert not power.can_start()
    save_preferences(tmp_path, {"dream_power": "adaptive"}, restart=False)
    assert power.can_start()
    assert power.budget.runs == 1
    facts["percentage"] = 49
    now[0] += 5
    assert not power.can_start()
    assert power.should_suspend()
    facts["external"] = True
    now[0] += 5
    assert power.can_start()
    assert not power.should_suspend()
    facts["available"] = False
    now[0] += 5
    assert power.should_suspend()


def test_hot_voice_gpu_defers_idle_work_even_on_external_power(tmp_path):
    now = [0]
    facts = {"available": True, "external": True, "percentage": 100, "gpu_thermal_slowdown": False}
    power = DreamPower(tmp_path, lambda: dict(facts), Budget, clock=lambda: now[0])
    assert power.can_start()
    facts["gpu_thermal_slowdown"] = True
    now[0] += 5
    assert not power.can_start()
    assert power.should_suspend()
    assert power.policy()[2] == "Waiting for the voice GPU to cool"
    facts["gpu_thermal_slowdown"] = False
    now[0] += 5
    assert power.can_start()
    assert not power.should_suspend()


def test_linux_battery_reader_ignores_peripherals(tmp_path):
    for name, data in {
        "BAT0": {"type": "Battery", "capacity": "62"},
        "HEADSET": {"type": "Battery", "scope": "Device", "capacity": "15"},
        "AC": {"type": "Mains", "online": "0"},
    }.items():
        supply = tmp_path / name
        supply.mkdir()
        for field, value in data.items():
            (supply / field).write_text(value)
    assert power_facts(tmp_path) == {"available": True, "external": False, "percentage": 62}
    (tmp_path / "AC/online").write_text("1")
    assert power_facts(tmp_path)["external"]


def test_manual_personality_wins_over_explicit_feedback(tmp_path):
    fact = {"predicate": "tone", "object": "concise", "subject": "Phosphor response style",
            "epistemic_status": "explicit", "relation_type": "semantic", "valid_from": 20,
            "support": [{"authority": "unattributed", "modality": "speech", "occurred_at": 20,
                         "event_id": 2, "quote": "Answer more concisely.",
                         "provenance": {"speech_addressee": "OTHER", "conversation_eligible": True}}]}
    update_from_facts(tmp_path, [fact])
    assert not learned_profile(tmp_path)
    fact["support"][0]["provenance"]["speech_addressee"] = "SELF"
    update_from_facts(tmp_path, [fact])
    assert learned_profile(tmp_path)["detail"]["value"] == "concise"
    assert "concise" in prompt_suffix(tmp_path)
    save_personality(tmp_path, True, {"detail": "detailed"})
    assert "detailed" in prompt_suffix(tmp_path)
    assert "concise" not in prompt_suffix(tmp_path)
    assert learned_profile(tmp_path)["detail"]["quote"] == "Answer more concisely."


def test_personality_spectrum_traits_and_native_cues(tmp_path):
    from sophon_harness.personality import spectrum_traits, effective_personality, manual_profile

    assert spectrum_traits(-100)["cruel"] == 100
    assert spectrum_traits(100)["cruel"] == 0
    assert spectrum_traits(50)["expressive"] < spectrum_traits(100)["expressive"]
    save_personality(tmp_path, True, {"detail": "concise"}, 85,
                     {"dry": 30, "terse": 80, "sultry": 90}, "Use playful double entendres.")
    value, traits = effective_personality(manual_profile(tmp_path))
    assert value == 85 and traits["dry"] == 30 and traits["terse"] == 80 and traits["sultry"] == 90
    suffix = prompt_suffix(tmp_path, affect_available=True)
    assert "sultry" in suffix and "suggestive" in suffix and "supported leading delivery cue" in suffix
    assert "concise" in suffix and "Use playful double entendres." in suffix
    assert "supported leading delivery cue" not in prompt_suffix(tmp_path, affect_available=False)
    assert "[affect=STYLE:GRADE]" not in suffix
    # Older callers changing a dropdown preserve all newer personality controls.
    save_personality(tmp_path, True, {"tone": "dry"})
    assert effective_personality(manual_profile(tmp_path)) == (value, traits)
    assert manual_profile(tmp_path)["custom"] == "Use playful double entendres."


def test_personality_defaults_do_not_change_unconfigured_native_prompt(tmp_path):
    assert prompt_suffix(tmp_path, affect_available=True) == ""


def test_personality_emotional_mood_is_independent_of_demeanor(tmp_path):
    from sophon_harness.personality import effective_mood, effective_personality, manual_profile

    save_personality(tmp_path, False, {}, 100, mood=-76)
    tense = prompt_suffix(tmp_path, affect_available=True)
    demeanor = effective_personality(manual_profile(tmp_path))
    assert "Interpersonal demeanor: Loving" in tense and "Emotional mood: Depressive" in tense
    assert "sadness" in tense

    save_personality(tmp_path, False, {}, mood=100)
    flirtatious = prompt_suffix(tmp_path, affect_available=True)
    assert "Interpersonal demeanor: Loving" in flirtatious and "Emotional mood: Horny" in flirtatious
    assert "sultry" in flirtatious
    assert effective_personality(manual_profile(tmp_path)) == demeanor

    save_personality(tmp_path, False, {}, -76)
    assert effective_mood(manual_profile(tmp_path)) == 100
    assert "Interpersonal demeanor: Neurotic" in prompt_suffix(tmp_path)


def test_legacy_personality_slider_preserves_positive_mood(tmp_path):
    from sophon_harness.personality import effective_mood, effective_personality, manual_profile

    (tmp_path / "personality.json").write_text('{"spectrum": 100, "traits": {"sultry": 87}}')
    profile = manual_profile(tmp_path)
    assert effective_mood(profile) == 100
    assert effective_personality(profile)[0] == 0
    save_personality(tmp_path, False, {"detail": "concise"})
    profile = manual_profile(tmp_path)
    assert profile["mood"] == 100
    assert effective_personality(profile)[1]["sultry"] == 87


def test_bounded_consolidation_annotations_accept_actual_mapping():
    from sophon_harness.dreaming import bounded_annotations

    assert bounded_annotations({"source": "actual", "tags": ["memory"]}) == {"source": "actual", "tags": ["memory"]}
    assert bounded_annotations(list(range(8))) == list(range(5))


def test_compact_encoding_schema_bounds_derived_records_without_mutating_adapter_schema():
    from sophon_harness.dreaming import compact_encoding_schema
    from portal.episodic_memory import ENCODING_SCHEMA

    compact = compact_encoding_schema(ENCODING_SCHEMA)["properties"]
    assert ENCODING_SCHEMA["properties"]["facts"]["maxItems"] == 8
    assert compact["facts"]["maxItems"] == 4
    assert compact["summary"]["maxLength"] == 320
    fact = compact["facts"]["items"]["properties"]
    assert fact["object"]["maxLength"] == 180
    assert fact["support"]["items"]["properties"]["quote"]["maxLength"] == 320
