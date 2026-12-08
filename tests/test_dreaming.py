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
