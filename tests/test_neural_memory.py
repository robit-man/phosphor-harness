import json
from pathlib import Path

from sophon_harness.neural_memory import NeuralMemory, eligible_fact, topics


def fact():
    return {"fact_id": "fixture", "subject": "station", "predicate": "pressure limit", "object": "73 pascals",
            "authority": "tool_result", "epistemic_status": "explicit", "valid_to": None,
            "support": [{"event_id": 4, "quote": "Station pressure limit: 73 pascals."}]}


def test_neural_learning_only_queues_explicit_source_supported_facts(tmp_path):
    source = tmp_path / "runner.so"
    source.touch()
    (tmp_path / "preferences.json").write_text(json.dumps({"memory": True}))
    (tmp_path / "neural-commits-runtime.json").write_text(json.dumps({"binding": "fixed", "library": str(source)}))
    memory = NeuralMemory(tmp_path)
    assert eligible_fact(fact())
    assert not eligible_fact({**fact(), "epistemic_status": "inferred"})
    assert not eligible_fact({**fact(), "object": "99 pascals"})
    memory.enqueue([fact(), {**fact(), "fact_id": "inferred", "epistemic_status": "inferred"}])
    assert memory.status()["pending"] == 1
    assert memory.next_job() == fact()
    memory.enqueue([{"fact_id": "fixture", "valid_to": 1.0}])
    assert memory.next_job() is None


def test_neural_topics_are_scope_terms_not_entire_prompts():
    assert topics("pressure_limit") == ("pressure", "limit")
