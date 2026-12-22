import json
from pathlib import Path

from sophon_harness.neural_memory import NeuralMemory, eligible_fact, observed_procedure, reconcile_observed_procedures, topics, procedure_similarity, wait_for_learning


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


def test_procedure_discovery_is_reusable_across_new_objects():
    method = {**fact(), "subject": "inspection and gauge reporting", "predicate": "procedure",
              "object": "Inspect the gauge, compare its reading to the reference, and record the result."}
    assert procedure_similarity("Inspect the gauge in another room and compare the reading.", method) > .15
    assert procedure_similarity("Tell me a joke about birds", method) == 0
    assert procedure_similarity("Inspect the gauge", fact()) == 0


def test_recorded_validation_only_teaches_tool_supported_procedures():
    test_source = {"event_id": 8, "quote": "Check the report and compare the count.",
                   "authority": "tool_result", "provenance": {"recorded_validation": True}}
    method = {**fact(), "subject": "report inspection", "predicate": "procedure",
              "object": "Check the report and compare the count.", "support": [test_source]}
    assert eligible_fact(method)
    assert not eligible_fact({**method, "predicate": "preference"})
    assert not eligible_fact({**method, "support": [{**test_source, "authority": "assistant_generated"}]})


def test_observed_verified_receipts_create_explicit_source_grounded_procedures(tmp_path):
    from qwen_omni_adapters.episodic_memory import EpisodicMemory

    store = EpisodicMemory(tmp_path / "memory.sqlite3")
    try:
        request = "Inspect the readings and copy the selected report into the results directory."
        user_id = store.append(event_key="request", episode="episode", modality="speech", authority="unattributed",
                               actor="speaker", text=request, provenance={"recorded_validation":True})
        receipt = {"tool":"shell","returned_ok":True,"executor_receipt":{
            "observed_command_forms":["wc -l","cp","cmp"],"exit_code":0,"filesystem_change_verified":True}}
        text = json.dumps(receipt)
        tool_id = store.append(event_key="receipt", episode="episode", modality="tool", authority="tool_result",
                               actor="shell", text=text, provenance={"recorded_validation":True})
        source = store.events([tool_id])[0]
        observed = observed_procedure(source, store.context([tool_id]))
        assert observed["object"] == '["wc -l", "cp", "cmp"]'
        store.apply_encoding([tool_id], {"facts":[{**observed,"object":"copy a report","predicate":"procedure",
            "epistemic_status":"uncertain"}]}, context_event_ids=[user_id])
        reconcile_observed_procedures(store, store.facts())
        facts = store.facts()
        assert len(facts) == 2
        assert sum(eligible_fact(item) for item in facts) == 1
        reconcile_observed_procedures(store, facts)
        assert len(store.facts()) == 2
        assert observed_procedure({**source, "text":text.replace('"filesystem_change_verified": true', '"filesystem_change_verified": false')},
                                  store.context([tool_id])) is None
    finally:
        store.close()


def test_voice_waits_for_native_learner_release_and_respects_cancellation(tmp_path):
    import fcntl
    from threading import Event, Thread
    from time import sleep

    state = tmp_path / "state"
    state.mkdir()
    with (state / "neural-learning.lock").open("a") as worker:
        fcntl.flock(worker.fileno(), fcntl.LOCK_EX)
        cancel = Event()
        cancel.set()
        assert wait_for_learning(tmp_path, cancel) is False
        result = []
        request = Thread(target=lambda: result.append(wait_for_learning(tmp_path)))
        request.start()
        sleep(.1)
        assert not result
        fcntl.flock(worker.fileno(), fcntl.LOCK_UN)
        request.join(timeout=2)
        assert result == [True]
