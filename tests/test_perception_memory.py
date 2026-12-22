import pytest

from sophon_harness.perception_memory import Observation, PerceptionMemory, normalized_vector
from sophon_harness.runtime_observatory import event_packet


def test_identity_samples_are_linked_by_explicit_enrollment_and_unknowns_remain_unknown(tmp_path):
    memory = PerceptionMemory(tmp_path / "state", tmp_path / "models")
    face = normalized_vector([1, 0, 0])
    voice = normalized_vector([0, 1, 0])
    observation = Observation(faces=[face], voice=voice)
    enrolled = memory.enroll(observation, "Fixture A", ["face", "voice"])
    assert memory.match("face", face)["person_id"] == enrolled["person_id"]
    assert memory.match("voice", voice)["person_id"] == enrolled["person_id"]
    assert memory.match("face", normalized_vector([0, 0, 1]))["status"] == "unknown"
    memory.remember(observation, "Discussed a red notebook.")
    result = memory.recall("Fixture A")
    assert result["results"][0]["people"] == ["Fixture A"]
    assert memory.forget("Fixture A")["removed"]
    assert memory.match("voice", voice)["status"] == "unknown"
    assert memory.recall("notebook")["results"][0]["people"] == []
    memory.close()


def test_face_enrollment_requires_unambiguous_current_observation(tmp_path):
    memory = PerceptionMemory(tmp_path / "state", tmp_path / "models")
    multiple = Observation(faces=[normalized_vector([1, 0]), normalized_vector([0, 1])])
    with pytest.raises(ValueError):
        memory.enroll(multiple, "Fixture A", ["face"])
    assert not memory.recall("")["enrolled_people"]
    memory.enroll(multiple, "Fixture A", ["face"], face_index=1)
    assert memory.match("face", multiple.faces[0])["status"] == "unknown"
    assert memory.match("face", multiple.faces[1])["name"] == "Fixture A"


def test_identity_activity_uses_separate_graph_lane():
    packet = event_packet({"event": "identity_observation_finished", "face_count": 2, "recognized_count": 1,
                           "phase": "end", "elapsed_s": .15})
    assert packet["channel"] == "IDENTITY"
    assert packet["face_count"] == 2
