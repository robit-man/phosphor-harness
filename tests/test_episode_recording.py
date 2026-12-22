import json

from sophon_harness.episode_recording import EpisodeRecorder, shell_action_forms


def test_shell_action_forms_do_not_retain_command_operands():
    forms = shell_action_forms("wc -l private-report.txt | sort -n; zip -q --password supersecret archive.zip private-report.txt")
    assert forms == ["wc -l", "sort -n", "zip -q --password"]
    assert "supersecret" not in repr(forms)
    assert "private-report" not in repr(forms)


def test_recorded_learning_episode_retains_actual_redacted_workflow_receipts():
    recorder = EpisodeRecorder(None,lambda **_:None,recorded_validation=True)
    messages = [{"role":"user","content":"Compare and archive the reports."}]
    for command,intent,changed in [("wc -l a.txt b.txt","inspection",False),
                                   ("zip -q result.zip a.txt","mutation",True),
                                   ("unzip -l result.zip","verification",False)]:
        messages.append({"role":"tool","name":"shell","content":json.dumps({"status":"ok","data":{
            "command":command,"intent":intent,"exit_code":0,"evidence_authority":intent,
            "effect_receipt":{"filesystem_change_verified":changed}}})})
    messages.append({"role":"assistant","content":"The archive is ready."})
    recorder.record(messages)
    episode=recorder.pending.get_nowait()
    assert episode["recorded_validation"] is True
    observation=episode["tools"][-1]["evidence"]["executor_receipt"]["procedure_observation"]
    assert observation == "Observed action sequence: wc -l; zip -q; unzip -l"
    assert "result.zip" not in observation


def test_verified_composite_shell_effect_retains_actual_process():
    recorder = EpisodeRecorder(None,lambda **_: None,recorded_validation=True)
    recorder.record([{"role": "user", "content": "Prepare the reports."},
        {"role": "tool", "name": "shell", "content": json.dumps({"status":"ok","data":{
            "command":"cp source.txt output.txt && cmp source.txt output.txt", "intent":"mutate_filesystem",
            "exit_code":0,"evidence_authority":"mutation","effect_receipt":{"filesystem_change_verified":True}}})}])
    evidence = recorder.pending.get_nowait()["tools"][0]["evidence"]["executor_receipt"]
    assert evidence["procedure_observation"] == "Observed action sequence: cp; cmp"
    assert evidence["filesystem_change_verified"] is True
