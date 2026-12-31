from threading import Event
from types import SimpleNamespace

import torch
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_harness_session import PhosphorConversation

from sophon_harness.acoustic_history import with_acoustic_history, with_recognition_text


def test_reference_observation_is_not_duplicated_by_a_second_runtime_layer():
    reference = 'Hello.'
    content = with_recognition_text('', reference)
    assert with_recognition_text(content, reference) == content
    parts = with_recognition_text([{'type': 'input_audio', 'input_audio': {}}], reference)
    assert with_recognition_text(parts, reference) == parts


def test_reference_retained_alongside_raw_audio_with_interrupted_note():
    histories = []

    def run(messages, *, media, cancelled, **options):
        histories.append(messages)
        yield NativeAssistantTurn('Observed result.', ())

    conversation = with_acoustic_history(PhosphorConversation)(run)
    first = Event()
    audio = SimpleNamespace(embeddings=torch.ones(1, 2, 3), attention_mask=torch.ones(1, 2, dtype=torch.bool),
                            transcript_evidence='The earlier caller words.')
    messages = [{'role': 'system', 'content': 'Talk naturally.'}, {'role': 'user', 'content': ''}]
    list(conversation(messages, media=audio, cancelled=first))
    assert 'The earlier caller words.' in histories[0][-1]['content']
    first.set()
    list(conversation(messages, media=audio, cancelled=Event()))
    prior = histories[1][1]
    assert 'interrupted' in prior['content']
    assert 'The earlier caller words.' in prior['content']
    assert 'hypothesis' not in prior['content']
    assert torch.equal(prior['_projected_audio'], torch.ones(2, 3))
    assert '_phosphor_recognition_reference' not in prior


def test_native_draft_uses_current_audio_once_even_when_recognition_finishes_early():
    histories = []

    def run(messages, **options):
        histories.append(messages)
        yield NativeAssistantTurn("I remember that.", ())

    conversation = with_acoustic_history(PhosphorConversation, attach_current=False)(run)
    messages = [{"role": "system", "content": "Talk naturally."}, {"role": "user", "content": ""}]
    media = SimpleNamespace(embeddings=torch.ones(1, 2, 3), attention_mask=torch.ones(1, 2, dtype=torch.bool),
                            transcript_evidence="This is the first turn.")
    list(conversation(messages, media=media, cancelled=Event()))
    media.transcript_evidence = "This is the second turn."
    list(conversation(messages, media=media, cancelled=Event()))
    assert histories[0][-1]["content"] == histories[1][-1]["content"] == ""
    assert histories[1][1]["content"] == "This is the first turn."
    assert "_projected_audio" in histories[1][1]


def test_progress_marks_only_repeated_identical_observations():
    import json
    from sophon_harness.tool_workflows import receipt_progress

    messages = []
    for index, stdout in enumerate(('one', 'one', 'two'), 1):
        call = {'id': str(index), 'function': {'name': 'shell', 'arguments': {'command': 'read state'}}}
        messages.extend([{'role': 'assistant', 'tool_calls': [call]},
                         {'role': 'tool', 'name': 'shell', 'tool_call_id': str(index), 'content': json.dumps({
                             'status': 'ok', 'data': {'stdout': stdout, 'exit_code': 0, 'output_artifacts': {'path': str(index)}}})}])
    assert receipt_progress(messages) == {'successful': 3, 'errors': 0, 'unchanged_repeats': 1}
