from threading import Event

import pytest

from sophon_harness.native_recovery import install_native_recovery, repetition_period


def test_native_task_progress_drains_before_tool_results_return_to_context():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeSpeechFrame, NativeSpeechSegmentDone, NativeToolResult, NativeTurnRuntime

    first = NativeToolCall('first', 'inspect', {'path': 'a'})
    second = NativeToolCall('second', 'inspect', {'path': 'b'})
    released = Event()
    prompts = []

    class Backplane:
        drafts = iter([NativeAssistantTurn('I will inspect the files.', (first,)),
                       NativeAssistantTurn('', (second,)), NativeAssistantTurn('Both files have been inspected.', ())])

        def classify_conversation(self, messages, choices, **options):
            return 'respond' if 'respond' in choices else 'accept'

        def complete_turn(self, messages, **options):
            prompts.append(messages)
            return next(self.drafts)

    class Speech:
        def frames(self, text, language, *, cancelled):
            yield b'\x01\x00'

    def dispatch(call, cancelled):
        if call == first:
            assert released.wait(2)
        return NativeToolResult(call, 'ok', {'seen': True})

    tool = {'type': 'function', 'function': {'name': 'inspect', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}}
    runtime = NativeTurnRuntime(Backplane(), Speech())
    stream = runtime.run_committed_turn([{'role': 'user', 'content': ''}], media=SimpleNamespace(transcript_evidence='Inspect two files.'),
                                        tools=[tool], dispatch=dispatch, conversation_disposition=True)
    assert next(stream).text == 'I will inspect the files.'
    assert isinstance(next(stream), NativeSpeechFrame)
    assert isinstance(next(stream), NativeSpeechSegmentDone)
    released.set()
    rest = list(stream)
    assert not any(isinstance(event, NativeSpeechSegmentDone) for event in rest)
    assert [message['tool_call_id'] for message in prompts[1] if message['role'] == 'tool'] == [first.id]
    assert [message['tool_call_id'] for message in prompts[2] if message['role'] == 'tool'] == [first.id, second.id]
    assert all('share one short sentence' not in prompt[0]['content'] for prompt in prompts)
    assert [event.text for event in rest if isinstance(event, NativeAssistantTurn)] == ['', 'Both files have been inspected.']


def test_model_selected_public_update_is_spoken_and_never_dispatched_to_device():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeSpeechFrame, NativeSpeechSegmentDone, NativeToolResult, NativeTurnRuntime

    update = NativeToolCall('voice', 'conversation_update', {'text': 'I will check the actual state.'})
    inspect_call = NativeToolCall('read', 'inspect', {})
    dispatched = []

    class Backplane:
        drafts = iter([NativeAssistantTurn('', (update, inspect_call)), NativeAssistantTurn('The state is ready.', ())])

        def classify_conversation(self, messages, choices, **options):
            return 'task' if 'task' in choices else 'accept'

        def complete_turn(self, messages, **options):
            assert any(tool['function']['name'] == 'conversation_update' for tool in options['tools'])
            return next(self.drafts)

    class Speech:
        def frames(self, text, language, *, cancelled):
            yield b'\x01\x00'

    def dispatch(call, cancelled):
        dispatched.append(call)
        return NativeToolResult(call, 'ok', {'ready': True})

    tool = {'type': 'function', 'function': {'name': 'inspect', 'parameters': {'type': 'object'}}}
    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn([{'role': 'user', 'content': ''}],
        media=SimpleNamespace(transcript_evidence='Inspect the state.'), tools=[tool], dispatch=dispatch,
        conversation_disposition=True))
    assert events[0].text == update.arguments['text']
    assert isinstance(events[1], NativeSpeechFrame)
    assert isinstance(events[2], NativeSpeechSegmentDone)
    assert events[3] == NativeToolResult(update, 'ok', {'speech_rendered': True})
    assert dispatched == [inspect_call]


def test_direct_conversation_does_not_offer_progress_as_a_second_speech_path():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        def classify_conversation(self, messages, choices, **options):
            return "respond"

        def complete_turn(self, messages, **options):
            assert all(tool["function"]["name"] != "conversation_update" for tool in options["tools"])
            return NativeAssistantTurn("The morning has been quiet.", ())

    class Speech:
        def frames(self, text, language, *, cancelled):
            yield b'\x01\x00'

    tool = {'type': 'function', 'function': {'name': 'inspect', 'parameters': {'type': 'object'}}}
    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        [{'role': 'user', 'content': ''}], media=SimpleNamespace(transcript_evidence='How is your morning?'),
        tools=[tool], dispatch=lambda *_: pytest.fail("A conversational answer needs no tool"),
        conversation_disposition=True))
    assert [event.text for event in events if isinstance(event, NativeAssistantTurn)] == ["The morning has been quiet."]


def test_unverified_inability_is_reviewed_before_speech_and_tools_remain_available():
    import json
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime

    read = NativeToolCall('read', 'inspect', {})
    receipts = []
    prompts = []

    class Backplane:
        review_capability_completion = True
        drafts = iter([NativeAssistantTurn('I cannot inspect the device.', ()),
                       NativeAssistantTurn('', (read,)), NativeAssistantTurn('The device is ready.', ())])

        def classify_conversation(self, messages, choices, **options):
            if 'respond' in choices:
                return 'respond'
            evidence = json.loads(messages[-1]['content'])
            assert 'inspect' in evidence['available_tool_interfaces']
            if not receipts and not evidence['proposed_response']['actions']:
                assert evidence['proposed_response']['speech'] == 'I cannot inspect the device.'
                return 'retry'
            return 'accept'

        def complete_turn(self, messages, **options):
            assert any(tool['function']['name'] == 'inspect' for tool in options['tools'])
            prompts.append(messages[0]['content'])
            return next(self.drafts)

    def dispatch(call, cancelled):
        receipts.append(call)
        return NativeToolResult(call, 'ok', {'ready': True})

    tool = {'type': 'function', 'function': {'name': 'inspect', 'parameters': {'type': 'object'}}}
    events = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{'role': 'system', 'content': 'Talk naturally.'}, {'role': 'user', 'content': ''}],
        media=SimpleNamespace(transcript_evidence='Is the device ready?'),
        tools=[tool], dispatch=dispatch, speak=False, conversation_disposition=True))
    assert receipts == [read]
    assert [event.text for event in events if isinstance(event, NativeAssistantTurn)] == ['', 'The device is ready.']
    assert 'actual tool interfaces' in prompts[1]


def test_native_public_style_review_preserves_answer_and_requested_words():
    import json
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        def __init__(self, intent):
            self.intent = intent
            self.reviews = 0

        def classify_conversation(self, messages, choices, **options):
            return self.intent if self.intent in choices else 'accept'

        def complete_turn(self, messages, **options):
            return NativeAssistantTurn('The result is ready. What can I do for you?', ())

        def review_public_speech(self, messages, *, cancelled, max_new_tokens):
            self.reviews += 1
            closing = json.loads(messages[-1]['content'])['closing_sentence']
            assert closing == ('What can I do for you?' if self.reviews == 1 else 'The result is ready.')
            return 'new_agenda' if self.reviews == 1 else 'conversational'

    for intent, expected, reviews in [('respond', 'The result is ready.', 2),
                                     ('repeat', 'The result is ready. What can I do for you?', 0)]:
        model = Backplane(intent)
        events = list(NativeTurnRuntime(model).run_committed_turn([{'role': 'user', 'content': ''}],
            media=SimpleNamespace(transcript_evidence='Finish the result.'), speak=False, conversation_disposition=True))
        assert events[-1].text == expected
        assert model.reviews == reviews


def test_whole_speech_style_review_preserves_model_selected_substantive_sentences():
    import json
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        def classify_conversation(self, messages, choices, **options):
            return 'respond' if 'respond' in choices else 'accept'

        def complete_turn(self, messages, **options):
            return NativeAssistantTurn('The index was rebuilt. My category is different from yours. The new entry is ready.', ())

        def review_speech_sentences(self, messages, *, cancelled, max_new_tokens):
            data = json.loads(messages[-1]['content'])
            assert data['sentences'] == ['The index was rebuilt.', 'My category is different from yours.', 'The new entry is ready.']
            return ['requested_content', 'unrequested_commentary', 'requested_content']

    events = list(NativeTurnRuntime(Backplane()).run_committed_turn([{'role': 'user', 'content': ''}],
        media=SimpleNamespace(transcript_evidence='What were you working on?'), speak=False, conversation_disposition=True))
    assert events[-1].text == 'The index was rebuilt. The new entry is ready.'


def test_whole_speech_review_asks_the_model_for_a_substantive_replacement():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        def __init__(self):
            self.reviews = 0

        def classify_conversation(self, messages, choices, **options):
            return 'respond' if 'respond' in choices else 'accept'

        def complete_turn(self, messages, **options):
            return NativeAssistantTurn('My category is different from yours.', ())

        def review_speech_sentences(self, messages, *, cancelled, max_new_tokens):
            self.reviews += 1
            return ['unrequested_commentary'] if self.reviews == 1 else ['requested_content']

        def rephrase_public_speech(self, messages, *, cancelled, max_new_tokens):
            return 'I finished reviewing the index.'

    events = list(NativeTurnRuntime(Backplane()).run_committed_turn([{'role': 'user', 'content': ''}],
        media=SimpleNamespace(transcript_evidence='What were you working on?'), speak=False, conversation_disposition=True))
    assert events[-1].text == 'I finished reviewing the index.'


def test_direct_reply_can_be_rephrased_before_ordinary_generation():
    from types import SimpleNamespace
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        prefer_acoustic_conversation_intent = True

        def classify_conversation_audio(self, messages, choices, *, media, **options):
            media.admitted_public_reply = "Would you like help with something else?"
            return "respond"

        def review_speech_sentences(self, messages, **options):
            return ["service_invitation" if "something else" in messages[-1]["content"] else "requested_content"]

        def rephrase_public_speech(self, messages, **options):
            return "The last scan finished this morning."

        def complete_turn(self, *args, **kwargs):
            pytest.fail("The replacement should finish the direct reply.")

    media = SimpleNamespace(user_text="When did the scan finish?", admission_pcm=bytes(640))
    events = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": media.user_text}], media=media, speak=False,
        conversation_disposition=True,
    ))
    assert events[-1].text == "The last scan finished this morning."


def test_retrospective_review_exposes_missing_and_actual_tool_receipts():
    from sophon_harness.conversation_recovery import prior_turn_outcomes
    import json

    history = [{"role":"user","content":"Please inspect the report."},
               {"role":"assistant","content":"Which report?"},
               {"role":"user","content":"The daily report."},
               {"role":"assistant","content":"", "tool_calls":[{"id":"c1","function":{"name":"shell","arguments":{}}}]},
               {"role":"tool","tool_call_id":"c1","name":"shell","content":json.dumps({"status":"ok","data":{"exit_code":0}})}]
    evidence = prior_turn_outcomes(history)
    assert evidence[0]["recorded_tool_outcomes"] == []
    assert evidence[1]["recorded_tool_outcomes"][0]["tool"] == "shell"


@pytest.mark.parametrize("inline", [True, False])
def test_model_selected_task_acknowledgment_is_heard_before_main_tool_generation(inline):
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeSpeechFrame, NativeSpeechSegmentDone, NativeToolResult, NativeTurnRuntime

    call = NativeToolCall('read', 'inspect', {})
    main_started = Event()
    dispatched = []

    class Backplane:
        drafts = iter([NativeAssistantTurn('', (call,)), NativeAssistantTurn('The file is present.', ())])

        def classify_conversation(self, messages, choices, **options):
            return ('task', 'Let me have a look.' if inline else '') if 'task' in choices else 'accept'

        def task_acknowledgment(self, messages, *, cancelled):
            assert not inline
            return 'Let me have a look.'

        def complete_turn(self, messages, **options):
            main_started.set()
            assert 'You have already said this acknowledgment aloud' in messages[0]['content'] or messages[-1]['role'] == 'tool'
            return next(self.drafts)

    class Speech:
        def frames(self, text, language, *, cancelled):
            yield b'\x01\x00'

    def dispatch(selected, cancelled):
        dispatched.append(selected)
        return NativeToolResult(selected, 'ok', {'found': True})

    tool = {'type': 'function', 'function': {'name': 'inspect', 'parameters': {'type': 'object'}}}
    events = NativeTurnRuntime(Backplane(), Speech()).run_committed_turn([{'role': 'user', 'content': ''}],
        media=SimpleNamespace(transcript_evidence='Check whether the file is present.'), tools=[tool], dispatch=dispatch,
        conversation_disposition=True)
    assert next(events) == NativeAssistantTurn('Let me have a look.', (), disposition='progress')
    assert isinstance(next(events), NativeSpeechFrame)
    assert isinstance(next(events), NativeSpeechSegmentDone)
    assert not main_started.is_set() and not dispatched
    assert list(events)[-2] == NativeAssistantTurn('The file is present.', ())
    assert dispatched == [call]


def test_qwen_admission_returns_only_model_selected_public_words_for_task():
    from training_suite.models.qwen4_audio_backplane import Qwen4AudioBackplane

    model = Qwen4AudioBackplane.__new__(Qwen4AudioBackplane)
    outputs = iter(["TASK | I'll see what is running.", "TASK", "RESPOND", '```json\n{"decision":"RESPOND"}\n```', '{"decision":"TASK","acknowledgment":"I will inspect it."}'])
    model._conversation_assessment = lambda *_, **__: next(outputs)
    choices = ("respond", "task", "ignore")
    for expected in (("task", "I'll see what is running."), ("task", ""), "respond", "respond", ("task", "I will inspect it.")):
        assert model.classify_conversation([], choices, cancelled=Event()) == expected


def test_nonretryable_failure_requires_a_changed_native_call():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime

    calls = [NativeToolCall(str(i), 'inspect', {'path': path}) for i, path in enumerate(('a', 'a', 'b'))]
    dispatched = []

    class Backplane:
        drafts = iter([*(NativeAssistantTurn('', (call,)) for call in calls), NativeAssistantTurn('The second file was found.', ())])

        def classify_conversation(self, messages, choices, **options):
            return 'respond' if 'respond' in choices else 'accept'

        def complete_turn(self, messages, **options):
            return next(self.drafts)

    def dispatch(call, cancelled):
        dispatched.append(call)
        if call.arguments['path'] == 'a':
            return NativeToolResult(call, 'error', {'error': 'missing', 'retry_mode': 'correct_arguments'})
        return NativeToolResult(call, 'ok', {'found': True})

    tool = {'type': 'function', 'function': {'name': 'inspect', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}}
    list(NativeTurnRuntime(Backplane()).run_committed_turn([{'role': 'user', 'content': ''}],
        media=SimpleNamespace(transcript_evidence='Find the file.'), speak=False,
        tools=[tool], dispatch=dispatch, conversation_disposition=True))
    assert dispatched == [calls[0], calls[2]]


def test_addressee_evidence_requires_a_grounded_quote_and_established_side_exchange():
    from sophon_harness.conversation_recovery import grounded_addressee_evidence

    assert grounded_addressee_evidence("other_address", "Alex", "Alex, are you coming?")
    assert not grounded_addressee_evidence("other_address", "Alex", "Are you coming?")
    assert not grounded_addressee_evidence("ambient", "I have a plan", "I have a plan")
    assert not grounded_addressee_evidence("side_exchange", "the earlier appointment", "Move the earlier appointment")
    assert grounded_addressee_evidence("side_exchange", "the earlier appointment", "Move the earlier appointment",
                                       room_context=True)


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_short_answer_to_new_request_is_retried_before_speech(retry_succeeds):
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeSpeechFrame, NativeTurnRuntime

    earlier = "It does."
    question = "Does the museum open on Sundays?"
    heard = "What makes a rainbow?"
    reply = "Sunlight refracts through water droplets."
    reviewed = []
    spoken = []

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            return NativeAssistantTurn(earlier, ())

        def review_live_address(self, _messages, **_options):
            return "addressed"

        def review_live_delivery(self, messages, **_options):
            import json

            reviewed.append(json.loads(messages[-1]["content"])["proposed_speech"])
            return "speak"

        def complete_turn(self, messages, *, media, **_options):
            assert media is None
            assert messages[-1] == {"role": "user", "content": heard}
            return NativeAssistantTurn(reply if retry_succeeds else earlier, ())

    class Speech:
        def frames(self, text, _language, *, cancelled):
            spoken.append(text)
            yield bytes((1, 0))

        def continuing_frames(self, *_args, **_kwargs):
            pytest.fail("The short draft must stay private")

    history = [{"role": "user", "content": question},
               {"role": "assistant", "content": earlier},
               {"role": "user", "content": ""}]
    runtime = NativeTurnRuntime(Backplane(), Speech())
    events = list(runtime.run_committed_turn(
        history, media=SimpleNamespace(transcript_evidence=heard), conversation_disposition=True,
    ))
    if retry_succeeds:
        assert events == [NativeAssistantTurn(reply, ()), NativeSpeechFrame(bytes((1, 0)))]
        assert reviewed == spoken == [reply]
    else:
        clarification, frame = events
        assert clarification.disposition == "clarification" and clarification.calls == ()
        assert clarification.text != earlier
        assert frame == NativeSpeechFrame(bytes((1, 0)))
        assert reviewed == [] and spoken == [clarification.text]


def test_short_repeat_recognition_preserves_same_questions_and_single_word_acknowledgments():
    from training_suite.sophon_public_delivery import copied_live_speech

    question = "Does the museum open on Sundays?"
    history = [{"role": "user", "content": question},
               {"role": "assistant", "content": "It does."}]
    assert not copied_live_speech(history, 2, question, "It does.")
    assert copied_live_speech(history, 2, "What makes a rainbow?", "it does")
    assert not copied_live_speech(history, 2, "What makes a rainbow?", "It does not.")
    history[-1] = {"role": "assistant", "content": "Yes."}
    assert not copied_live_speech(history, 2, "Is it free?", "Yes.")


def test_repeated_passage_detection_is_language_content_independent():
    from sophon_harness.conversation_recovery import repeated_reply_span

    assert repeated_reply_span("The garden looks different in the morning. The garden looks different in the morning.")
    assert not repeated_reply_span("The garden looks different in the morning. The evening light changes its colors.")


def test_qwen_native_addressee_proof_uses_current_audio_and_grounded_text():
    import json
    from training_suite.models.qwen4_audio_backplane import Qwen4AudioBackplane

    model = Qwen4AudioBackplane.__new__(Qwen4AudioBackplane)
    outputs = iter(["OTHER_ADDRESS | Alex", "OTHER_ADDRESS | Alex"])
    audio = object()

    def assess(messages, *, cancelled, media, deliberate, output_tokens):
        assert media is audio and deliberate
        return next(outputs)

    model._conversation_assessment = assess
    for speech, expected in (("Alex, are you coming?", "elsewhere"), ("Are you coming?", "ambiguous")):
        messages = [{"role": "system", "content": "Assess addressee."}, {"role": "user", "content": json.dumps({
            "latest_room_speech": speech, "recent_unaddressed_room_speech": []})}]
        assert model.classify_address_evidence(messages, media=audio, cancelled=Event()) == expected


def test_uncertain_native_draft_and_its_retry_receive_semantic_review():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        decisions = iter(["uncertain", "retry", "ignore"])
        drafts = iter([NativeAssistantTurn("I will do that in person.", ()),
                       NativeAssistantTurn("I'll take care of it.", ())])

        def classify_conversation(self, messages, choices, *, cancelled, deliberate=False):
            return next(self.decisions)

        def complete_turn(self, messages, **options):
            return next(self.drafts)

    results = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": ""}], media=SimpleNamespace(transcript_evidence="A spoken request."),
        speak=False, conversation_disposition=True))
    assert results == [NativeAssistantTurn("", (), "ignored")]


def test_unsupported_silence_decision_preserves_an_isolated_addressed_statement():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        def classify_conversation(self, messages, choices, *, cancelled, deliberate=False):
            return "ignore"

        def classify_conversation_audio(self, messages, choices, *, media, cancelled, deliberate=False):
            return "ignore"

        def classify_address_evidence(self, messages, *, media, cancelled):
            return "ambiguous"

        def complete_turn(self, messages, **options):
            return NativeAssistantTurn("That sounds good to me.", ())

    results = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": ""}], media=SimpleNamespace(transcript_evidence="I made a new plan today."),
        speak=False, conversation_disposition=True))
    assert results == [NativeAssistantTurn("That sounds good to me.", ())]


def test_only_sustained_periodic_tokens_trigger_monitor():
    assert repetition_period([3, 5, 7, 9] * 24) == 4
    assert repetition_period([3, 5, 7, 9] * 8) is None
    assert repetition_period(list(range(512))) is None
    assert repetition_period([4, 8, 11] * 30 + [5, 3, 1, 0, 2, 7]) is None


def test_unfinished_native_draft_retries_original_request_without_dispatch():
    class Backplane:
        def __init__(self):
            self.attempts = []

        def generate_token_ids(self, packed, *, observe=None, **options):
            return None

        def complete_turn(self, messages, **options):
            self.attempts.append((messages, options))
            if len(self.attempts) == 1:
                raise RuntimeError('Qwen4 exhausted the token budget before finishing the turn')
            return 'model-produced retry'

    install_native_recovery(Backplane)
    model = Backplane()
    messages = [{'role': 'system', 'content': 'Talk with the caller.'}, {'role': 'user', 'content': 'Finish this.'}]
    media, tools = object(), [{'type': 'function'}]
    assert model.complete_turn(messages, cancelled=Event(), media=media, tools=tools, audio_index=1, max_new_tokens=512) == 'model-produced retry'
    revised, options = model.attempts[1]
    assert revised[1:] == messages[1:]
    assert 'previous draft did not complete' in revised[0]['content']
    assert options['media'] is media and options['tools'] is tools and options['max_new_tokens'] == 512


def test_periodic_draft_recovery_is_generic_and_second_attempt_can_repeat():
    class Backplane:
        tokenizer = object()

        def parse_assistant_ids(self, tokens, tokenizer):
            return {'content': 'spoken response', 'tool_calls': []}

        def generate_token_ids(self, packed, *, observe=None, **options):
            tokens = []
            for token in [1, 2, 3, 4] * 30:
                tokens.append(token)
                if observe:
                    observe(tokens)
            return tokens, True

        def complete_turn(self, messages, **options):
            return self.generate_token_ids(None)

    install_native_recovery(Backplane)
    tokens, finished = Backplane().complete_turn([{'role': 'system', 'content': ''}], cancelled=Event())
    assert finished and len(tokens) == 120


def test_other_native_failures_and_public_prefix_are_not_automatically_replaced():
    class Backplane:
        def generate_token_ids(self, packed, *, observe=None, **options):
            pass

        def complete_turn(self, messages, **options):
            raise RuntimeError('unrelated native failure')

    install_native_recovery(Backplane)
    with pytest.raises(RuntimeError, match='unrelated native failure'):
        Backplane().complete_turn([], cancelled=Event())


def test_cancelled_budget_exhaustion_does_not_start_another_draft():
    class Backplane:
        calls = 0

        def generate_token_ids(self, packed, *, observe=None, **options):
            pass

        def complete_turn(self, messages, **options):
            self.calls += 1
            options['cancelled'].set()
            raise RuntimeError('Qwen4 exhausted the token budget before finishing the turn')

    install_native_recovery(Backplane)
    model = Backplane()
    assert model.complete_turn([], cancelled=Event()) is None
    assert model.calls == 1


def test_unpublished_copied_caller_draft_is_retried_with_same_native_audio_and_history():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn

    class Backplane:
        def __init__(self):
            self.calls = []

        def generate_token_ids(self, packed, *, observe=None, **options):
            pass

        def complete_turn(self, messages, **options):
            self.calls.append((messages, options))
            return NativeAssistantTurn("How are clouds formed?" if len(self.calls) == 1 else "Water vapor condenses.", ())

    install_native_recovery(Backplane)
    model = Backplane()
    audio = SimpleNamespace(transcript_evidence="How are clouds formed?")
    messages = [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": ""}]
    result = model.complete_turn(messages, media=audio, audio_index=1, cancelled=Event())
    assert result.text == "Water vapor condenses."
    assert model.calls[1][1]["media"] is audio
    assert model.calls[1][0][1:] == messages[1:]



@pytest.mark.parametrize("draft, intent, review, expected, disposition", [
    ("There are two chairs.", "ignore", None, "", "ignored"),
    ("Please repeat the calendar date.", "respond", "accept", "Today is Friday.", None),
    ("Today is Friday.", "respond", None, "Today is Friday.", None),
])
def test_live_disposition_is_native_and_committed_without_dispatch(draft, intent, review, expected, disposition):
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        replies = iter((draft, expected))

        def classify_conversation(self, messages, choices, *, cancelled, deliberate=False):
            assert "latest_room_speech" in messages[-1]["content"]
            return intent if "respond" in choices else review

        def complete_turn(self, messages, **options):
            assert intent != "ignore"
            assert all(tool["function"]["name"] != "conversation_disposition" for tool in options["tools"])
            return NativeAssistantTurn(next(self.replies), ())

    media = SimpleNamespace(transcript_evidence="There are two chairs. Please repeat the calendar date.")
    result = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": ""}], media=media, speak=False, conversation_disposition=True,
        dispatch=lambda *_: pytest.fail("conversational control must not dispatch"),
    ))
    assert result == [NativeAssistantTurn(expected, (), disposition)]


def test_confirmed_request_to_repeat_keeps_native_repeat_control_available():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        def classify_conversation(self, messages, choices, **options):
            return "repeat" if "repeat" in choices else "accept"

        def complete_turn(self, messages, **options):
            assert any(tool["function"]["name"] == "conversation_disposition" for tool in options["tools"])
            return NativeAssistantTurn("", (NativeToolCall("control", "conversation_disposition", {
                "action": "repeat", "text": "The moon has risen.",
            }),))

    result = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": ""}],
        media=SimpleNamespace(transcript_evidence="Say exactly: the moon has risen."),
        speak=False, conversation_disposition=True,
    ))
    assert result == [NativeAssistantTurn("The moon has risen.", (), "intentional_repeat")]


def test_unoffered_repeat_control_retries_as_an_ordinary_addressed_reply():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        attempts = 0

        def classify_conversation(self, messages, choices, *, cancelled, deliberate=False):
            return "respond" if "respond" in choices else "accept"

        def complete_turn(self, messages, **options):
            self.attempts += 1
            assert all(tool["function"]["name"] != "conversation_disposition" for tool in options["tools"])
            if self.attempts == 1:
                return NativeAssistantTurn("", (NativeToolCall("control", "conversation_disposition", {
                    "action": "repeat", "text": "Several large containers",
                }),))
            return NativeAssistantTurn("Will they all fit on the pallet?", ())

    model = Backplane()
    assert list(NativeTurnRuntime(model).run_committed_turn(
        [{"role": "user", "content": ""}],
        media=SimpleNamespace(transcript_evidence="We have several large containers to ship."),
        speak=False, conversation_disposition=True,
    )) == [NativeAssistantTurn("Will they all fit on the pallet?", ())]
    assert model.attempts == 2


def test_missing_text_recognition_uses_audio_to_review_unconfirmed_repetition():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        attempts = 0
        reviews = 0

        def classify_conversation_audio(self, messages, choices, **options):
            if "respond" in choices:
                return "respond"
            self.reviews += 1
            return "accept"

        def complete_turn(self, messages, **options):
            self.attempts += 1
            if self.attempts == 1:
                return NativeAssistantTurn("", (NativeToolCall("control", "conversation_disposition", {
                    "action": "repeat", "text": "Where did the comet originate?",
                }),))
            return NativeAssistantTurn("It formed in the outer solar system.", ())

    model = Backplane()
    result = list(NativeTurnRuntime(model).run_committed_turn(
        [{"role": "user", "content": ""}], media=SimpleNamespace(), speak=False, conversation_disposition=True,
    ))
    assert result == [NativeAssistantTurn("It formed in the outer solar system.", ())]
    assert model.attempts == 2 and model.reviews == 1


def test_repeated_copied_drafts_never_get_released():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantFormatError, NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        attempts = 0

        def classify_conversation(self, messages, choices, *, cancelled, deliberate=False):
            return "respond" if "respond" in choices else "retry"

        def complete_turn(self, messages, **options):
            self.attempts += 1
            return NativeAssistantTurn("Several large containers", ())

    backplane = Backplane()
    with pytest.raises(NativeAssistantFormatError, match="copied conversational draft"):
        list(NativeTurnRuntime(backplane).run_committed_turn(
            [{"role": "user", "content": ""}],
            media=SimpleNamespace(transcript_evidence="We have several large containers to ship."),
            speak=False, conversation_disposition=True,
        ))
    assert backplane.attempts == 3


def test_unaddressed_conversation_context_is_ephemeral_and_never_enters_main_prompt():
    import json
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        decisions = iter(["ignore", "ignore", "respond", "respond"])
        observations = []

        def classify_conversation(self, messages, choices, *, cancelled, deliberate=False):
            self.observations.append(json.loads(messages[-1]["content"]))
            return next(self.decisions)

        def complete_turn(self, messages, **options):
            assert "earlier unrelated conversation" not in str(messages)
            return NativeAssistantTurn("A direct answer.", ())

    backplane = Backplane()
    runtime = NativeTurnRuntime(backplane)
    for transcript in ("earlier unrelated conversation", "more side conversation", "a new question", "a follow-up"):
        list(runtime.run_committed_turn([{"role": "user", "content": ""}],
             media=SimpleNamespace(transcript_evidence=transcript), speak=False, conversation_disposition=True))
    assert backplane.observations[1]["recent_unaddressed_room_speech"] == ["earlier unrelated conversation"]
    assert backplane.observations[2]["recent_unaddressed_room_speech"] == [
        "earlier unrelated conversation", "more side conversation",
    ]
    assert backplane.observations[3]["recent_unaddressed_room_speech"] == []


def test_semantic_recovery_cannot_dispatch_an_unrelated_action_after_copy():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        decisions = iter(["respond", "retry", "ignore"])
        drafts = iter([
            NativeAssistantTurn("Several large containers", ()),
            NativeAssistantTurn("", (NativeToolCall("action", "inspect", {}),)),
        ])

        def classify_conversation(self, messages, choices, *, cancelled, deliberate=False):
            return next(self.decisions)

        def complete_turn(self, messages, **options):
            return next(self.drafts)

    results = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": ""}], media=SimpleNamespace(transcript_evidence="We have several large containers to ship."),
        tools=[{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}],
        dispatch=lambda *_: pytest.fail("unrelated action must not be dispatched"),
        speak=False, conversation_disposition=True,
    ))
    assert results == [NativeAssistantTurn("", (), "ignored")]


def test_acoustic_confirmation_can_preserve_a_request_misclassified_from_recognition():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        def classify_conversation(self, messages, choices, *, cancelled, deliberate=False):
            return "ignore" if "respond" in choices else "accept"

        def classify_conversation_audio(self, messages, choices, *, media, cancelled, deliberate=False):
            assert media.transcript_evidence
            return "repeat" if "repeat" in choices else "accept"

        def complete_turn(self, messages, **options):
            return NativeAssistantTurn("A spoken passage.", ())

    turns = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": ""}],
        media=SimpleNamespace(transcript_evidence="Say a spoken passage."),
        speak=False, conversation_disposition=True,
    ))
    assert turns == [NativeAssistantTurn("A spoken passage.", ())]


def test_structured_native_intent_is_given_recent_engagement_evidence():
    from types import SimpleNamespace
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeTurnRuntime

    class Backplane:
        structured_conversation_intent = True

        def classify_conversation(self, messages, choices, *, cancelled, deliberate, engaged_context,
                                  room_context, action_review):
            assert engaged_context is True
            assert not room_context and not action_review
            return "respond"

        def complete_turn(self, messages, **options):
            return NativeAssistantTurn("I'll keep that in mind.", ())

    history = [{"role": "user", "content": "What is a timetable?"},
               {"role": "assistant", "content": "A plan of event times."},
               {"role": "user", "content": ""}]
    events = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        history, media=SimpleNamespace(user_text="My train departs at five."),
        speak=False, conversation_disposition=True))
    assert events == [NativeAssistantTurn("I'll keep that in mind.", ())]
