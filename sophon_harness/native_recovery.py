"""Recover an unfinished native draft before any speech or tool action is released."""
from contextvars import ContextVar
import json
import math
import sys

from .conversation_recovery import accumulated_reply, copied_caller_reply, control_present


_MONITOR_DRAFT = ContextVar('phosphor_monitor_native_draft', default=False)
_BUDGET_ERROR = 'Qwen4 exhausted the token budget before finishing the turn'


class RepetitiveNativeDraft(RuntimeError):
    def __init__(self, token_count, period):
        self.token_count = token_count
        self.period = period
        super().__init__('native draft is repeating an unfinished token sequence')


def repetition_period(tokens):
    """Detect sustained periodic token output, rather than particular words."""
    if len(tokens) < 96:
        return None
    for period in range(2, 33):
        repeats = max(6, math.ceil(96 / period))
        length = period * repeats
        if len(tokens) >= length and tokens[-length:] == tokens[-period:] * repeats:
            return period
    return None


def install_native_recovery(backplane_type):
    complete = backplane_type.complete_turn
    generate = backplane_type.generate_token_ids

    def generate_with_monitor(self, packed, *, observe=None, **options):
        if not _MONITOR_DRAFT.get() or observe is not None:
            return generate(self, packed, observe=observe, **options)

        def watch(tokens):
            period = repetition_period(tokens)
            if period is not None:
                # Inspect the native codec's visible content only. Partial
                # reasoning and serialized tool arguments are never executed.
                try:
                    decoded = self.parse_assistant_ids(tokens, self.tokenizer)
                except ValueError:
                    return False
                if decoded.get('content') and not decoded.get('tool_calls'):
                    raise RepetitiveNativeDraft(len(tokens), period)
            return False

        return generate(self, packed, observe=watch, **options)

    def complete_with_recovery(self, messages, **options):
        cancelled = options['cancelled']
        # A streamed prefix is already public. Do not silently replace it.
        if options.get('on_speech_prefix') is not None:
            return complete(self, messages, **options)
        monitor = _MONITOR_DRAFT.set(True)
        try:
            try:
                turn = complete(self, messages, **options)
                caller = getattr(options.get('media'), 'transcript_evidence', None)
                index = options.get('audio_index')
                previous = next((message['content'] for message in reversed(messages[:index])
                                 if message.get('role') == 'assistant' and message.get('content')), '') if index is not None else ''
                if (control_present(options.get('tools')) or turn is None or getattr(turn, 'calls', ()) or
                        not (copied_caller_reply(getattr(turn, 'text', ''), caller)
                             or accumulated_reply(getattr(turn, 'text', ''), caller, previous))):
                    return turn
                print(json.dumps({'type': 'trace.native_recovery', 'trigger': 'CopiedConversationalDraft'}),
                      file=sys.stderr, flush=True)
            except RuntimeError as error:
                if not isinstance(error, RepetitiveNativeDraft) and str(error) != _BUDGET_ERROR:
                    raise
                recovery = {'type': 'trace.native_recovery', 'trigger': type(error).__name__, 'message': str(error)}
                if isinstance(error, RepetitiveNativeDraft):
                    recovery.update(tokens=error.token_count, period=error.period)
                print(json.dumps(recovery), file=sys.stderr, flush=True)
        finally:
            _MONITOR_DRAFT.reset(monitor)
        if cancelled.is_set():
            return None
        notice = ('The previous draft did not complete or copied the caller’s words. Reconsider the latest caller request and the actual '
                  'receipts. Generate a complete spoken reply or the next genuinely necessary native tool call. '
                  'Repeat material only when the caller requested repetition.')
        if messages and messages[0].get('role') == 'system':
            system, *history = messages
            retry = [{**system, 'content': f"{system['content']}\n\n{notice}"}, *history]
        else:
            retry = [{'role': 'system', 'content': notice}, *messages]
            if options.get('audio_index') is not None:
                options['audio_index'] += 1
        trace = options.get('trace_decode')
        if trace is not None:
            options['trace_decode'] = lambda timing: trace({**timing, 'generation_recovery': True})
        # The second draft is allowed to finish even with intended repetition.
        # No partial output from the first attempt has been spoken or dispatched.
        return complete(self, retry, **options)

    backplane_type.generate_token_ids = generate_with_monitor
    backplane_type.complete_turn = complete_with_recovery
