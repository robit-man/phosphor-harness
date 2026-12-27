"""Keep the recognizer's uncertainty alongside retained native caller audio."""
import json


def recognition_text(media):
    evidence = getattr(media, 'transcript_evidence', None)
    if not isinstance(evidence, str) or not evidence.strip():
        return ''
    return ('Speech recognition hypothesis for this audio (may be imperfect): '
            + json.dumps(evidence.strip()[:4096], ensure_ascii=False).replace('<', r'\u003c').replace('>', r'\u003e'))


def with_recognition_text(content, reference):
    """Keep one fallible recognition observation alongside the native audio."""
    if isinstance(content, list):
        if any(part.get('type') == 'text' and part.get('text') == reference for part in content if isinstance(part, dict)):
            return content
        return [*content, {'type': 'text', 'text': reference}]
    if reference in content:
        return content
    return (content + '\n' + reference).strip()


def with_acoustic_history(conversation_type):
    """Extend the pinned native history without replacing its projected audio."""
    class AcousticReferenceConversation(conversation_type):
        def __call__(self, messages, *, media, **options):
            reference = recognition_text(media)
            if reference:
                *history, user = messages
                content = with_recognition_text(user['content'], reference)
                messages = [*history, {**user, 'content': content}]
            yield from super().__call__(messages, media=media, **options)

        def _remember(self, original_user, media, receipts, cancelled, *args, **kwargs):
            previous = self._turns[-1] if self._turns else None
            super()._remember(original_user, media, receipts, cancelled, *args, **kwargs)
            if not self._turns or self._turns[-1] is previous:
                return
            reference = recognition_text(media)
            if not reference:
                return
            entry = self._turns[-1]
            # Both pinned history formats end in (audio rows, receipt chars,
            # visual rows). Keep their existing history memory budget.
            if entry[-2] + len(reference) > self._receipt_chars:
                return
            entry[0][0]['_phosphor_recognition_reference'] = reference
            self._turns[-1] = (*entry[:-2], entry[-2] + len(reference), entry[-1])
            while sum(item[-2] for item in self._turns) > self._receipt_chars:
                self._turns.popleft()

        def _history(self):
            for message in super()._history():
                reference = message.get('_phosphor_recognition_reference')
                if not reference:
                    yield message
                    continue
                updated = {key: value for key, value in message.items() if key != '_phosphor_recognition_reference'}
                updated['content'] = with_recognition_text(updated['content'], reference)
                yield updated

    return AcousticReferenceConversation
