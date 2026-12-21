"""Recognize copied conversational drafts before they become spoken replies."""
from difflib import SequenceMatcher

from training_suite.sophon_speech import MARKUP


def _words(value):
    if not isinstance(value, str):
        return []
    clean = MARKUP.sub("", value).casefold()
    return "".join(char if char.isalnum() else " " for char in clean).split()


def copied_caller_reply(reply, caller):
    """A full caller utterance repeated as the entire unpublished answer."""
    request = _words(caller)
    return len(request) >= 4 and _words(reply) == request


def accumulated_reply(reply, caller, previous):
    """A prior assistant reply copied and followed by the current utterance."""
    request, earlier, draft = _words(caller), _words(previous), _words(reply)
    return (len(earlier) >= 4 and len(request) >= 4
            and len(draft) >= len(earlier) + len(request)
            and SequenceMatcher(None, earlier, draft[:len(earlier)], autojunk=False).ratio() >= 0.8
            and draft[-len(request):] == request)
