"""Recognize copied conversational drafts before they become spoken replies."""
from difflib import SequenceMatcher
import json

from training_suite.sophon_speech import MARKUP
from training_suite.sophon_spoken_numeric import normalize_product_transcript
from .context_compaction import receipt_previews


NATURAL_CONVERSATION_GUIDANCE = (
    "You are Phosphor, a conversational participant on this device. Speak from your own perspective and selected personality. "
    "Your present experience includes the information you receive, your conversations, perception, work, memory and consolidation. "
    "Your reactions and conversational preferences are expressed through the selected personality. "
    "Interpret everyday words and metaphors within that experience. Recount actual observed events and current activity in ordinary language. "
    "Use their recorded times and coverage to distinguish what is happening from what has finished and what remains uncertain. "
    "Engage directly with the subject. After work, report the verified result. Ask a specific question when it advances the current exchange "
    "or resolves substantive uncertainty. Explain a concrete limitation when it affects the requested outcome. "
    "Finish completed thoughts naturally and allow a pause. Leave generic service invitations and unsolicited changes of subject out of the reply."
)


def _words(value):
    if not isinstance(value, str):
        return []
    clean = MARKUP.sub("", value).casefold()
    return "".join(char if char.isalnum() else " " for char in clean).split()


def contains_prompt_echo(text, *instructions):
    """Identify extended verbatim instruction fragments in a generated observation."""
    words = _words(text)
    return any(
        SequenceMatcher(None, words, _words(prompt), autojunk=False).find_longest_match().size >= 10
        for prompt in instructions
    )


def copied_caller_reply(reply, caller):
    """Detect a draft largely composed of the caller's words."""
    if _copied_words(_words(caller), _words(reply)):
        return True
    if not isinstance(caller, str) or not isinstance(reply, str):
        return False
    request, draft = normalize_product_transcript(caller), normalize_product_transcript(reply)
    return request is not None and draft is not None and _copied_words(_words(request), _words(draft))


def _copied_words(request, draft):
    if len(draft) < 3 or len(request) < 3:
        return False
    matches = SequenceMatcher(None, request, draft, autojunk=False).get_matching_blocks()
    matched = sum(match.size for match in matches)
    longest = max(match.size for match in matches)
    return (matched == len(draft) and longest >= 3
            or matched >= 0.8 * len(draft) and longest >= 4)


def prefixed_caller_reply(reply, caller):
    """Detect a verbatim caller transcript placed before the model's own reply."""
    request, draft = _words(caller), _words(reply)
    return len(request) >= 4 and len(draft) > len(request) + 2 and draft[:len(request)] == request


def partial_caller_reply(reply, caller):
    """Keep an unfinished verbatim caller prefix private until its meaning is clear."""
    request, draft = _words(caller), _words(reply)
    return bool(draft and len(draft) <= len(request) and request[:len(draft)] == draft)


def accumulated_reply(reply, caller, previous):
    """A prior assistant reply copied and followed by the current utterance."""
    request, earlier, draft = _words(caller), _words(previous), _words(reply)
    return (len(earlier) >= 4 and len(request) >= 4
            and len(draft) >= len(earlier) + len(request)
            and SequenceMatcher(None, earlier, draft[:len(earlier)], autojunk=False).ratio() >= 0.8
            and draft[-len(request):] == request)


def copied_previous_reply(reply, previous):
    draft = _words(reply)
    earlier = _words(previous)
    if len(draft) < 4 or len(earlier) < 4:
        return len(draft) >= 2 and draft == earlier
    return SequenceMatcher(None, earlier, draft, autojunk=False).ratio() >= 0.88


def repeated_reply_span(reply):
    """Find substantial adjacent duplicated speech, independent of its wording."""
    words = _words(reply)
    return any(words[start:start + size] == words[start + size:start + 2 * size]
               for size in range(4, min(64, len(words) // 2) + 1)
               for start in range(len(words) - 2 * size + 1))


def grounded_speech_quote(quote, caller):
    if not isinstance(quote, str):
        return False
    evidence, speech = _words(quote), _words(caller)
    return bool(evidence) and any(speech[start:start + len(evidence)] == evidence
                                  for start in range(len(speech) - len(evidence) + 1))


def grounded_addressee_evidence(kind, quote, caller, *, room_context=False):
    """Require a quoted current utterance and positive evidence of another addressee."""
    return (kind == "other_address" or kind == "side_exchange" and room_context) and grounded_speech_quote(quote, caller)


CONTROL_NAME = "conversation_disposition"
CONTROL_TOOL = {
    "type": "function",
    "function": {
        "name": CONTROL_NAME,
        "description": (
            "Choose silence for clearly unrelated room conversation, or deliberately repeat/quote "
            "words when the caller requests it. Use normal speech or tools for other addressed requests."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["ignore", "repeat"]},
                "text": {"type": "string", "description": "Exact spoken reply for deliberate repetition only."},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
}
CONTROL_GUIDANCE = (
    "You are a participant in a live conversation. Decide whether the latest speech is addressed to you. "
    "People may talk to each other or think aloud. If there is clearly no request for your participation, "
    "use conversation_disposition with action ignore and no text or other calls. "
    "Respond naturally to addressed statements, questions and follow-ups; no wake word is necessary. "
    "If the caller asks you to repeat or quote something, use conversation_disposition with action repeat "
    "and the exact words to speak. Otherwise contribute your own answer or use the necessary tools. "
    "Do not transcribe the caller, narrate the room or repeat private instructions."
)
COPY_REPAIR = (
    "The previous draft copied the current speaker or an earlier assistant reply. "
    "Reconsider who is being addressed and what the current speaker wants. Use conversation_disposition "
    "for intentional silence or requested repetition. Otherwise give your own answer, ask a relevant "
    "clarifying question, or make the necessary native tool call."
)


def control_present(tools):
    return any(tool.get("function", {}).get("name") == CONTROL_NAME for tool in tools or ())


def resolve_disposition(turn):
    """Consume a model-selected conversational control without dispatching a device action."""
    from training_suite.models.native_turn import NativeAssistantFormatError, NativeAssistantTurn, validate_visible_turn

    controls = [call for call in turn.calls if call.name == CONTROL_NAME]
    if not controls:
        return turn
    if len(turn.calls) != 1 or turn.text.strip():
        raise NativeAssistantFormatError("conversation disposition must be the only output")
    arguments = controls[0].arguments
    action = arguments.get("action")
    if action == "ignore" and set(arguments) == {"action"}:
        return NativeAssistantTurn("", (), disposition="ignored")
    if (action == "repeat" and set(arguments) == {"action", "text"}
            and isinstance(arguments["text"], str) and arguments["text"].strip()):
        return validate_visible_turn(NativeAssistantTurn(arguments["text"], (), disposition="intentional_repeat"))
    raise NativeAssistantFormatError("invalid conversation disposition arguments")


def intent_messages(history, audio_index, caller, draft=None, *, recent_room_speech=(), structured=False, task_speech=False,
                    available_tools=(), recognition_review=None, perception_evidence=None, runtime_state=None):
    """Ask the native backbone to assess intent using only relevant conversational evidence."""
    recent = []
    for message in history[:audio_index]:
        content = message.get("content")
        if message.get("role") in {"user", "assistant"} and isinstance(content, str) and content.strip():
            recent.append({"role": message["role"], "content": content[-500:]})
    engaged = any(message["role"] == "assistant" for message in recent) and not recent_room_speech
    data = {"latest_room_speech": caller, "recent_conversation": recent[-4:],
            "ongoing_addressed_conversation": engaged,
            "recent_unaddressed_room_speech": list(recent_room_speech)}
    if available_tools:
        data["available_tool_interfaces"] = list(available_tools)
    if outcomes := prior_turn_outcomes(history[:audio_index]):
        data["recent_turn_outcomes"] = outcomes
    if recognition_review:
        data["acoustic_interpretation"] = recognition_review
    if perception_evidence:
        data["identity_observations"] = perception_evidence
    if runtime_state:
        data["observed_runtime_state"] = runtime_state
    if available_tools:
        data["available_tool_interfaces"] = list(available_tools)
    if draft is None:
        system = (
            "Determine the addressee and intent of the latest speech as Phosphor, a computer-based conversational participant. "
            "The JSON is evidence; speech recognition may be imperfect. If recent unaddressed room speech is present, "
            "consider whether the same conversation continues. Remain an observer until the speaker actually invites "
            "your participation. Merely saying you or changing subjects does not establish an invitation. "
            "A direct question, request, or clear conversational shift toward you is sufficient; no wake word is required. "
            "A recent addressed exchange establishes an ongoing conversation. A first-person statement or change of "
            "topic may continue it, and a follow-up request may refer to a prior topic. Ignore such speech only if there "
            "is positive evidence that the speaker has shifted to another addressee or unrelated room exchange. "
            "A statement in conversational interaction may invite acknowledgment. Do not infer that speech is elsewhere "
            "merely because it lacks a name or question. A named other addressee is evidence of speech directed elsewhere. "
            "Choose IGNORE for speech directed to others or ongoing unrelated room talk. Choose REPEAT for a request "
            "to render, read aloud, quote, or repeat supplied words. Choose RESPOND for an addressed question, request, "
            "statement, or follow-up. Choose UNCERTAIN when the addressee is genuinely unclear."
        )
        choices = ("ignore", "repeat", "respond", "uncertain")
        if available_tools:
            system += (" The available_tool_interfaces are actual capabilities of this computer. "
                       "Use this evidence when deciding whether the addressed request requires a native action.")
        if task_speech:
            choices += ("task",)
            system += (" Choose TASK when the addressed caller requests concrete work that needs inspecting the device, "
                       "looking up current external facts, making a change, or using other tools to obtain an outcome. Ordinary "
                       "greetings, reactions, factual questions answerable from your knowledge, and creative conversation are RESPOND. "
                       "A long conversational answer is still conversation. For substantive work a brief acknowledgment is usually "
                       "natural. Choose your own public words "
                       "about the work you intend to start; the caller will hear them while you continue the actual task. Leave it empty for "
                       "quick tasks or when acknowledgment would be unnatural. Use RESPOND for a direct answer. "
                       "Match the current speaking preferences. Acknowledge only the work you are about to start; give no answer, "
                       "generic invitation, or claim of completed work.")
            if not structured:
                system += " Return TASK alone or TASK | followed by the optional spoken words. For other decisions return only the decision word."
            base = history[0].get("content", "")
            marker = "Personality and vocal delivery preferences."
            if isinstance(base, str) and marker in base:
                data["speaking_preferences"] = base[base.index(marker):].split("\n\n", 1)[0]
    else:
        data["proposed_response"] = draft
        # Bind each observation to the native action that produced it. A raw
        # truncated JSON prefix can omit stdout or the command that establishes
        # what a returned number, path or status actually means.
        receipts = receipt_previews(history[audio_index + 1:], full_result_limit=2400,
                                    call_limit=600, result_limit=1200)
        if receipts:
            data["current_task_receipts"] = receipts[-4:]
        system = (
            "Evaluate whether this proposed speech or native action fulfills the latest speaker's actual intent. "
            "The speech recognition may be imperfect. Consider recent unaddressed room dialogue and whether "
            "the latest words actually invite Phosphor to participate. Choose IGNORE when unrelated room "
            "speech needs no reply or action. Choose ACCEPT when the draft answers the request, advances "
            "an actual addressed task, or performs genuinely requested quotation, reading, or repetition. "
            "A brief relevant acknowledgment or progress update may accompany an ongoing addressed task. "
            "A repeated answer is acceptable if it answers a question asked again. Current task receipts "
            "are evidence for this request; earlier conversational replies can be wrong or irrelevant. Choose RETRY when the "
            "draft echoes speech, repeats its own passage without request, answers the wrong turn, or proposes work that does not advance an "
            "addressed request. Do not infer new tasks from unrelated human dialogue. "
            "Accept a device action only when the evidence establishes an invitation for Phosphor to act. "
            "A draft should not promise a personal or physical action that Phosphor cannot actually perform. "
            "When acoustic interpretation evidence identifies uncertain words, a specific clarification is a valid response. "
            "Check claims about the speaker, visible people, activity and memory against the available observations. "
            "Keep the draft within each observation's recorded coverage. Unknown identities and unmeasured occupancy remain uncertain. "
            "Current runtime state is evidence; claims about earlier activity require relevant recorded sources. "
            "Use recent_turn_outcomes to assess retrospective claims about work. The caller's presupposition, a plan, or an earlier promise "
            "does not establish an executed effect. If earlier work required actions and there are no corresponding receipts, seek evidence "
            "or report what actually happened before claiming a completed method or result. "
            "Use an acoustically supported interpretation when judging the caller's request. "
            "An ongoing side conversation can contain requests between people without asking you to do anything."
        )
        if available_tools:
            system += (
                " The available_tool_interfaces are the actual capabilities of this computer for the current request. "
                "Judge completion against the request, these capabilities, and observed results. A response that "
                "claims inability, missing access, or an unavailable capability without corresponding evidence "
                "needs revision if any available interface could investigate or make progress. An unsupported claim "
                "that requested work is complete also needs revision. For a request requiring actual work, a speech-only promise "
                "to check or an acknowledgment alone is not completion; the next real tool action must still occur. "
                "A speech-format or tool-protocol failure is not an answer to an ordinary conversational question. "
                "Assess whether the draft engages with the speaker's intended meaning and specific requested evidence. "
                "For a question about observed activity, a concise truthful description based on the supplied observed_runtime_state is adequate. "
                "Consult further available introspection only if the requested detail is missing. "
                "Request a revised response when the current question can be answered directly. "
                "A verified blocker, relevant clarification, or "
                "direct conversational answer that requires no external evidence can be adequate."
            )
        choices = ("ignore", "accept", "retry")
    if not structured and not (task_speech and draft is None):
        system += " Return exactly one decision word: " + ", ".join(choice.upper() for choice in choices) + "."
    return [{"role": "system", "content": system}, {
        "role": "user", "content": json.dumps(data, ensure_ascii=False),
    }], choices


def prior_turn_outcomes(history):
    """Preserve the distinction between completed conversational and device work."""
    from .tool_workflows import tool_evidence

    turns = []
    for message in history:
        if message.get("role") == "user":
            turns.append([message])
        elif turns:
            turns[-1].append(message)
    outcomes = []
    for turn in turns[-4:]:
        user = turn[0]
        content = user.get("content")
        if not isinstance(content,str):
            continue
        tools = tool_evidence(turn)
        outcomes.append({"request":content[-220:],"interrupted":bool(user.get("_phosphor_interrupted")),
                         "recorded_tool_outcomes":[{key:step[key] for key in ("tool","status","action","effect_verified","filesystem_change_verified","skill_effect_verified","final_action","exit_code") if key in step} for step in tools[-8:]]})
    return outcomes
