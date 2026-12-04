"""Use one Ornith trunk for acoustic perception and native structured chat."""

from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import json
import re
from urllib.parse import urlsplit
import wave

import httpx
from training_suite.evals.audio_bridge import parse_tagged_audio_evidence
from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall, validate_visible_turn
from training_suite.training.audio_bridge_training import MEDIA_INSTRUCTION, MEDIA_SYSTEM_PROMPT

from .tools import VOICE_TOOL_ROUNDS, active_tools


@dataclass
class AudioTurn:
    pcm: bytes
    user_text: str | None = None


class NoIntelligibleSpeech(ValueError):
    """The acoustic bridge found no speech to route to chat."""


class InvalidAcousticEvidence(ValueError):
    """The acoustic bridge returned an invalid evidence envelope."""


def _audio_part(pcm: bytes) -> dict:
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(output.getvalue()).decode("ascii")}}


def _arguments(raw: str) -> dict:
    if not isinstance(raw, str) or len(raw) > 16_384:
        raise ValueError("invalid Ornith tool arguments")

    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate Ornith tool argument")
        return result

    def nonfinite(_):
        raise ValueError("nonfinite Ornith tool argument")

    try:
        value = json.loads(raw, object_pairs_hook=unique_object, parse_constant=nonfinite)
    except RecursionError as error:
        raise ValueError("Ornith tool arguments exceed nesting limits") from error
    if not isinstance(value, dict):
        raise ValueError("Ornith tool arguments must be an object")
    return value


class OrnithBackplane:
    prior_audio = ()

    def __init__(self, url: str, model: str, *, transport=None):
        address = urlsplit(url)
        if (address.scheme != "http" or address.hostname not in {"127.0.0.1", "::1"}
                or address.username is not None or address.path not in {"", "/"} or address.query or address.fragment):
            raise ValueError("Ornith requires an HTTP loopback server address")
        self.model = model
        self.client = httpx.Client(base_url=url, timeout=90, trust_env=False, transport=transport)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.client.close()

    def _chat(self, messages, *, max_tokens, **options):
        try:
            response = self.client.post("/v1/chat/completions", json={
                "model": self.model, "messages": messages, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, **options,
            })
            response.raise_for_status()
            choice = response.json()["choices"][0]
            if choice["finish_reason"] not in {"stop", "tool_calls"}:
                raise ValueError("incomplete Ornith response")
            message = choice["message"]
            if message.get("role") != "assistant":
                raise ValueError("invalid Ornith response role")
            return message
        except httpx.HTTPError as error:
            raise RuntimeError("Ornith request failed") from error
        except (IndexError, KeyError, TypeError, AttributeError) as error:
            raise ValueError("invalid Ornith response") from error

    def _perceive(self, turn):
        message = self._chat([
            {"role": "system", "content": MEDIA_SYSTEM_PROMPT},
            {"role": "user", "content": [_audio_part(turn.pcm), {"type": "text", "text": MEDIA_INSTRUCTION}]},
        ], max_tokens=256, repeat_penalty=1.1, cache_prompt=False)
        content = message.get("content")
        if not isinstance(content, str):
            raise InvalidAcousticEvidence("missing Ornith acoustic evidence")
        evidence = parse_tagged_audio_evidence(content)
        if not evidence["valid"]:
            raise InvalidAcousticEvidence("invalid Ornith acoustic evidence")
        if not evidence["speech_transcript"]:
            raise NoIntelligibleSpeech("no intelligible speech in Ornith acoustic evidence")
        turn.user_text = evidence["speech_transcript"]
        if observation := evidence["audio_observation"]:
            turn.user_text += f"\n\nBackground sounds: {observation}"
        turn.pcm = b""

    def _final_answer(self, rendered, max_new_tokens, cancelled):
        instruction = (
            "Use the tool results already returned for this request. "
            "Report an empty result or error accurately. Give a concise final answer."
        )
        if rendered[0]["role"] == "system":
            rendered[0]["content"] += f"\n\n{instruction}"
        else:
            rendered.insert(0, {"role": "system", "content": instruction})
        try:
            message = self._chat(rendered, max_tokens=max_new_tokens)
            if cancelled.is_set():
                return None
            answer = validate_visible_turn(self._decode(message, []))
            if answer.text:
                return answer
        except ValueError:
            if cancelled.is_set():
                return None
        return NativeAssistantTurn("I reached the tool limit before I could finish that request.", ())

    def complete_turn(self, messages, *, media=None, tools=None, audio_index=None, max_new_tokens, cancelled):
        if cancelled.is_set():
            return None
        if media is not None and media.user_text is None:
            self._perceive(media)
        if cancelled.is_set():
            return None
        heard = dict(self.prior_audio)
        if audio_index is not None:
            heard[audio_index] = media
        rendered = []
        for index, original in enumerate(messages):
            message = dict(original)
            if index in heard:
                message["content"] = heard[index].user_text
            if original.get("tool_calls"):
                message["tool_calls"] = [
                    {**call, "function": {**call["function"], "arguments": json.dumps(call["function"]["arguments"])}}
                    for call in original["tool_calls"]
                ]
            else:
                message.pop("tool_calls", None)
            rendered.append(message)
        allowed = active_tools(tools or [], messages, audio_index)
        current = messages[audio_index + 1:] if audio_index is not None else []
        rounds = [entry["tool_calls"] for entry in current if entry.get("tool_calls")]
        empty_results = Counter()
        result_names = set()
        for entry in current:
            if entry["role"] == "tool":
                if entry["name"] == "tool_search":
                    continue
                result_names.add(entry["name"])
                data = json.loads(entry["content"]).get("data")
                if isinstance(data, dict) and data.get("results") == []:
                    empty_results[entry["name"]] += 1
        lookup_attempts = sum(
            call["function"]["name"] in result_names for calls in rounds for call in calls
        )
        if len(result_names) == 1 and lookup_attempts >= 2 and sum(empty_results.values()) == lookup_attempts:
            return NativeAssistantTurn("I didn't find any matching results.", ())
        if allowed and len(rounds) >= VOICE_TOOL_ROUNDS:
            return self._final_answer(rendered, max_new_tokens, cancelled)
        options = {"tools": allowed, "tool_choice": "auto"} if allowed else {}
        message = self._chat(rendered, max_tokens=max_new_tokens, **options)
        if cancelled.is_set():
            return None
        turn = self._decode(message, allowed)
        previous = [call["function"] for calls in rounds for call in calls]
        novel = tuple(call for call in turn.calls
                      if {"name": call.name, "arguments": call.arguments} not in previous)
        if turn.calls and not novel:
            return self._final_answer(rendered, max_new_tokens, cancelled)
        return NativeAssistantTurn(turn.text, novel)

    @staticmethod
    def _decode(message, allowed):
        names = {item["function"]["name"] for item in allowed}
        calls = []
        for call in message.get("tool_calls") or []:
            try:
                function = call["function"]
                name, identifier = function["name"], call["id"]
                if (call.get("type") != "function" or name not in names
                        or not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", identifier)):
                    raise ValueError("invalid or unavailable Ornith tool call")
                calls.append(NativeToolCall(identifier, name, _arguments(function["arguments"])))
            except (KeyError, TypeError, AttributeError) as error:
                raise ValueError("invalid Ornith tool call") from error
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("invalid Ornith assistant content")
        return NativeAssistantTurn((content or "").strip(), tuple(calls))
