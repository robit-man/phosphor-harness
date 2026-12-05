"""Private spoken input for a terminal's actual hidden password prompt."""

from __future__ import annotations

import os
import re
import tempfile
import termios

PASSWORD_REQUEST = "The terminal is waiting for a password. Say password is followed by the password, spell it, or say cancel."
PASSWORD_PROMPT = re.compile(
    r"[^\r\n]{0,180}\b(?:password|passphrase)\b[^\r\n:]{0,100}:\s*\Z", re.IGNORECASE,
)
TERMINAL_HANDLE = re.compile(r"term-[a-f0-9]{24}\Z")

_DIGITS = dict(zip(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"), "0123456789"))
_PHONETIC = dict(zip(
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november "
    "oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu".split(),
    "abcdefghijklmnopqrstuvwxyz",
))
_SYMBOLS = {
    "at": "@", "dash": "-", "dot": ".", "exclamation": "!", "hash": "#", "percent": "%",
    "plus": "+", "slash": "/", "space": " ", "underscore": "_", "dollar": "$",
}


def spoken_password(transcript: str) -> str | None:
    """Accept a literal password or exact character spelling for mixed case."""
    text = transcript.strip()
    normalized = text.casefold().rstrip(".!?").strip()
    if normalized in {"cancel", "cancel password", "cancel the password"}:
        return None
    if match := re.match(r"password is\b[,:]?\s+(.+)", text, re.IGNORECASE):
        return match.group(1).rstrip(".!?")
    if not normalized.startswith("spell "):
        raise ValueError("unrecognized password dictation")
    words = iter(normalized[6:].replace("x-ray", "xray").replace("x ray", "xray").replace(",", " ").split())
    output = []
    for word in words:
        if word in {"uppercase", "lowercase", "upper", "lower", "digit"}:
            value = next(words, "")
            if word == "digit":
                value = _DIGITS.get(value, value) if value else ""
                if value not in "0123456789" or len(value) != 1:
                    raise ValueError("unrecognized password digit")
            else:
                value = _PHONETIC.get(value, value)
                if not re.fullmatch(r"[a-z]", value):
                    raise ValueError("unrecognized password letter")
                if word in {"upper", "uppercase"}:
                    value = value.upper()
            output.append(value)
        elif word in _SYMBOLS:
            output.append(_SYMBOLS[word])
        elif word in _PHONETIC:
            output.append(_PHONETIC[word])
        elif re.fullmatch(r"[a-z0-9]", word):
            output.append(word)
        else:
            raise ValueError("unrecognized password spelling")
    if not output:
        raise ValueError("empty password spelling")
    return "".join(output)


def hidden_password_prompt(receipt: dict) -> bool:
    """Require a password label at the cursor and a terminal with echo disabled."""
    if not PASSWORD_PROMPT.search(receipt.get("text", "")):
        return False
    tty = receipt.get("session", {}).get("tty")
    if not tty:
        return False
    try:
        descriptor = os.open(tty, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            flags = termios.tcgetattr(descriptor)[3]
        finally:
            os.close(descriptor)
    except (OSError, termios.error):
        return False
    return bool(flags & termios.ICANON) and not bool(flags & termios.ECHO)


def terminal_with_spoken_input(base, terminal_error):
    """Extend the adapter's terminal store using its echo-checked secret input."""
    class SpokenTerminal(base):
        def execute(self, owner, arguments):
            if "secret_file" in arguments:
                raise terminal_error("Wait for the terminal password prompt and speak the credential to the voice session.")
            receipt = super().execute(owner, arguments)
            if arguments.get("action") in {"read", "create", "send", "key"}:
                handle = receipt.get("handle") or receipt.get("session", {}).get("handle")
                if handle:
                    try:
                        snapshot = receipt if arguments["action"] == "read" else super().execute(
                            owner, {"action": "read", "handle": handle, "lines": 8},
                        )
                    except terminal_error:
                        snapshot = {}
                    if hidden_password_prompt(snapshot):
                        receipt["terminal_password_prompt"] = handle
            return receipt

        def send_password(self, owner, handle, password):
            if not isinstance(handle, str) or not TERMINAL_HANDLE.fullmatch(handle):
                raise ValueError("invalid terminal handle")
            if not isinstance(password, str) or not password or any(char in password for char in "\r\n\0"):
                raise ValueError("invalid terminal password")
            encoded = password.encode("utf-8")
            if len(encoded) > 4096:
                raise ValueError("terminal password exceeds the input limit")
            snapshot = super().execute(owner, {"action": "read", "handle": handle, "lines": 8})
            if not hidden_password_prompt(snapshot):
                return False
            with tempfile.NamedTemporaryFile(prefix="phosphor-terminal-") as secret:
                secret.write(encoded)
                secret.flush()
                receipt = super().execute(owner, {
                    "action": "send", "handle": handle, "secret_file": secret.name, "submit": True,
                })
            return bool(receipt.get("input_delivered") and receipt.get("secret_input"))

    return SpokenTerminal()
