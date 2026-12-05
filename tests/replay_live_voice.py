"""Feed a frozen audio corpus into the running Egg voice service and read its receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import socket
import subprocess
import time

from training_suite.sophon_speech import SophonSpeech


SERVICE = "sophon9b-ornith.service"


def journal(*arguments):
    command = ["sudo", "-n", "journalctl", f"_SYSTEMD_USER_UNIT={SERVICE}", "--no-pager", *arguments]
    return subprocess.check_output(command, text=True)


def events(*arguments):
    decoder = json.JSONDecoder()
    result = []
    for line in journal(*arguments, "-o", "cat").splitlines():
        while line.startswith("{"):
            try:
                row, offset = decoder.raw_decode(line)
            except json.JSONDecodeError:
                break
            if "event" in row:
                result.append(row)
            line = line[offset:].lstrip()
    return result


def fixture_pcm(talker, language, text):
    started = time.monotonic()
    chunks = []
    first = None
    generated = 0
    max_deficit = 0.0
    for chunk in talker.frames(text, language):
        now = time.monotonic()
        if first is None:
            first = now
        max_deficit = max(max_deficit, now - first - generated / 48_000)
        chunks.append(chunk)
        generated += len(chunk)
    duration = generated / 48_000
    timings = {"audio_s": round(duration, 3), "first_pcm_s": round(first - started, 3),
               "wall_rtf": round((time.monotonic() - started) / duration, 3),
               "stream_deficit_s": round(max_deficit, 3)}
    converted = subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "s16le", "-ar", "24000", "-ac", "1",
        "-i", "pipe:0", "-ar", "16000", "-f", "s16le", "pipe:1",
    ], input=b"".join(chunks), check=True, capture_output=True).stdout
    return bytes(8_000) + converted + bytes(32_000), timings


def inject(endpoint, size, pcm):
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
        client.settimeout(4)
        client.connect(endpoint)
        for offset in range(0, len(pcm), size):
            client.send(pcm[offset:offset + size].ljust(size, b"\0"))


def received_case(case, before, timeout):
    deadline = time.monotonic() + timeout
    rows = []
    while time.monotonic() < deadline:
        rows = events("--after-cursor", before)
        heard = {row["generation"]: row["transcript"] for row in rows if row.get("event") == "voice_transcript"}
        for final in reversed(rows):
            if final.get("event") not in {"turn_complete", "turn_failed"} or final.get("generation") not in heard:
                continue
            generation = final["generation"]
            selected = [row for row in rows if row.get("generation") == generation]
            completed = {row["name"] for row in selected
                         if row.get("event") == "tool_result" and row["status"] == "ok"}
            called = Counter(name for row in selected if row.get("event") == "tool_call" for name in row["names"])
            errors = {row["name"] for row in selected
                      if row.get("event") == "tool_result" and row["status"] == "error"}
            verified = {row["name"] for row in selected
                        if row.get("event") == "tool_result" and row.get("skill_effect_verified")}
            expected = set(case.get("expected", ()))
            one_of = set(case.get("one_of", ()))
            reply = " ".join(row["text"] for row in selected if row.get("event") == "voice_reply_prepared").casefold()
            reply_alternatives = case.get("reply_includes_one_of", ())
            workflows = {name for row in selected if row.get("event") == "voice_model_request"
                         for name in row.get("workflows", ())}
            return {
                "case": case["id"], "expected": sorted(expected), "successful_tools": sorted(completed),
                "passed": final["event"] == "turn_complete" and expected <= completed
                          and (not one_of or bool(one_of & completed))
                          and not set(called).intersection(case.get("forbidden", ()))
                          and all(count <= called[tool] for tool, count in case.get("minimum_calls", {}).items())
                          and set(case.get("expected_errors", ())) <= errors
                          and set(case.get("expected_verified", ())) <= verified
                          and set(case.get("workflows", ())) <= workflows
                          and all(value.casefold() in reply for value in case.get("reply_includes", ()))
                          and (not reply_alternatives or any(value.casefold() in reply for value in reply_alternatives)),
                "generation": generation, "events": selected,
            }
        time.sleep(0.5)
    return {"case": case["id"], "passed": False, "reason": "no settled production voice turn", "events": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=55)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    cases = json.loads(args.cases.read_text())
    invocation = subprocess.check_output(
        ["systemctl", "--user", "show", SERVICE, "--property=InvocationID", "--value"], text=True,
    ).strip()
    ready_events = events(f"_SYSTEMD_INVOCATION_ID={invocation}", "--grep", '"event": "voice_validation_ready"')
    if not ready_events:
        raise RuntimeError("no fixture audio endpoint reported by the current voice service")
    live = ready_events[-1]
    if not Path(live["socket"]).is_socket():
        raise RuntimeError("no fixture audio socket on the running voice service")
    talker = SophonSpeech(profile["speech_worker_url"], voice=profile.get("voice"))
    for case in cases:
        audio, timings = fixture_pcm(talker, profile["language"], case["utterance"])
        cursor = json.loads(journal("-n", "1", "-o", "json"))["__CURSOR"]
        inject(live["socket"], live["frame_bytes"], audio)
        receipt = received_case(case, cursor, case.get("timeout_s", args.timeout))
        print(json.dumps({**receipt, "fixture_talker": timings}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
