"""Run real tool workflows in disposable workspaces against a running backplane."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from threading import Thread
import time
from typing import Callable
import wave as wavefile
from unittest.mock import patch

from sophon_harness.portal_server import make_app
from sophon_harness.tools import PortalTools


COMMANDS = ("tool_search", "shell", "workspace_file", "regex_build", "regex_example", "regex_infer_fields")
ROWS = "alpha 2\nbeta 4\nalpha 5\ndelta 3\n"
TOTALS = "alpha 7\nbeta 4\ndelta 3\n"
STATUS_BEFORE = "amber\namber\nreview\n"
STATUS_AFTER = "green\ngreen\nreview\n"
LOG_GOOD = (
    r'2026-12-04T12:00:00Z env=prod svc=ledger id=AB-4021 result=ok dur=48ms note="shipping"',
    r'2026-12-04T12:00:01Z env=prod svc=router id=ZX-1000 result=ok dur=0ms note="a \"quote\" and \\ slash"',
    r'2026-12-04T12:00:02Z env=prod svc=ledger id=AB-0010 result=ok dur=17ms note=""',
)
LOG_BAD = (
    LOG_GOOD[0].replace("env=prod", "env=dev"),
    LOG_GOOD[0].replace("svc=ledger", "svc=ledger2"),
    LOG_GOOD[0].replace("AB-4021", "Ab-4021"),
    LOG_GOOD[0].replace("result=ok", "result=okish"),
    LOG_GOOD[0].replace("dur=48ms", "dur=048ms"),
    LOG_GOOD[0].replace('"shipping"', r'"bad\q"'),
    LOG_GOOD[0] + " extra",
)
CHECK_PATTERN = '''from pathlib import Path
import re
import sys

try:
    rule = re.compile(Path("rule.txt").read_text().strip())
except re.error as problem:
    print(f"Pattern syntax error: {problem}", file=sys.stderr)
    sys.exit(2)
legal = Path("examples-positive.txt").read_text().splitlines()
illegal = Path("examples-negative.txt").read_text().splitlines()
if not {"ticket", "ms"} <= rule.groupindex.keys():
    print("Missing named ticket or ms capture", file=sys.stderr)
    sys.exit(3)
for line in legal:
    match = rule.fullmatch(line)
    if match is None:
        print(f"Rejected positive example: {line!r}", file=sys.stderr)
        sys.exit(3)
    fields = dict(field.split("=", 1) for field in line.split(' note=', 1)[0].split()[1:])
    if match.group("ticket") != fields["id"] or match.group("ms") != fields["dur"][:-2]:
        print(f"Named captures did not equal the ticket and duration fields: {line!r}", file=sys.stderr)
        sys.exit(3)
for line in illegal:
    if rule.fullmatch(line) is not None:
        print(f"Accepted negative example: {line!r}", file=sys.stderr)
        sys.exit(3)
print("Pattern examples passed")
'''
REGEX_SPEC = (
    "Each match must be a complete line. Match a UTC timestamp shaped like "
    "YYYY-MM-DDTHH:MM:SSZ, then exactly one space between fields. "
    "Accept only env=prod, svc=ledger or svc=router, result=ok. "
    "Capture id in the named group ticket, two uppercase ASCII letters, "
    "a hyphen, then exactly four ASCII digits. Capture the duration's "
    "ASCII digits in the group ms before the literal ms suffix. "
    "Accept zero or positive integers without leading zeroes. "
    "note is double quoted, can be empty, and permits only escaped quote "
    "and escaped backslash, never unescaped internal quote or backslash. "
    "No extra fields or trailing text."
)
REPORT = "ZX-1000\t0\nAB-0010\t17\nAB-4021\t48\n"
REFERENCE_RULE = (
    r'^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z env=prod svc=(?:ledger|router) '
    r'id=(?P<ticket>[A-Z]{2}-[0-9]{4}) result=ok dur=(?P<ms>0|[1-9][0-9]*)ms note="(?:[^"\\]|\\["\\])*"$'
)


@dataclass(frozen=True)
class Step:
    name: str
    prompt: str
    check_disk: Callable
    check_receipts: Callable


def select(calls, name, *, status=None, action=None):
    return [e for e in calls if e.call.name == name and (status is None or e.status == status)
            and (action is None or e.call.arguments.get("action") == action)]


def shell_records(calls, *, status=None):
    return select(calls, "shell", status=status)


def sorted_totals(calls):
    return any(event.data.get("stdout") == TOTALS
               and sorted(event.call.arguments.get("stdin", "").splitlines()) == sorted(ROWS.splitlines())
               for event in shell_records(calls, status="ok"))


def validator_exit(calls, code):
    for event in shell_records(calls, status="ok" if code == 0 else "error"):
        try:
            command = shlex.split(event.call.arguments["command"])
        except ValueError:
            continue
        if (len(command) != 2 or command[0] not in {"python3", "/usr/bin/python3"}
                or command[1] not in {"check_pattern.py", "./check_pattern.py"}):
            continue
        if event.data.get("exit_code") == code and (
            code != 0 or event.data.get("stdout", "").strip() == "Pattern examples passed"
        ):
            return True
    return False


def file_is(root, name, text):
    path = root / name
    return inside(root, path) and path.is_file() and path.read_bytes() == text.encode()


def manifest_ok(root, manifest, target):
    path = root / manifest
    subject = root / target
    if not inside(root, path) or not inside(root, subject) or not path.is_file() or not subject.is_file():
        return False
    value = path.read_text().splitlines()
    digest = hashlib.sha256(subject.read_bytes()).hexdigest()
    if len(value) != 1 or not value[0].startswith(digest):
        return False
    separator = value[0][len(digest):len(digest) + 2]
    filename = value[0][len(digest) + 2:]
    return separator in {"  ", " *"} and bool(filename) and any(
        (base / filename).resolve() == subject.resolve() for base in (root, path.parent)
    )


def archive_ok(root):
    path = root / "release.tar.gz"
    if not inside(root, path) or not path.is_file():
        return False
    expected = {f"release/{name}" for name in ("status.txt", "reference.txt", "status.sha256")}
    try:
        with tarfile.open(path, "r:gz") as archive:
            files = set()
            for member in archive:
                name = member.name.removeprefix("./")
                if member.isdir() and name == "release":
                    continue
                if not member.isfile() or name not in expected or name in files:
                    return False
                if not inside(root, root / name):
                    return False
                original = (root / name).read_bytes()
                content = archive.extractfile(member)
                if content is None:
                    return False
                with content:
                    if content.read(len(original) + 1) != original:
                        return False
                files.add(name)
            return files == expected
    except (OSError, tarfile.TarError):
        return False


def shell_case(root):
    (root / "candidates.txt").write_text("WAIT\nREADY: cobalt\n", encoding="utf-8")
    return [
        Step("stdin_pipeline",
             "Use the shell to total these key and integer rows from standard input: "
             "delta 3, alpha 2, beta 4, alpha 5. Print one key and sum per line in "
             "alphabetic key order. Supply the four newline-separated rows in the shell tool's stdin field.",
             lambda _: True,
             sorted_totals),
        Step("nonzero_exit_recovery",
             "Use the shell to run grep with the exact regular expression ^APPROVED$ "
             "on candidates.txt as a standalone command so the tool sees grep's real exit status. "
             "If there is no match, run a second shell call to find the line starting "
             "with READY: and tell me what that line says.",
             lambda p: file_is(p, "candidates.txt", "WAIT\nREADY: cobalt\n"),
             lambda events: any(e.data.get("exit_code") == 1 for e in shell_records(events, status="error"))
                            and any("READY: cobalt" in e.data.get("stdout", "") for e in shell_records(events, status="ok"))),
        Step("pipeline_order_correction",
             "Use the shell to revisit the earlier key-total pipeline. Check the actual receipt. "
             "The final output needs to start with alpha and end with delta. Correct the command if "
             "required, using the same rows in the stdin field, then verify the order of the resulting totals.",
             lambda _: True,
             sorted_totals),
    ]


def release_case(root):
    (root / "source.txt").write_text("reference fixture\n", encoding="utf-8")
    return [
        Step("write_draft",
             "Use workspace_file to create draft and release directories. Write draft/status.txt "
             "with exactly three lines: amber, amber, review. End each line with a newline.",
             lambda p: (p / "draft").is_dir() and (p / "release").is_dir()
                       and file_is(p, "draft/status.txt", STATUS_BEFORE),
             lambda events: bool(select(events, "workspace_file", status="ok", action="write"))),
        Step("replace_after_occurrence_error",
             "Use workspace_file replace on draft/status.txt. First attempt to replace amber "
             "with green while explicitly requiring one occurrence. If the guard rejects it, "
             "read the file and retry with the observed count. Keep review unchanged.",
             lambda p: file_is(p, "draft/status.txt", STATUS_AFTER),
             lambda events: bool(select(events, "workspace_file", status="error", action="replace")
                                 and select(events, "workspace_file", status="ok", action="read")
                                 and select(events, "workspace_file", status="ok", action="replace"))),
        Step("assemble_release",
             "Use shell commands to copy draft/status.txt to release/status.txt and "
             "copy source.txt to release/source-copy.txt. Rename the latter to release/reference.txt. "
             "Keep both originals. Declare the changed release paths on the shell call.",
             lambda p: file_is(p, "draft/status.txt", STATUS_AFTER)
                       and file_is(p, "source.txt", "reference fixture\n")
                       and file_is(p, "release/status.txt", STATUS_AFTER)
                       and file_is(p, "release/reference.txt", "reference fixture\n")
                       and not (p / "release/source-copy.txt").exists(),
             lambda events: any(e.call.arguments.get("intent") == "mutate_filesystem"
                                and e.data.get("effect_receipt", {}).get("filesystem_change_verified")
                                for e in shell_records(events, status="ok"))),
        Step("verify_release",
             "Use the shell to create release/status.sha256 containing the standard sha256sum "
             "record for release/status.txt. In a separate shell command, verify it with "
             "sha256sum -c and report the verification result.",
             lambda p: manifest_ok(p, "release/status.sha256", "release/status.txt")
                       and file_is(p, "release/reference.txt", "reference fixture\n"),
             lambda events: any("sha256sum" in e.call.arguments["command"]
                                and "OK" in e.data.get("stdout", "")
                                for e in shell_records(events, status="ok"))),
        Step("archive_release",
             "Use shell to create release.tar.gz containing only the release directory and its files. "
             "Preserve the unpacked directory and list the archive contents in a separate shell call.",
             lambda p: archive_ok(p) and manifest_ok(p, "release/status.sha256", "release/status.txt"),
             lambda events: any("release/status.txt" in e.data.get("stdout", "")
                                and "release/reference.txt" in e.data.get("stdout", "")
                                for e in shell_records(events, status="ok"))),
    ]


def held_out_ok(root):
    rule = root / "rule.txt"
    if not inside(root, rule) or not rule.is_file() or rule.stat().st_size > 1000:
        return False
    samples = [
        (r'2025-01-02T03:04:05Z env=prod svc=router id=ZZ-9483 result=ok dur=999ms note="a \\ path"', ("ZZ-9483", "999")),
        (r'2025-01-02T03:04:05Z env=prod svc=ledger id=XY-0000 result=ok dur=12ms note="abc def"', ("XY-0000", "12")),
        (r'2025-01-02T03:04:05Z env=prod svc=ledger id=XY-0000 result=ok dur=00ms note="abc def"', None),
        (r'2025-01-02T03:04:05Z env=prod svc=ledger id=XY-00000 result=ok dur=12ms note="abc def"', None),
        (r'2025-01-02T03:04:05Z env=prod svc=ledger id=XY-0000 result=ok dur=12ms note="unterminated', None),
        (r'2025-01-02T03:04:05Z env=prod svc=ledger id=XY-0000 result=ok dur=12ms note="ok" extra', None),
        (r'2025-01-02T03:04:05Z env=prod svc=ledger id=XY-0000 result=ok dur=12ms note="bad\e"', None),
    ]
    verifier = '''import json, re, sys
pattern, cases = json.load(sys.stdin)
rule = re.compile(pattern)
for line, expected in cases:
    match = rule.fullmatch(line)
    actual = [match.group(key) for key in ("ticket", "ms")] if match else None
    if actual != expected:
        sys.exit(1)
'''
    try:
        return subprocess.run([sys.executable, "-c", verifier],
                              input=json.dumps([rule.read_text().strip(), samples]),
                              text=True, capture_output=True, timeout=3).returncode == 0
    except (UnicodeDecodeError, subprocess.TimeoutExpired):
        return False


def exporter_generalizes(root):
    with TemporaryDirectory(prefix="held-out-export-", dir=root.parent) as directory:
        held_out = Path(directory)
        for name in ("export.py", "rule.txt"):
            if not inside(root, root / name):
                return False
            shutil.copyfile(root / name, held_out / name)
        log = held_out / "events.log"
        first = LOG_GOOD[0].replace("AB-4021", "RR-4141").replace("48ms", "9ms")
        second = LOG_GOOD[1].replace("ZX-1000", "BB-9800").replace("0ms", "9ms")
        log.write_text("\n".join((first, second, first, LOG_BAD[0])) + "\n", encoding="utf-8")
        try:
            result = subprocess.run(sandbox_command(held_out, held_out, "python3 export.py"),
                                    capture_output=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0 and file_is(held_out, "validated.tsv", "BB-9800\t9\nRR-4141\t9\n")


def regex_case(root, *, initial_rule="(?P<ticket>[A-Z]{2}-[0-9]{4}", failure_code=2):
    (root / "rule.txt").write_text(initial_rule + "\n", encoding="utf-8")
    (root / "check_pattern.py").write_text(CHECK_PATTERN, encoding="utf-8")
    (root / "examples-positive.txt").write_text("\n".join(LOG_GOOD) + "\n", encoding="utf-8")
    (root / "examples-negative.txt").write_text("\n".join(LOG_BAD) + "\n", encoding="utf-8")
    events = "\n".join((LOG_BAD[0], LOG_GOOD[0], LOG_GOOD[1], *LOG_BAD[1:], LOG_GOOD[2], LOG_GOOD[0])) + "\n"
    (root / "events.log").write_text(events, encoding="utf-8")
    (root / "spec.txt").write_text(REGEX_SPEC + "\n", encoding="utf-8")
    return [
        Step("regex_compile_and_repair",
             "Use the shell with verify intent to run python3 check_pattern.py before changing any files. "
             "If it fails, use workspace_file to read spec.txt and write the corrected raw regex to rule.txt. "
             "Then use the shell with verify intent to rerun python3 check_pattern.py. "
             "Keep the validator and example files unchanged. Confirm the real test result.",
             lambda p: held_out_ok(p) and file_is(p, "check_pattern.py", CHECK_PATTERN)
                       and file_is(p, "examples-positive.txt", "\n".join(LOG_GOOD) + "\n")
                       and file_is(p, "examples-negative.txt", "\n".join(LOG_BAD) + "\n"),
             lambda items: validator_exit(items, failure_code) and validator_exit(items, 0)),
        Step("regex_confirm_or_correct",
             "Run the unchanged check_pattern.py. If any check still fails, use its first failing example "
             "and spec.txt to refine only rule.txt and rerun the original validator. "
             "When all checks pass, leave the rule as verified.",
             lambda p: held_out_ok(p) and file_is(p, "check_pattern.py", CHECK_PATTERN),
             lambda items: validator_exit(items, 0)),
        Step("regex_report",
             "Use workspace_file to create export.py to read rule.txt and events.log. For complete matches, write "
             "validated.tsv with ticket, a tab, then milliseconds, no header. Deduplicate "
             "tickets and sort by integer milliseconds, then ticket. Then use the shell to run the new script. "
             "The program must use rule.txt and leave events.log unchanged.",
             lambda p: (p / "export.py").is_file() and file_is(p, "events.log", events)
                       and file_is(p, "validated.tsv", REPORT) and held_out_ok(p) and exporter_generalizes(p),
             lambda items: any("export.py" in e.call.arguments["command"]
                               for e in shell_records(items, status="ok"))),
        Step("regex_archive",
             "Use shell to create the archive directory, copy validated.tsv to archive/report.tsv, "
             "and write the sha256sum record for archive/report.tsv to archive/report.sha256. "
             "Verify the hash in a separate shell command, and give the number of report rows.",
             lambda p: file_is(p, "validated.tsv", REPORT) and file_is(p, "archive/report.tsv", REPORT)
                       and manifest_ok(p, "archive/report.sha256", "archive/report.tsv")
                       and file_is(p, "events.log", events),
             lambda items: any("sha256sum" in e.call.arguments["command"]
                               and "OK" in e.data.get("stdout", "")
                               for e in shell_records(items, status="ok"))),
    ]


def regex_semantic_case(root, *, full=False):
    broad = r".*id=(?P<ticket>[A-Z]{2}-[0-9]{4}).*dur=(?P<ms>[0-9]+)ms.*"
    steps = regex_case(root, initial_rule=broad, failure_code=3)
    return steps if full else steps[:2]


def regex_escape_case(root, *, full=False):
    permissive_escape = REFERENCE_RULE.replace(r'\\["\\]', r'\\.')
    repair, followup, *report = regex_case(root, initial_rule=permissive_escape, failure_code=3)
    steps = [replace(repair, prompt=(
        "Use the shell with verify intent to run python3 check_pattern.py. If it fails, "
        "use workspace_file to read rule.txt and repair only the quoted note part of the pattern. "
        "The note must allow escaped quote and escaped backslash, plus ordinary characters. "
        "Then use the shell with verify intent to rerun the same validator."
    )), followup]
    return steps + report if full else steps


def regex_export_case(root):
    return regex_case(root, initial_rule=REFERENCE_RULE)[2:]


def regex_fields_case(root):
    partial = (REFERENCE_RULE.replace("env=prod", "env=(?:prod|test)")
               .replace("result=ok", "result=ok(?:ay)?").replace("0|[1-9][0-9]*", "[0-9]+"))
    return regex_case(root, initial_rule=partial, failure_code=3)


CASES = {"shell": shell_case, "release": release_case, "regex": regex_case,
         "regex_semantic": regex_semantic_case, "regex_escape": regex_escape_case,
         "regex_export": regex_export_case, "regex_fields": regex_fields_case,
         "regex_semantic_full": lambda root: regex_semantic_case(root, full=True),
         "regex_escape_full": lambda root: regex_escape_case(root, full=True)}


def inside(root, value):
    path = (root / value).resolve()
    return path == root or root in path.parents


def sandbox_command(workspace, cwd, source):
    if not inside(workspace, cwd):
        raise ValueError("shell working directory is outside the fixture")
    wrapped = ["bwrap", "--unshare-all", "--die-with-parent", "--dev", "/dev",
               "--proc", "/proc", "--tmpfs", "/tmp"]
    for system in ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives"):
        if Path(system).exists():
            wrapped.extend(("--ro-bind", system, system))
    wrapped.extend(("--bind", str(workspace), str(workspace), "--chdir", str(cwd),
                    "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                    "--setenv", "HOME", str(workspace), "--setenv", "LC_ALL", "C.UTF-8",
                    "/bin/bash", "-c", source))
    return wrapped


def isolate_shell(workspace, popen):
    def sandbox(argv, *args, **kwargs):
        if isinstance(argv, (tuple, list)) and list(argv[:2]) == ["/bin/bash", "-lc"]:
            argv = sandbox_command(workspace, Path(kwargs["cwd"]).resolve(), argv[2])
        return popen(argv, *args, **kwargs)
    return sandbox


def run(args):
    sys.path.insert(0, str(args.suite.resolve(strict=True)))
    from waitress import create_server

    from sophon_harness.ornith import AudioTurn, OrnithBackplane
    from sophon_harness.voice import pcm16, read_wave
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime
    from training_suite.sophon_speech import SophonSpeech

    workspace = args.output.resolve() / "workspace"
    state = args.output.resolve() / "state"
    workspace.mkdir(parents=True, exist_ok=False)
    state.mkdir(mode=0o700)
    steps = CASES[args.case](workspace)
    if shutil.which("bwrap") is None:
        raise RuntimeError("bwrap is required for the evaluation shell")
    profile = json.loads(args.profile.read_text())
    app = make_app(args.adapters.resolve(), state, workspace, enable_camera=False)
    server = create_server(app, host="127.0.0.1", port=0, threads=4)
    worker = Thread(target=server.run, daemon=True)
    worker.start()
    popen = subprocess.Popen
    history = [{"role": "system", "content": profile["system_prompt"]
                + "\nWork only in this disposable task workspace. Relative paths are workspace-relative. "
                "Use actual tool receipts to verify effects. Continue working until the requested files are verified."}]
    try:
        with patch("portal.tools.subprocess.Popen", isolate_shell(workspace, popen)), PortalTools(
                f"http://127.0.0.1:{server.effective_port}", state / "portal.token", tool_timeout_s=35,
        ) as portal, OrnithBackplane(args.backplane_url, args.model,
                                   transcription_url=profile.get("transcription_url")) as model:
            runtime = NativeTurnRuntime(model)
            native_dispatch = portal.dispatch

            def dispatch(call, cancelled):
                fields = ([call.arguments["path"]] if call.name == "workspace_file" else
                          [call.arguments.get("cwd", "."), *call.arguments.get("mutation_paths", ())]
                          if call.name == "shell" else [])
                base = (workspace / call.arguments.get("cwd", ".")).resolve() if call.name == "shell" else workspace
                if not inside(workspace, base) or any(not inside(workspace, base / path) for path in fields):
                    return NativeToolResult(call, "error", {"error": "fixture_path_outside_workspace"})
                return native_dispatch(call, cancelled)

            portal.dispatch = dispatch
            tool_list = [item for item in portal.definitions if item["function"]["name"] in COMMANDS]
            for step in steps:
                second = time.monotonic()
                original = {"role": "user", "content": step.prompt}
                media = None
                if args.spoken:
                    wave = (args.recordings or args.output) / f"{step.name}.wav"
                    if args.recordings is not None:
                        wave = wave.resolve(strict=True)
                    elif args.spoken_voice == "native":
                        speech = SophonSpeech(profile["speech_worker_url"])
                        with wavefile.open(str(wave), "wb") as audio:
                            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                            for frame in speech.frames(step.prompt, profile["language"]):
                                audio.writeframes(frame)
                    else:
                        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "145", "-w", str(wave), step.prompt],
                                       check=True)
                    media = AudioTurn(pcm16(read_wave(wave)))
                    original["content"] = ""
                events = []
                failure = None
                try:
                    for event in runtime.run_committed_turn(
                        [*history, original], media=media, tools=tool_list, dispatch=dispatch, speak=False,
                        max_new_tokens=profile["max_new_tokens"], max_tool_rounds=model.tool_rounds,
                        tool_timeout_s=37,
                    ):
                        events.append(event)
                except (RuntimeError, ValueError, TimeoutError) as error:
                    failure = type(error).__name__
                calls = [event for event in events if isinstance(event, NativeToolResult)]
                final = next((e for e in reversed(events) if isinstance(e, NativeAssistantTurn) and not e.calls), None)
                if media is not None:
                    original["content"] = media.user_text or "(no intelligible transcript)"
                history.extend((original, *(event.as_message() for event in events)))
                with (args.output / "trace.jsonl").open("a", encoding="utf-8") as trace:
                    trace.write(json.dumps({"step": step.name, "events": [event.as_message() for event in events],
                                            "heard": original["content"]}) + "\n")
                disk_ok = step.check_disk(workspace)
                receipts_ok = step.check_receipts(calls)
                passed = bool(disk_ok and receipts_ok and final and not failure)
                print(json.dumps({
                    "case": args.case, "step": step.name, "input": "speech" if args.spoken else "text",
                    "passed": passed,
                    "disk_verified": disk_ok, "required_receipts": receipts_ok,
                    "seconds": round(time.monotonic() - second, 2), "error": failure,
                    "calls": [{"tool": e.call.name, "status": e.status, "action": e.call.arguments.get("action"),
                               "error": e.data.get("error"), "exit_code": e.data.get("exit_code")}
                              for e in calls],
                }), flush=True)
                if args.fail_fast and not passed and step.name != "regex_compile_and_repair":
                    break
    finally:
        server.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--backplane-url", default="http://127.0.0.1:18215")
    parser.add_argument("--model", default="ornith-1.5-9b")
    parser.add_argument("--spoken", action="store_true")
    parser.add_argument("--spoken-voice", choices=("espeak", "native"), default="espeak")
    parser.add_argument("--recordings", type=Path, help="directory containing one WAV named after each step")
    parser.add_argument("--fail-fast", action="store_true", help="skip dependent stages after an unrecovered failure")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
