"""Operate the standalone Sophon harness and local tools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .tools import CORE_TOOLS, PortalTools


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools-url", default="http://127.0.0.1:18214")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, help=argparse.SUPPRESS)
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("tools", help="List the exact tool catalog")
    actions.add_parser("skills", help="Inspect the local learned-skill evidence and activation status")
    attach = actions.add_parser("attach", help="Index an operator-selected document for the voice session")
    attach.add_argument("path", type=Path)
    location = actions.add_parser("location", help="Supply or clear approximate location for the current session")
    location_source = location.add_mutually_exclusive_group(required=True)
    location_source.add_argument("--file", type=Path, help="Operator-provided geolocation JSON")
    location_source.add_argument("--clear", action="store_true")
    run = actions.add_parser("voice", help="Run local audio capture and playback")
    run.add_argument("--suite", type=Path, required=True, help="Pinned Fine-Tuning Suite source checkout")
    run.add_argument("--profile", type=Path, required=True)
    run.add_argument("--vad", type=Path, required=True)
    run.add_argument("--memory-mib", type=int, help="CUDA memory reservation for the native Qwen 4B loader")
    run.add_argument("--ornith-url", help="Loopback address of the Ornith llama-server")
    run.add_argument("--ornith-model", default="ornith-1.5-9b")
    run.add_argument("--image", type=Path, help="Attach this JPEG or PNG to each committed voice or probe turn")
    run.add_argument("--orin", action="store_true")
    run.add_argument("--channels", type=int, default=1)
    run.add_argument("--channel", type=int, default=0)
    run.add_argument("--source")
    run.add_argument("--sink")
    run.add_argument("--duplex", action="store_true", help="Keep the microphone open and cancel replies on spoken interruptions")
    run.add_argument("--echo-cancelled-input", action="store_true", help="Duplex input already uses an echo canceller or isolated audio route")
    run.add_argument("--preferences-root", type=Path, help=argparse.SUPPRESS)
    run.add_argument("--ready-file", type=Path, help=argparse.SUPPRESS)
    run.add_argument("--probe", type=Path, action="append", default=[])
    run.add_argument("--probe-only", action="store_true")
    run.add_argument("--probe-history", action="store_true", help="Retain conversation state across WAV replays")
    args = parser.parse_args()

    if args.command == "voice":
        if not 0 <= args.channel < args.channels <= 32:
            parser.error("choose a valid PulseAudio capture channel")
        if args.probe_only and not args.probe:
            parser.error("supply at least one WAV with --probe-only")
        if args.ornith_url is None and args.memory_mib is None:
            parser.error("supply --memory-mib for Qwen 4B or --ornith-url for Ornith 9B")
        if args.image is not None and args.ornith_url is None:
            parser.error("--image requires the 9B backplane")
        if (args.duplex or args.echo_cancelled_input) and args.ornith_url is None:
            parser.error("local duplex audio requires the 9B backplane")
        sys.path.insert(0, str(args.suite.resolve(strict=True)))
        from .voice import start
        start(args)
        return

    if args.command == "attach":
        with PortalTools(args.tools_url, args.token_file) as tools:
            value = tools.attach(args.path)
    elif args.command == "location":
        supplied = None if args.clear else json.loads(args.file.read_text(encoding="utf-8"))
        with PortalTools(args.tools_url, args.token_file) as tools:
            value = tools.set_location(supplied)
    elif args.command == "skills":
        with PortalTools(args.tools_url, args.token_file) as tools:
            value = tools.skills.status()
    else:
        with PortalTools(args.tools_url, args.token_file) as tools:
            value = [
                {**item, "shown_initially": item["function"]["name"] in CORE_TOOLS}
                for item in tools.definitions
            ]
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
