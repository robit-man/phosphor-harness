"""Use the installed microphone and speakers with a running Prism backplane."""

import argparse
import asyncio
from contextlib import aclosing
import json
from pathlib import Path
import signal

from training_suite.sophon_live_client import INPUT_FRAME_BYTES, SAMPLE_RATE, run_live, stop_process
from training_suite.sophon_acoustic_websocket import PROTOCOL, read_acoustic_token
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries

from .control import settings, validated_prism
from .preferences import read_preferences
from .pulse_audio import AudioRouteChanged, echo_cancel, select_devices
from .voice_activity import publish_activity


async def check_connection(config, token):
    from websockets.asyncio.client import connect

    async with connect(config["url"], proxy=None, open_timeout=3, close_timeout=1, max_size=65_536,
                       additional_headers={"Authorization": f"Bearer {token}"}) as socket:
        reply = json.loads(await asyncio.wait_for(socket.recv(), timeout=4))
        if reply.get("type") != "session.ready" or reply.get("protocol") != PROTOCOL:
            raise RuntimeError("Prism did not accept the acoustic connection.")
    print("Prism accepted the authenticated acoustic connection.")


def log_event(root, event, **fields):
    try:
        publish_activity(root, event)
    except OSError as error:
        print(json.dumps({"event": "activity_status_failed", "error_type": type(error).__name__}), flush=True)
    print(json.dumps(fields | {"event": event}), flush=True)


async def listen_route(args, config, token, prefs, route):
    source, sink = route
    silence = prefs.get("silence_ms", config["silence_ms"])
    boundaries = SophonVoiceBoundaries(
        SileroSpeechProbability(args.vad), draft_silence_ms=min(192, silence - 32),
        commit_silence_ms=silence,
    )
    reply_active = pcm_started = False
    with echo_cancel(source, sink, prefs.get("echo_cancel", False)) as (microphone, speaker):
        async def capture():
            recorder = await asyncio.create_subprocess_exec(
                "parec", "--raw", "--rate=16000", "--format=s16le", "--channels=1",
                "--latency-msec=40", "--client-name=Phosphor Prism microphone",
                f"--device={microphone}", stdout=asyncio.subprocess.PIPE,
            )
            try:
                first = True
                loop = asyncio.get_running_loop()
                next_check = loop.time() + 1
                while True:
                    frame = await asyncio.wait_for(recorder.stdout.readexactly(INPUT_FRAME_BYTES), timeout=3)
                    if first:
                        args.ready.touch()
                        log_event(args.root, "listening", source=source, sink=sink)
                        first = False
                    if loop.time() >= next_check:
                        next_check = loop.time() + 1
                        active = await asyncio.to_thread(select_devices, args.source or None, args.sink or None,
                                                         prefer_default=prefs.get("microphone") == "")
                        if active != route:
                            raise AudioRouteChanged("The selected audio device changed.")
                    yield bytes(len(frame)) if reply_active and not prefs.get("interrupt", True) else frame
            except (TimeoutError, asyncio.IncompleteReadError) as error:
                raise AudioRouteChanged("The microphone stream was interrupted.") from error
            finally:
                await stop_process(recorder)

        async def player():
            volume = prefs.get("volume")
            level = [f"--volume={round(volume * 65536 / 100)}"] if volume is not None else []
            return await asyncio.create_subprocess_exec(
                "pacat", "--playback", "--raw", f"--rate={SAMPLE_RATE}", "--format=s16le",
                "--channels=1", "--latency-msec=40", "--client-name=Phosphor Prism speech",
                f"--device={speaker}", *level, stdin=asyncio.subprocess.PIPE,
            )

        def report_event(event):
            nonlocal reply_active, pcm_started
            kind = event["type"]
            if kind == "input.committed":
                reply_active, pcm_started = True, False
            elif kind == "client.first_pcm_received":
                pcm_started = True
            elif kind in {"response.cancel", "client.playback_drained", "client.playback_aborted"} or (
                kind == "response.done" and (event.get("status") != "ok" or not pcm_started)
            ):
                reply_active = False
                if kind == "response.done":
                    log_event(args.root, "turn_failed")
            log_event(args.root, kind, **event)

        async with aclosing(capture()) as frames:
            await run_live(config["url"], frames, boundaries, player,
                           lambda text: print(text, flush=True), report_event,
                           token=token, prebuffer_ms=prefs.get("buffer_ms", config["prebuffer_ms"]))


async def listen(args, config, token):
    prefs = read_preferences(args.root)
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        while True:
            args.ready.unlink(missing_ok=True)
            try:
                route = await asyncio.to_thread(select_devices, args.source or None, args.sink or None,
                                                prefer_default=prefs.get("microphone") == "")
                await listen_route(args, config, token, prefs, route)
                return
            except AudioRouteChanged as error:
                log_event(args.root, "microphone_reconnecting", reason=str(error))
                await asyncio.sleep(0.5)
    except asyncio.CancelledError:
        pass
    finally:
        args.ready.unlink(missing_ok=True)
        loop.remove_signal_handler(signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--vad", type=Path)
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--sink")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = validated_prism(**settings(args.root)["prism"])
    token = read_acoustic_token(Path(config["token_file"]))
    if args.check:
        asyncio.run(check_connection(config, token))
    elif args.ready is None or args.vad is None:
        parser.error("listening requires --ready and --vad")
    else:
        asyncio.run(listen(args, config, token))


if __name__ == "__main__":
    main()
