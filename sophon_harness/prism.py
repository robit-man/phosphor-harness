"""Use the installed microphone and speakers with a running Prism backplane."""

import argparse
import asyncio
from contextlib import ExitStack, aclosing
import inspect
import json
from pathlib import Path
import signal

from websockets.exceptions import WebSocketException

from training_suite.sophon_live_client import INPUT_FRAME_BYTES, SAMPLE_RATE, run_live, stop_process
from training_suite.sophon_acoustic_websocket import PROTOCOL, read_acoustic_token
from training_suite.sophon_vad import SileroSpeechProbability

from .control import manage_prism_backend, settings, validated_prism
from .preferences import read_preferences
from .reasoning import read_reasoning
from .pulse_audio import AudioRouteChanged, echo_cancel, playback_latency_ms, prefer_high_fidelity_output, prepare_wireless_output, select_devices
from .voice_activity import publish_activity
from .runtime_observatory import publish_runtime_event

CAPTURE_STALL_SECONDS = 10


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
        publish_runtime_event(root, {**fields, "event": event})
    except OSError as error:
        print(json.dumps({"event": "activity_status_failed", "error_type": type(error).__name__}), flush=True)
    print(json.dumps(fields | {"event": event}), flush=True)


def reasoning_options(root, client):
    """Only forward controls exposed by the installed acoustic client."""
    if "reasoning" in inspect.signature(client).parameters:
        return {"reasoning": lambda: read_reasoning(root)}
    return {}


def trace_options(client):
    parameters = inspect.signature(client).parameters
    return {name: True for name in ("trace_tools", "trace_final_text", "observe_voice") if name in parameters}


async def listen_route(args, config, token, prefs, route):
    source, sink = route
    silence = prefs.get("silence_ms", config["silence_ms"])
    from .learned_duplex import load_turn_policy, speech_boundaries

    def turn_log(**fields):
        log_event(args.root, fields.pop("event"), **fields)

    turn_policy = load_turn_policy(turn_log)
    boundaries = speech_boundaries(turn_policy, turn_log, SileroSpeechProbability(args.vad), silence, start_ms=256)
    reply_active = pcm_started = False
    with ExitStack() as routes:
        # Prism's default path preserves the native microphone and PCM rate.
        # WebRTC processing is still available as an explicit preference.
        use_aec = prefs.get("echo_cancel", False)
        try:
            microphone, speaker = routes.enter_context(echo_cancel(source, sink, use_aec, full_mix=True))
        except AudioRouteChanged:
            use_aec = False
            microphone, speaker = source, sink
            log_event(args.root, "echo_cancel_unavailable")
        devices = {"route": route, "microphone": microphone, "speaker": speaker}
        # Echo cancellation is bound to the device pair; a change reconnects that route.
        follow_in_place = not use_aec
        preparation = None
        preparations = set()

        def stop_preparation():
            nonlocal preparation
            if preparation is not None:
                preparation.cancel()
                preparation = None

        def start_preparation():
            nonlocal preparation
            stop_preparation()
            physical_sink = devices["route"][1]
            if physical_sink.startswith("bluez_output."):
                preparation = asyncio.create_task(prepare_wireless_output(
                    physical_sink, lambda event, **fields: log_event(args.root, event, **fields),
                    sample_rate=SAMPLE_RATE,
                ))
                preparations.add(preparation)
                preparation.add_done_callback(preparations.discard)

        async def capture():
            loop = asyncio.get_running_loop()
            first, interruptions = True, 0
            while True:
                recorder = await asyncio.create_subprocess_exec(
                    "parec", "--raw", "--rate=16000", "--format=s16le", "--channels=1",
                    "--latency-msec=40", "--client-name=Phosphor Prism microphone",
                    f"--device={devices['microphone']}", stdout=asyncio.subprocess.PIPE,
                )
                changed = None
                try:
                    next_check = loop.time() + 1
                    while changed is None:
                        try:
                            frame = await asyncio.wait_for(recorder.stdout.readexactly(INPUT_FRAME_BYTES), timeout=3)
                        except (TimeoutError, asyncio.IncompleteReadError) as error:
                            interruptions += 1
                            if not follow_in_place or interruptions > 20:
                                raise AudioRouteChanged("The microphone stream was interrupted.") from error
                            await asyncio.sleep(0.5)
                            changed = await asyncio.to_thread(select_devices, args.source or None, args.sink or None,
                                                              prefer_default=prefs.get("microphone") == "")
                            break
                        interruptions = 0
                        if first:
                            args.ready.touch()
                            log_event(args.root, "listening", source=devices["route"][0], sink=devices["route"][1])
                            first = False
                        if loop.time() >= next_check:
                            next_check = loop.time() + 1
                            active = await asyncio.to_thread(select_devices, args.source or None, args.sink or None,
                                                             prefer_default=prefs.get("microphone") == "")
                            if active != devices["route"]:
                                if not follow_in_place:
                                    raise AudioRouteChanged("The selected audio device changed.")
                                changed = active
                        # A stalled consumer can stop requesting frames even
                        # while parec itself is healthy. Bound that wait too.
                        capture_deadline.reschedule(loop.time() + CAPTURE_STALL_SECONDS)
                        yield bytes(len(frame)) if reply_active and not prefs.get("interrupt", True) else frame
                finally:
                    await stop_process(recorder)
                if changed != devices["route"]:
                    devices.update(route=changed, microphone=changed[0], speaker=changed[1])
                    if reply_active:
                        start_preparation()
                    log_event(args.root, "audio_route_followed", source=changed[0], sink=changed[1])

        async def player():
            volume = prefs.get("volume")
            level = [f"--volume={round(volume * 65536 / 100)}"] if volume is not None else []
            return await asyncio.create_subprocess_exec(
                "pacat", "--playback", "--raw", f"--rate={SAMPLE_RATE}", "--format=s16le",
                "--channels=1", f"--latency-msec={playback_latency_ms(devices['route'][1])}", "--client-name=Phosphor Prism speech",
                f"--device={devices['speaker']}", *level, stdin=asyncio.subprocess.PIPE,
            )

        def report_event(event):
            nonlocal reply_active, pcm_started
            kind = event["type"]
            if kind in {"input.transcript", "client.voice_played"}:
                heard = event.get("text")
                if isinstance(heard, str):
                    publish_runtime_event(args.root, {
                        "event": "voice_transcript" if kind == "input.transcript" else "voice_played",
                        "generation": event.get("generation"), "character_count": len(heard),
                    }, detail=heard)
                return
            if kind == "input.committed":
                reply_active, pcm_started = True, False
                start_preparation()
            elif kind == "client.first_pcm_received":
                pcm_started = True
            elif kind in {"response.cancel", "client.playback_drained", "client.playback_aborted"} or (
                kind == "response.done" and (event.get("status") != "ok" or not pcm_started)
            ):
                reply_active = False
                stop_preparation()
                if kind == "response.done":
                    reason = event.get("reason")
                    log_event(args.root, "turn_ignored" if reason == "conversation_ignored" else "turn_failed",
                              generation=event.get("generation"), reason=reason)
            if kind in {"response.tool.call", "tool.result", "response.text.final"}:
                # Trace native activity without copying tool arguments, result data or spoken text into the journal.
                details = {key: event[key] for key in ("generation", "name", "status") if key in event}
                if "id" in event:
                    details["call_id"] = event["id"]
                label = "response.text.progress" if kind == "response.text.final" and event.get("phase") == "progress" else kind
                log_event(args.root, label, **details)
            else:
                log_event(args.root, kind, **event)

        options = reasoning_options(args.root, run_live)
        if not options:
            log_event(args.root, "prism_reasoning_unavailable", reason="The installed Prism client uses the backend reasoning setting.")
        try:
            async with aclosing(capture()) as frames, asyncio.timeout(None) as capture_deadline:
                await run_live(config["url"], frames, boundaries, player,
                               lambda _text: None, report_event,
                               token=token, prebuffer_ms=prefs.get("buffer_ms", config["prebuffer_ms"]),
                               **trace_options(run_live), **options)
        finally:
            for task in list(preparations):
                task.cancel()
            await asyncio.gather(*preparations, return_exceptions=True)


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
                route = await asyncio.to_thread(prefer_high_fidelity_output, *route)
                await listen_route(args, config, token, prefs, route)
                # A managed backend can close the acoustic stream normally
                # during a restart. The listening service still owns it.
                args.ready.unlink(missing_ok=True)
                log_event(args.root, "microphone_reconnecting", reason="Prism closed the acoustic session.")
                try:
                    await asyncio.to_thread(manage_prism_backend, args.root, "start")
                except RuntimeError as error:
                    log_event(args.root, "prism_unavailable", reason=str(error)[:200])
                await asyncio.sleep(3)
            except AudioRouteChanged as error:
                log_event(args.root, "microphone_reconnecting", reason=str(error))
                await asyncio.sleep(0.5)
            except (OSError, asyncio.TimeoutError, WebSocketException) as error:
                # The backend restarts or loads its model; keep the client alive and reconnect when it is back.
                log_event(args.root, "microphone_reconnecting", reason="Reconnecting to Prism.")
                log_event(args.root, "prism_unavailable", reason=f"{type(error).__name__}: {error}"[:200])
                await asyncio.sleep(3)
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
