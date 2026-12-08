"""Use the installed microphone and speakers with a running Prism backplane."""

import argparse
import asyncio
from contextlib import aclosing
from pathlib import Path
import signal

from training_suite.sophon_live_client import INPUT_FRAME_BYTES, SAMPLE_RATE, run_live, stop_process
from training_suite.sophon_acoustic_websocket import read_acoustic_token
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries

from .control import settings, validated_prism


async def listen(args):
    config = validated_prism(**settings(args.root)["prism"])
    token = read_acoustic_token(Path(config["token_file"]))
    boundaries = SophonVoiceBoundaries(
        SileroSpeechProbability(args.vad), commit_silence_ms=config["silence_ms"],
    )

    async def capture():
        recorder = await asyncio.create_subprocess_exec(
            "parec", "--raw", "--rate=16000", "--format=s16le", "--channels=1",
            "--latency-msec=40", "--client-name=Phosphor Prism microphone",
            f"--device={args.source}", stdout=asyncio.subprocess.PIPE,
        )
        try:
            frame = await recorder.stdout.readexactly(INPUT_FRAME_BYTES)
            args.ready.touch()
            print("Phosphor Prism is listening.", flush=True)
            yield frame
            while True:
                yield await recorder.stdout.readexactly(INPUT_FRAME_BYTES)
        finally:
            await stop_process(recorder)

    async def player():
        return await asyncio.create_subprocess_exec(
            "pacat", "--playback", "--raw", f"--rate={SAMPLE_RATE}", "--format=s16le",
            "--channels=1", "--latency-msec=40", "--client-name=Phosphor Prism speech",
            f"--device={args.sink}", stdin=asyncio.subprocess.PIPE,
        )

    args.ready.unlink(missing_ok=True)
    loop = asyncio.get_running_loop()
    async with aclosing(capture()) as frames:
        task = asyncio.create_task(run_live(
            config["url"], frames, boundaries, player,
            lambda text: print(text, flush=True), lambda _event: None,
            token=token, prebuffer_ms=config["prebuffer_ms"],
        ))
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
        try:
            await task
        except asyncio.CancelledError:
            pass
        finally:
            loop.remove_signal_handler(signal.SIGTERM)
            args.ready.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--vad", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--sink", required=True)
    asyncio.run(listen(parser.parse_args()))


if __name__ == "__main__":
    main()
