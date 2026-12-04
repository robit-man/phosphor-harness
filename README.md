# Sophon Standalone Harness

A Linux microphone and speaker harness for a native acoustic Qwen 4B backplane and the original Sophon streaming Talker. The Qwen 4B model receives audio embeddings and produces structured tool calls. Qwen Omni Adapters executes those calls through its authenticated tool API in a separate CPU process. The main harness owns tool-result reinjection, conversation history, and speech playback.

## Capabilities

The pinned adapter exposes 47 tools in 20 families. The harness adds a headlines tool. The model starts with clock, system information, arithmetic, session memory, web access, and typed tool discovery. Discovery adds the selected family's exact schemas to the next model round. Ask for the latest news to get dated headlines from BBC News, or supply a topic for Bing News discovery. The full catalog includes web search and fetch, documents and OCR, notes and tasks, MCP connections, file delivery, browser and desktop operations, camera requests, and device tools.

The harness preserves typed argument validation, native tool-result messages, and tool execution after the microphone turn commits. Host-changing and sensitive commands go through a local review of the exact call arguments. The tool server listens on loopback and stores its bearer token in a private file.

This Qwen 4B profile accepts microphone audio. Camera and desktop tools can return observations and artifact receipts. Their pixels require a vision-capable backplane. Connector credentials, camera services, an authorized desktop session, an archive, and background or helper workers are deployment prerequisites for the corresponding tools.

## Get started

The source pins are in [sources.lock.json](sources.lock.json). The tested acoustic bundle is `qwen4b-sophon-native-midpoint-cac37de`, supplied by the operator. It contains the Qwen3 weights, Omni donor projector, and trained connector. The speech worker needs an original Sophon E2E speech layout. Install PyTorch for the target CUDA platform and keep the adapter tool environment separate from the model environment. On Orin, use the NVIDIA build matched to JetPack.

```bash
python3 scripts/fetch_sources.py runtime/sources
python3 -m venv runtime/tools-venv
runtime/tools-venv/bin/pip install ./runtime/sources/qwen_omni_adapters .
mkdir -p runtime/state/workspace
```

Start the tool API in the tool environment.

```bash
runtime/tools-venv/bin/python -m sophon_harness.portal_server \\
  --adapters runtime/sources/qwen_omni_adapters \\
  --state runtime/state --workspace runtime/state/workspace
```

In a CUDA-enabled model environment, install this repository and the inference dependencies. The evaluated Orin package versions are in [requirements-orin-voice.txt](requirements-orin-voice.txt). Install the original Sophon engine dependencies in the Talker environment. The microphone runner uses PulseAudio-compatible `parec` and `pacat`, NumPy, SciPy, SoundFile, ONNX Runtime, Transformers, and the Fine-Tuning Suite acoustic loader. The Orin deployment exercised Transformers 4.57.6 and NVIDIA PyTorch 2.4.0a0 for the 4B model. The Talker may need its own Transformers and torchaudio environment.

Start the original Talker with the platform's GPU allocation in effect. Supply the same speech layout that was verified for the chosen checkpoint.

```bash
python -m sophon_harness.talker \\
  --source runtime/sources/sophon_realtime \\
  --speech-weights /path/to/sophon-speech-weights
```

Copy [profile.example.json](profile.example.json) beside the local acoustic bundle and set the paths. Use the normal hardware capture channel count. The Egg's ReSpeaker setup uses channel 0 of a six-channel input.

```bash
sophon-harness --token-file runtime/state/portal.token --reviews runtime/state/reviews \\
  voice --suite runtime/sources/fine_tuning_suite --profile /path/to/profile.json \\
  --vad runtime/sources/sophon_realtime/e2e/config/silero_vad.onnx \\
  --memory-mib 16384 --orin --channels 6
```

Speak into the microphone and pause for a response. The harness retains six turns in process memory and uses turn-based microphone capture and playback. Capture rearms after a short quiet interval following playback to reject the speaker's tail. Add `--probe /path/to/input.wav --probe-only` for an offline audio replay.

## Inspect tools and review an action

```bash
sophon-harness --token-file runtime/state/portal.token --reviews runtime/state/reviews tools
sophon-harness --token-file runtime/state/portal.token --reviews runtime/state/reviews reviews
```

To authorize one pending action, inspect its exact arguments, run the same command with `approve REVIEW_ID`, and repeat the request within five minutes. An approval is single-use. The adapter's independent configuration, ownership checks, and platform requirements still apply.

Use `attach /path/to/document.pdf` with the same CLI options to index an operator-selected document in the current voice session. Then ask the model to find information in the attachment. The document remains in the adapter's session store.

## Verification on Jetson AGX Orin

- The authenticated tool API returned all 47 schemas. Direct clock, calculator, typed discovery, attachment search and session memory checks passed.
- The recorded clock request produced a native call and a spoken answer grounded in the tool result. The recorded arithmetic request called the calculator with 9 instead of the spoken 19.
- The microphone service reached listening mode with its configured voice profile.

## Source and attribution

The tool API and catalog come from Qwen Omni Adapters. The audio embedding and committed-turn runtime come from Fine-Tuning Suite. The Talker, decoder, and vocoder are from the original Sophon Realtime release. The source dependencies retain their respective terms. Operator checkpoints, cloned voice profiles, credentials, and recorded conversations live outside this repository.
