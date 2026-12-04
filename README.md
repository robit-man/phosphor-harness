# Sophon Standalone Harness

A Linux microphone and speaker harness with interchangeable Ornith 1.5 9B and native acoustic Qwen 4B backplanes and the original Sophon streaming Talker. Qwen Omni Adapters executes structured tool calls through its authenticated tool API in a separate CPU process. The harness owns tool-result reinjection, conversation history, and speech playback.

## Capabilities

The pinned adapter exposes 47 tools in 20 families. The harness adds a headlines tool. The model starts with clock, approximate current location, system information, arithmetic, session memory, web access, and typed tool discovery. Discovery makes the complete catalog available by family and retains each selected family's exact schemas throughout the turn. The catalog includes shell execution, dedicated terminal sessions, workspace files, web, documents, notes and tasks, MCP, file delivery, browser, desktop, camera, and peripheral tools.

The harness preserves typed argument validation, native tool-result messages, and tool execution after the microphone turn commits. Host-changing and sensitive commands go through a local review of the exact call arguments. The tool server listens on loopback and stores its bearer token in a private file.

Both profiles accept microphone audio. Ornith also accepts an operator-selected JPEG or PNG alongside the spoken request. Camera and desktop tools can return observations and artifact receipts. The microphone session consumes their text receipts. Connector credentials, camera services, an authorized desktop session, an archive, and background or helper workers are deployment prerequisites for the corresponding tools.

## Prepare the shared runtime

The source and weight pins are in [sources.lock.json](sources.lock.json). Install PyTorch for the target CUDA platform and keep the adapter tool environment separate from the model environment. On Orin, use the NVIDIA build matched to JetPack.

```bash
python3 scripts/fetch_sources.py runtime/sources
python3 -m venv runtime/tools-venv
runtime/tools-venv/bin/pip install ./runtime/sources/qwen_omni_adapters .
mkdir -p runtime/state/workspace
```

Start the tool API in the tool environment.

```bash
runtime/tools-venv/bin/python -m sophon_harness.portal_server \
  --adapters runtime/sources/qwen_omni_adapters \
  --state runtime/state --workspace runtime/state/workspace
```

In a CUDA-enabled model environment, install this repository and the inference dependencies. The evaluated Orin package versions are in [requirements-orin-voice.txt](requirements-orin-voice.txt). Install the original Sophon engine dependencies in the Talker environment. The microphone runner uses PulseAudio-compatible `parec` and `pacat`, NumPy, SciPy, SoundFile, ONNX Runtime, Transformers, and the Fine-Tuning Suite acoustic loader. The Orin deployment exercised Transformers 4.57.6 and NVIDIA PyTorch 2.4.0a0 for the 4B model. The Talker may need its own Transformers and torchaudio environment.

## Run Ornith 1.5 9B with Sophon speech

Ornith uses the published Q4_K_M language weights and combined BF16 projector. The same loaded 9B model first transcribes committed audio with the trained projector, then responds to the transcript or emits native structured calls. Only visible assistant text reaches the original Sophon Talker. The 9B profile inherits the same tool catalog, review rules, and six-turn history.

Download the pinned weights and verify their sizes and SHA-256 digests. The script fetches the Ornith model, its projector, and the original Sophon speech assets.

```bash
python -m pip install huggingface-hub==0.36.0
python scripts/fetch_ornith_weights.py runtime/weights
```

Build the pinned llama.cpp server with the Qwen Omni Adapters build script. It applies the tested JSON schema patches and sets the CUDA architecture and allocator options for Jetson. Start the model processes under the host's GPU allocation.

```bash
bash runtime/sources/qwen_omni_adapters/scripts/build_llama_cpp.sh "$(realpath runtime/sources/llama_cpp)"
runtime/sources/llama_cpp/build/bin/llama-server \
  --model runtime/weights/ornith_weights/ornith-1.5-9b-q4_k_m.gguf \
  --mmproj runtime/weights/ornith_weights/mmproj-ornith15-omni-audio-bridge-bf16.gguf \
  --alias ornith-1.5-9b --host 127.0.0.1 --port 18215 --no-webui --jinja \
  --cors-origins http://127.0.0.1:18215 --no-cors-credentials \
  --reasoning-format deepseek --device CUDA0 --mmproj-device CUDA0 --gpu-layers 99 \
  --fit off --ctx-size 8192 --parallel 1 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on
```

In a separate terminal and the Talker environment, start the original speech worker. Add `--orin` on Jetson Orin. To use a compatible private voice profile, supply a separate speech layout containing that profile under `voices/`.

```bash
python -m sophon_harness.talker \
  --source runtime/sources/sophon_realtime \
  --speech-weights runtime/weights/sophon_speech
```

Start the microphone client using [ornith-profile.example.json](ornith-profile.example.json). Choose the channel count for your hardware. The Egg's ReSpeaker uses channel 0 of a six-channel input.

```bash
sophon-harness --token-file runtime/state/portal.token --reviews runtime/state/reviews \
  voice --suite runtime/sources/fine_tuning_suite --profile ornith-profile.example.json \
  --ornith-url http://127.0.0.1:18215 \
  --vad runtime/sources/sophon_realtime/e2e/config/silero_vad.onnx --channels 6
```

## Run the native Qwen 4B profile

The tested Qwen 4B acoustic bundle is `qwen4b-sophon-native-midpoint-cac37de`, supplied by the operator. It contains the Qwen3 weights, Omni donor projector, and trained connector. Start the original Talker as above and copy [profile.example.json](profile.example.json) beside the local acoustic bundle. Set the paths in your copy.

```bash
sophon-harness --token-file runtime/state/portal.token --reviews runtime/state/reviews \
  voice --suite runtime/sources/fine_tuning_suite --profile /path/to/profile.json \
  --vad runtime/sources/sophon_realtime/e2e/config/silero_vad.onnx \
  --memory-mib 16384 --orin --channels 6
```

Speak into the microphone and pause for a response. Capture rearms after a short quiet interval following playback to reject the speaker's tail. Add `--probe /path/to/input.wav --probe-only` for an offline audio replay. Repeat `--probe` with `--probe-history` to replay a multi-turn conversation.

With the 9B profile, add `--image /path/to/image.png` to attach the current contents of a JPEG or PNG file at commit. The vision projector receives the image pixels alongside the transcribed request. The backplane carries the resulting visual evidence through that turn's structured tool calls. Keep the image at or below 8 MiB.

## Inspect tools and review an action

```bash
sophon-harness --token-file runtime/state/portal.token --reviews runtime/state/reviews tools
sophon-harness --token-file runtime/state/portal.token --reviews runtime/state/reviews reviews
```

To authorize one pending action, inspect its exact arguments, run the same command with `approve REVIEW_ID`, and repeat the request within five minutes. An approval is single-use. The adapter's independent configuration, ownership checks, and platform requirements still apply.

Use `attach /path/to/document.pdf` with the same CLI options to index an operator-selected document in the current voice session. Attach an audio or video file the same way to use the adapter's media inspection tools. These tools report observed media metadata. Native image input uses `voice --image`.

Use `location --file /path/to/location.json` with the same CLI options to provide approximate location to the current session. A location object can contain a city, region, and country. Use `location --clear` to remove it. The tool reports unavailable when the session has no location.

Tool failures retain the executor's reason, exit code, or approved alternatives. The model can correct invalid arguments or choose an indicated capability. A transient read can repeat the exact request once. A rejected schema is repaired before dispatch. Sensitive calls, including corrections to an already reviewed shell command, require their own exact one-shot approval.

The voice profile accepts `tool_timeout_s` for longer calls. A transport timeout may leave the outcome unknown, so verify command effects before requesting another execution.

## Verification on Jetson AGX Orin

- Ornith 9B answered six of seven recorded conversation turns correctly. It called the clock and calculator, returned 56 for eight times seven, and repeated a phrase only when asked to do so in this replay. It gave a wrong answer to the cow question. The earlier 4B replay answered two of the seven correctly and used a generation-only harness.
- The separate spoken news replay called the headlines tool and produced a spoken answer. The documents replay discovered the typed search tool and reported the empty result. These tests exercised four paths through the 48-schema catalog. Other tools may require their own service setup and validation.
- First non-silent PCM for the seven 9B replays ranged from 5.561 to 8.627 seconds after turn commit, with a median of 5.789 seconds. The live device uses the ReSpeaker microphone and its configured speaker output with the operator's existing voice profile.
- The runtime captures a committed audio turn, runs the acoustic bridge, and then sends the transcript through Ornith's native chat template. This profile is turn-based. Its 9B audio bridge results are separate from the original Sophon's full-duplex benchmark.

## Source and attribution

The tool API and catalog come from Qwen Omni Adapters. The committed-turn runtime and the Ornith audio bridge come from Fine-Tuning Suite. [Ornith 1.5 9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) is MIT-licensed. Its [published GGUF artifacts](https://huggingface.co/cudabenchmarktest/Ornith-1.5-9B-Omni-Audio-Bridge-GGUF) include Apache-2.0 components from Qwen3-Omni. The Talker, decoder, and vocoder come from [Sophon Realtime 4B E2E](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-E2E) under Apache-2.0. Operator checkpoints, cloned voice profiles, credentials, and recorded conversations live outside this repository.
