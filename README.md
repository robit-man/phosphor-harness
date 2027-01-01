# Phosphor Harness

A Linux microphone and speaker harness with interchangeable Ornith 1.5 9B and native acoustic Qwen 4B backplanes and the original Sophon streaming Talker. Qwen Omni Adapters executes structured tool calls through its authenticated tool API in a separate CPU process. The harness owns tool-result reinjection, conversation history, and speech playback.

## Quickstart

Run this in your Linux desktop session. Phosphor detects the GPU and system audio devices, installs the runtime, downloads and verifies the roughly 12 GB weight bundle, and starts a duplex user service. Speak when the command says it is listening. [Phosphor weight bundle](https://huggingface.co/cudabenchmarktest/Phosphor)

```bash
npx --yes phosphor-harness
```

For a persistent CLI, run `npm install -g phosphor-harness` and then `phosphor`. From a source checkout, use `./quickstart.sh`. The normal install starts the service on login. Check it with `phosphor status`, follow activity with `phosphor logs`, or stop it and disable startup with `phosphor stop`.

The animated block icon opens service status, recent logs, pause, resume, restart, and separate controls for login startup and automatic updates. Gray resting blocks show that voice is paused. Green shows listening or hearing speech, amber shows starting or thinking, blue shows playback, purple shows memory consolidation, and a red cross shows a service failure. The tray starts with the desktop session through `phosphor-tray.service`, recovers automatically when its process crashes, and can also be opened with `npx --yes phosphor-harness tray`. Updates restore a missing indicator in an active graphical session. The updater checks npm every 15 minutes for a newer stable release. It retries temporary HTTP 404s for new release tarballs and defers to the next check if the package is still unavailable or another setup is running. Disable **Automatic updates** to stop these checks, or use **Check for updates now** whenever you want to update manually. Updating preserves the selected model, installer overrides, and the service's login and pause settings. An update restarts an enabled service whose previous process failed, while an intentionally stopped service stays paused.

**Observatory…** opens the native runtime window from the tray. The application launcher and `phosphor observatory` open the same single-instance window. Resize it, press F11 for fullscreen, or expand and page through packets for measured event detail. The HUE control persists your selected hue, with luminous yellow-orange phosphor as the default. The scope includes memory encoding and consolidation, inference decisions, tool execution, playback, updater and system activity, with a general event lane for additional runtime events. The scope follows actual local service and Prism events. The native mapping event is recorded in the launcher log to diagnose desktop display failures.

**Audio settings** lets you choose a microphone and speaker, follow the system defaults, adjust Phosphor’s volume, check the microphone level, and test the speaker. **Test voice** follows a live turn from speech detection to the selected speaker stream. **Conversation settings** covers spoken interruptions, turn-ending silence, echo cancellation, playback buffering, and optional spoken thinking for local Phosphor. **Reasoning** sets how much Prism thinks before it answers: Auto keeps the server's level and lets the model decide, while Off, Low, High and Extra high override it from the next turn, without a restart. **Model details** shows the local GPU and its automatic memory profile or tests the authenticated Prism connection.

**Voice source** sets the English voice for the next local Phosphor utterance and for a managed local Prism Talker advertising voice selection. Choose **Phosphor default**, **Omni Female**, or **Omni Male**. Use **Import voice clip…** in local Phosphor to enroll an additional reference. The two Omni presets come from the Qwen Omni Adapters indicator. A custom reference should contain at least five seconds of clear speech from one speaker whose voice you have permission to clone. Phosphor reads the first 12 seconds of supported WAV, MP3, M4A, FLAC, OGG or AAC files up to 50 MiB. It prepares the original Sophon conditioning on CPU and stores the resulting profile in private device state. The first custom import fetches about 1 GB of verified frontend weights. The bundled voices are ready offline. Package upgrades refresh an open tray in its existing desktop session, so new choices become visible during unattended updates. Japanese and Chinese use the configured Phosphor voice. Prism uses the voice configured by its remote service.

The local operator API at `http://127.0.0.1:18214/api/harness/voices` uses the bearer token in Phosphor’s private `state/portal.token`. `GET` lists voice IDs, supported languages and the active selection. `PUT` selects an ID from a JSON body such as `{"voice":"omni-male"}`. `POST` accepts a multipart upload in the `file` field, creates the private profile and selects it on success. The next utterance picks up the setting without a restart. An import failure preserves the previous selection.

Local Phosphor answers the transcribed request. When asked about a sound, it can use the sound evidence from that voice turn through a read-only tool.

### Spoken tasks and system message

The local native 9B service uses a small voice menu. The model can answer directly, call available read interfaces, use Bash or issue a `delegate` call with the task and one available capability family. The family list comes from the current device inventory. Selecting a family opens its typed tools for the current turn. It grants no additional permissions and performs no device action. The model can ask for further interfaces through `tool_search`. Speech preparation starts at a complete sentence or a model-written acknowledgment. The tool arguments and public words stay separate.

The original acoustic turn gate still decides when to publish speech and allow calls. A revised or cancelled draft cannot start work. After commit, the executor validates the actual model call and its arguments, returns a receipt and keeps that receipt tied to the call. The next decode sees the original speech, the current task and the relevant results. It can continue working, give a short progress update or speak the verified answer. The initial family choice uses the same voice decode as the acknowledgment. There is no separate routing checkpoint.

Choose **System message…** in the tray to view or edit the local Phosphor instructions. **Restore default** loads the built-in instructions and the active profile's system prompt. Save to apply the change to the next turn. The editor stores an override in `preferences.json`. Cancelling leaves the previous setting in place. The runtime adds personality, tool and device context separately. A remote Prism server controls its own system message.

The log records tool names, selection, dispatch, returned status and first PCM timing. Use `phosphor logs` to check the active placement and each turn's progress. A successful delegation receipt records selection only. Look for the actual tool receipt and completed speech before treating a request as fulfilled.

### Local Phosphor resource limits

Open **Models → Model details → Resource limits** in the tray. Choose **Automatic** or **Manual**. The same settings are available from the CLI. With a current harness installed, `phosphor resources` shows the resolved settings for this machine. If your global CLI is older, use `npx --yes phosphor-harness@0.4.138 resources` instead.

```bash
phosphor resources
phosphor resources manual --cpu-threads 3 --reserve-mib 4096 --microbatch 64
phosphor resources auto
```

Manual changes can specify just one setting. The first change starts from automatic values. Later changes keep the other manual settings. On a discrete GPU, `phosphor resources manual --cache-mib 512` limits the host prompt cache to 512 MiB. Set it to zero to disable it. The settings live in the installation's `preferences.json` and persist across updates. Applying a change restarts an active voice service and leaves a paused service paused.

| Setting | Automatic on discrete NVIDIA | Automatic on Jetson | Manual range |
| --- | --- | --- | --- |
| Free memory target | 1,024 MiB VRAM | 3,584 MiB shared RAM | Platform minimum to 65,536 MiB |
| Backplane CPU threads | Half the available CPUs, at most 8 | Same | 1–256, limited by CPU affinity |
| GPU microbatch | 256 tokens | 128 tokens | 64 or 128, plus 256 or 512 on discrete GPUs |
| Host prompt cache | 1,024 MiB | Disabled | 0–8,192 MiB on discrete GPUs |

Automatic mode recalculates the thread count at startup. The memory planner measures available capacity after the Talker loads, then chooses a context and placement within the remaining budget. It checks the free memory again after loading the backplane. Jetson also checks before turns and before growing the context. Higher measured requirements can raise the reserve. If the model cannot fit, the service releases its workers and retries. Lower the reserve or restore Automatic if it keeps waiting. Use `phosphor logs` to see the applied limits and chosen placement.

These settings apply to the local Phosphor backplane. The CPU count controls generation and prompt processing. Smaller GPU microbatches reduce the size of each prefill step. A larger memory target may move some work to the CPU or reduce the context. Both changes can increase reply latency. The memory target guides placement and admission. Other processes can still allocate memory, and the GPU can reach full utilization during inference. Prism backends have their own memory configuration.

### Memory, dreaming and personality

In **Memory and dreaming…**, enable **Remember conversations** to keep local transcripts, replies, and tool receipts. Phosphor uses the pinned Qwen Omni Adapters episodic store to recall source evidence and related facts. During idle periods, the resident local model consolidates pending episodes into summaries and typed links. Active recall folds repeated assertions together and keeps the original evidence.

Enable **Remember enrolled people and observed scenes** to use local perception memory. On an intelligible spoken turn, the runtime obtains current face and speaker observations from hardware that is available and enabled. The model can ask for a person's agreed name, enroll face or voice samples, recall earlier interactions and visual scenes, or remove enrolled templates. Candidate matches retain their modality and score, and unfamiliar observations are marked unknown. Raw face frames and utterance audio stay transient. Observed camera scenes are indexed using CLIP image features; text queries use its paired text encoder together with source descriptions and person associations. The identity lane shows observation, enrollment, recall and removal activity. Runtime activity and consolidation tools expose actual recorded state and source-backed memory, including failures and pending work.

The CPU assets are revision-pinned YuNet and SFace face models, the original Sophon CAM++ speaker encoder, and quantized CLIP ViT-B/32 encoders. The installer acquires these assets automatically and uses the available modalities on devices with limited resources. Face and speaker similarity thresholds are conservative open-set defaults intended for enrolled candidates and require device-specific calibration for stronger identification claims. [OpenCV face detection and recognition](https://legacy-docs.opencv.org/4.10.0/d0/dd4/tutorial_dnn_face.html) · [CAM++](https://arxiv.org/abs/2303.00332) · [CLIP](https://arxiv.org/abs/2103.00020).

**Learn compact model-bound memories during idle time** enables the pinned [Neural Commits](https://github.com/robit-man/neural-commits/tree/phosphor-native-runtime) native exact-claim runner and [Neural Commits Bridge](https://github.com/robit-man/neural-commits-bridge/tree/phosphor-native-runtime) revision store. Explicit source-backed facts and verified procedure details are queued during memory consolidation. The CPU worker fits an activation readout against the exact installed Ornith GGUF, qualifies independent paraphrases and an unrelated control, compresses its activation anchors, and admits a bridge revision only after native tokenizer readback reproduces the qualified claim. Questions matching a unique learned scope retrieve the compact readout across context compaction and fresh sessions. Related reusable procedures can surface as prior experience for different task instances; the model chooses how to adapt them and verifies current effects. Exact instance-specific factual scopes retain their original boundaries. Corrections retain immutable ancestry and suppress withdrawn source claims while a new candidate is pending. Compilation yields to active speech and waits for host memory. On constrained unified-memory systems the launcher can enable native idle backplane unloading based on the calculated shared-memory budget. The CPU fitting session uses its exact GGUF tokenizer to approve readouts without waking a second model copy, and a foreground request waits for the learner to release its memory before inference resumes. Measured pressure-recovery context limits persist across equivalent service restarts. Ordinary episodic recall remains available throughout. Readouts are bound to the installed foundation and native runtime; the current native provider qualifies Ornith GGUF, with other foundations requiring their own compatible learned catalog. The observatory and memory settings report actual queued, approved, interrupted and failed learning. The base native compiler currently resides in a private source repository. An installation with Git access to that exact pin enables native learning; without access, Phosphor starts with its ordinary episodic memory and reports the unavailable compiler. Once Git access is available, rerun the update installer to prepare the optional compiler. No repository credentials are embedded in the package.

Dreaming defaults to **Plugged in only** after the selected idle interval. **Battery-aware** reduces inference duty as charge falls and holds work below a 50% reserve. The worker pauses for active voice turns and when a known battery reading is unavailable. Choose **Pause dreaming** to keep recall and capture available while suspending background consolidation.

After consolidation, the local Phosphor backplane can revisit the device owner's explicit, source-backed memories. It records potential associations and learning questions in a bounded private archive, scores them for novelty and relevance, and tracks progress on its active goal. Associated facts can move up in later recall if the normal search already returned them. Generated reflections stay in the archive as hypotheses.

Idle reflection shares the existing power policy and yields to foreground input. An owner text turn beginning with `UNLEASHED:` requests exploration in the next eligible idle window. The authenticated memory status endpoint reports completed cycles, archive size, and the current mode.

In **Personality…**, see the style learned from explicit feedback and its source quotation. Choose a manual tone, level of detail, or formality to override the learned value. The response style is applied separately from the base system prompt. Local Phosphor manages its own memory and style. Prism connects to a separately operated acoustic server, which owns its conversation state.

Use **Models → Phosphor (local)** for the bundled backplane, or **Configure Prism…** to connect the same microphone and speaker to a running Prism backplane. Enter its authenticated `/acoustic` endpoint through a loopback connection and the path to a local token file with permissions `0600`. For a Prism server on another machine, use an SSH local forward to its acoustic port and enter the forwarded loopback address. Once the connection is configured, select **Phosphor Prism** in the tray. Prism mode uses the server's weights and tools. The local Phosphor mode uses the downloaded bundle and local tools.

Automatic setup targets Ubuntu/Debian with a PulseAudio-compatible user session and a working NVIDIA driver. Discrete GPUs need Ampere or newer and at least 16 GB of VRAM. On Jetson, the original voice and backplane models need enough available unified memory within the service's limits. Fresh devices may ask for the OS password to install missing system packages. Tool execution runs with the desktop user's permissions.

Use `phosphor --doctor` to see the full L4T release, CUDA driver API level, integrated GPU compute capability and proposed runtime. Orin with CUDA 13.2 or newer uses PyTorch 2.13.0 and TorchAudio 2.11.1 from the CUDA 13.2 index in a separate environment. The installer still uses NVIDIA's JetPack 6 wheels on supported Orin installations with Python 3.10. Other ARM64 configurations use the matching CUDA 12.6 or CUDA 13.0 wheels or a compatible system installation. Setup runs FP16 and BF16 CUDA operations, the Talker's audio resampler and a CUDA mel spectrogram before marking the environment ready. A custom distribution can provide an existing environment with `--manual --voice-python`. The model requires an integrated NVIDIA GPU with compute capability 8.0 or newer, sufficient unified memory, and Python 3.10–3.12. [NVIDIA JetPack release archive](https://developer.nvidia.com/embedded/jetpack-archive) · [NVIDIA's Orin PyTorch configuration](https://github.com/NVIDIA/Isaac-GR00T/tree/main/scripts/deployment)

### Release and automatic delivery

The repository release command tests the committed tree with the pinned
runtime dependencies available on `PYTHONPATH`. It packs that tree, pushes
the commit and version tag to GitHub, compares every packaged file with the
public source and publishes the candidate to npm under `duplex`. It checks
the public archive and registry integrity before reporting success.

```sh
npm run release
```

After qualification, the same pipeline checks the tagged commit and public
package again and promotes those exact bytes to `latest`.

```sh
npm run release -- --promote
```

Installed update timers fetch `latest`, verify the npm integrity field and
preserve the local model, preferences and paused state.

On the native 9B Jetson path, a near-fit startup checks available memory
for up to twelve seconds before selecting a split GPU and CPU placement.
The service can make one further placement check after sustained idle
headroom. It counts the current backplane's anonymous allocation and
excludes its file mappings. The supervisor measures available memory again
after stopping the old workers. Both slots keep their original size and the
configured reserve still applies.

### Backplane performance profiles (experimental)

The local Ornith backplane already uses the verified model/projector pair, CUDA,
Flash Attention, and Q8 KV on eligible GPU placements. Opt into a performance
profile from a source checkout containing these changes (or a future qualified
package). Retain any existing manual install overrides:

```bash
./quickstart.sh --manual --performance-profile accelerated --context auto
```

- `balanced`: capacity-first context planning. Default on discrete GPUs with at least 36 GiB and on unified-memory systems outside the native Phosphor 9B path.
- `auto` is the default on smaller discrete GPUs; an explicit profile selection persists across updates.
- `auto`: on discrete NVIDIA GPUs, prefer fully resident GPU contexts over
  larger CPU-KV placements; test fitted placement with GPU KV allowed before
  host-KV fitting. Use advertised batching, residency, and metrics flags.
  On Jetson, retain unified-memory planning and use smaller batches.
- `accelerated`: the same policy plus experimental, weight-free N-gram
  speculative decoding when the installed server advertises the required options.

| Hardware | Local Ornith batch / microbatch | Lookup / min / max draft |
| --- | --- | --- |
| RTX 3080 laptop / discrete GPU below 36 GiB reported | 1024 / 256 | 24 / 8 / 24 |
| A100 40/80 GB / discrete GPU with at least 36 GiB reported | 2048 / 256 | 24 / 8 / 24 |
| AGX Orin / Jetson unified memory | 512 / 128 | 24 / 4 / 12 |

The microbatch column shows automatic resource limits. Unknown discrete capacity uses the laptop settings. The nominal 16 GB laptop
admission check allows at least 15 GiB of reported VRAM (driver reservations
can reduce what nvidia-smi reports). The dense Ornith backplane needs its own
qualification; Qwen4 MoE's longer speculative drafts are not assumed optimal.

No model or projector is replaced, no stock/draft weights are downloaded, and
the pinned llama.cpp and its existing media, schema, and CPU-projector patches
are preserved. Unsupported optional flags are omitted. If optional flags cause
a startup failure, the same memory placement is retried without those flags;
existing host-KV/CPU placement fallback remains. Recovery after host memory
pressure uses the balanced policy. Jetson checks shared memory before loading,
after loading and on each turn. The effective context comes from the running server. Auto
context retains the existing tiered planner; an explicit `--context` may
request up to 1,048,576 tokens only when supported by model metadata and
available memory. A smaller resident window can be preferred over a larger
offloaded window. There is no promise of a million-token window for Ornith.

On native Phosphor with Jetson and automatic context, a cold start uses at
most 16,384 tokens across both slots. With less than 12 GiB available after
Talker startup, the initial ceiling is 8,192 tokens. A saved pressure limit
can lower it. The idle headroom check can raise it when the backplane is
resident on the GPU. Split placements keep the current window while listening.
An idle expansion starts with normal acceleration and rechecks the memory budget.
The ceiling survives a restart. Each fresh start measures free memory and
chooses placement again. A pressure retry uses the conservative profile for
that attempt. On Jetson the Talker can stream while some backplane layers
run on the CPU. If PCM arrives slower than playback, the player waits for
the segment to finish or the bounded buffer to fill before starting.
The native Talker maps the original text embedding table and transfers only
the requested rows. Its CUDA graph keeps BF16 matrices in their compute dtype.
The E2 renderer returns FP32 activations to the convolution and vocoder path.
At 4,096 tokens per slot the reply and independent recognition run in parallel.
The initial tool menu stays stable across draft revisions so the server can
reuse the native prompt. A resumed speaker still cancels the pending draft.
Local Phosphor and native Prism use the pinned Silero model to detect speech
on the 20 ms capture clock. Each acoustic model decides when a turn may commit.
The live input ring retains the most recent 30 seconds of continuous input.
Long microphone activity can roll past this limit while a staged draft keeps
its original audio snapshot. A commit only consumes the remaining frames
from that snapshot.
On PipeWire, live capture uses the selected speaker's monitor as the echo
reference when `pw-cli` is available. This includes audio from other applications
and preserves the selected microphone channel. The temporary echo processor
ends with the capture session. PulseAudio installations use the dedicated
Phosphor playback route.
For a USB speaker with repeated output underruns, select it explicitly in
**Audio settings** and enable **Direct ALSA playback for USB speakers**.
This uses the card and device IDs reported for the selected output. The
player feeds the original PCM to ALSA and sends a copy to a private echo
reference when echo cancellation is on. Keep the device available for
exclusive playback. The setting persists across service and package updates.
The journal records the active backend in `voice_output_selected`.
The direct player drains a completed speech segment before waiting for the
next tool result. Its private echo route carries only the harness audio.
The local 9B client uses the same streaming policy on both playback routes.
Once the acoustic turn commits, a complete conversational sentence can play
while the native decoder writes the rest of its answer. The client checks the
sentence against the independent transcript and holds tool acknowledgments
until the full call is validated. Both drivers honor the configured lead.
A first packet without a measured production rate may need another packet.
The player can buffer a longer segment if the renderer falls behind.

When the selected microphone and speaker are on the same six-channel
ReSpeaker array, direct USB playback with echo cancellation also selects
ALSA capture automatically. Phosphor reserves that card while listening.
Desktop applications can use the array again when the listener stops. The
service saves the original card profile in `state/alsa-duplex.json` before
releasing the desktop stream and restores it on exit or recovery. The tray
reads its microphone level from the active capture stream.

This route requires `arecord`, `aplay` and `libspeexdsp.so.1`. It uses
the array's processed microphone when the speaker is quiet. During playback
it filters the four raw microphones against the synchronized sixth channel
to reduce acoustic feedback. Check `voice_input_selected` and
`voice_output_selected` in the service journal for the active backends.
The native 9B turn detector runs three acoustic checks before opening the
microphone. Each cold check has a 90-second request timeout to allow for
loading mapped weights. Live assessments keep the eight-second timeout.
An HTTP failure leaves the turn undecided so the detector can retry at its
next checkpoint. Check `duplex_turn_warmup`, `duplex_turn_policy_ready` and
`listening` in `phosphor logs` to distinguish startup from live capture.
If a USB microphone reconnects with a different PulseAudio profile, Phosphor
can follow a single matching input on that card. It also follows a unique
numeric suffix change on a configured USB speaker. If the route is ambiguous,
select the device in the tray. The configured capture channel must still exist.

Compare both profiles while the microphone, tools, and dreaming are idle:

```bash
phosphor benchmark --iterations 3 --max-tokens 160
phosphor logs
```

The text-only benchmark sends a fixed request without tools, reports elapsed
time to the first output delta and backend-provided token rates (or null if
not supplied), and does not measure voice synthesis.

#### Native Phosphor Prism backend

Prism uses the pinned native PyTorch Qwen4 acoustic server, not llama.cpp. The
client's model selector does not start or reconfigure a remote backend. For an
operator-managed **local Prism backend**, replace the existing native server
invocation with the following command **inside its existing single-CUDA-UUID
broker scope**, using its original native Python environment:

```bash
phosphor prism-backend --python /path/to/prism/venv/bin/python \
  --profile /path/to/existing-native-profile.json \
  --cuda-memory-limit-mib YOUR_EXISTING_LIMIT --performance-profile accelerated
```

Retain all other original native server arguments (port, origin, expression,
timing, progressive speech, etc.). Supply `--python` first if overriding the
installed voice Python. The wrapper uses the installed pinned Prism source;
its native model dependencies and CUDA support must already be installed.
Leave the authenticated client connection and Sophon speech worker unchanged.
The command inherits the installed performance selection unless overridden.

`auto` opts into native SDPA attention. `accelerated` additionally enables the
native single-token expert-dispatch optimization when the original profile
already places expert layers on the host. Neither mode changes expert
placement, model pins, vision/audio towers, connectors, voice, tool routing,
reasoning, token path, allocator limit, or broker scope. The wrapper writes a
private temporary profile beside the original (so relative paths still work),
removes it on exit and retries the original profile if the accelerated server
exits before its structured readiness message. It never retries after a
serving session has started or after an operator stop. Remote Prism servers
must run the wrapper on the backend host, not the microphone client.

The native BF16 checkpoint has a much larger footprint than the quantized
Ornith GGUF. A laptop or AGX Orin may run the client without fitting the native
Prism backend; there is no new native quantized checkpoint or claim that the
full model fits 16 GB VRAM + 32 GB RAM or 32 GB unified memory. The wrapper
does not bypass native CUDA UUID/allocator checks or invent a memory-fit
configuration. These optimizations are candidates for testing on A100 and on
a smaller host only if the original native backend can already load there.

Compare the same model, context, hardware, and runtime revision across modes;
record actual backend token rates where available, first committed speech to
first PCM, interruptions, native tools, audio/camera comprehension, and Talker
playback. Test both original and accelerated paths on the exact devices.
Do not enable these experimental profiles fleet-wide before those checks pass.

On Jetson, native Phosphor 9B uses the accelerated profile by default when the operator has not explicitly selected a profile. It starts automatic context at up to 16,384 total tokens across two inference slots. Sustained headroom allows growth. One slot retains the native speech prompt. The second answers the acoustic floor question and handles auxiliary inference, including memory consolidation. Both slots use the same verified 9B weights. The resident path keeps the backplane loaded while listening. Memory consolidation waits for at least three minutes idle, and native CPU learning requires adequate headroom.

When the model and projector fit on CUDA, the harness uses the original Talker with single-session graphs, warms the selected voice privately and streams approved speech with short playback buffers. The independent CPU recognizer supplies tentative lexical evidence alongside the original acoustic input. The model still selects speech and tools. The initial tool menu uses a compact schema budget and retains typed discovery. A short recording can be sent to the private recorded-input socket in a single datagram with the `PCMF` header, the zero-based last voiced frame as an unsigned little-endian 32-bit integer and up to 131,064 bytes of contiguous PCM16 audio in complete 20 ms frames. The capture loop clocks each frame at the microphone cadence. The timing log records the last voiced frame and full frame count.

The service sizes its context using the available unified memory after the Talker loads. A `gpu-mapped` plan keeps the input embedding file-backed while moving the output matrix, language blocks and projector to CUDA. When the full GPU placement exceeds the budget, Phosphor can offload a subset of language blocks and map the remaining weights and projector from disk. The journal reports the number of offloaded blocks in the placement name. If acceleration cannot start, the CPU backplane can map the verified language, image and audio weights directly from disk. The mapped path keeps all input modalities and may take longer to answer. The Sophon Talker still requires a working CUDA runtime.

Supply explicit settings with `--manual`. For example:

```bash
phosphor --manual --microphone alsa_input.example --speaker alsa_output.example --channels 6
```

`--prepare-only` downloads and checks the runtime without starting its service. `--manual --help` lists supported overrides, including existing weights, CUDA Python, the native server, individual camera devices, and context size. The service uses loopback ports 18213–18215. On a GPU-broker host it requests a lease for just the selected GPU.

The local installer verifies 20 assets, including the nine JSON files in `speech/base/` required by the pinned Talker. An older 11-file inventory omits that directory. Run the current installer again to fill in missing managed files. With `--weights`, populate the complete bundle in the supplied directory before starting the worker.

The updater checks npm and both Hugging Face model repositories during each automatic or manual update. It resolves immutable revisions, downloads changed files, and verifies their published checksums before replacing local files. Voice assets and declared evaluation checkpoints from each repo are cached under `weights/voice-components/Phosphor` and `weights/voice-components/Phosphor-Prism`. Identical files share local storage. A change to the active bundle restarts an active service. Cached checkpoints are available for opt-in evaluation. Previous files are kept under `weights/.previous`. The standard `weights` directory stays managed when explicitly named. A custom `--weights` directory is managed by the operator.

A local managed Prism backend may register its user-systemd service in `state/managed-prism-backend.json` under the harness runtime directory, using `{"service":"phosphor-prism-backend.service"}`. Point its speech engine at the verified `weights/voice-components/Phosphor-Prism/speech` directory. The backend can verify the current inventory before loading with `python scripts/fetch_phosphor.py WEIGHTS --verify-prism-speech`. Starting listening with Prism selected starts the registered backend. Pausing or stopping listening requests its normal systemd stop so its workers can release their managed GPU reservations. Installation disables independent boot activation of the registered backend; resuming listening starts it again, and the client reconnects as the model becomes ready. The updater restarts an active registered service when its Prism speech components change. Remote Prism servers manage their own deployment.

### Experimental native duplex grafts

The managed updater checks the model manifests for a duplex descriptor. It stages the 9B projector and the Prism connector, configuration, attention adapter and profile at their immutable Hub revisions. It verifies the bytes and keeps a previous copy before replacement. Managed Phosphor uses the active 9B Thinker for both the acoustic floor question and the response. It uses two inference slots, private streaming and a 200 ms default playback buffer. The two slots share the context budget. Existing playback preferences take precedence.

The managed Prism backend checks the local model index, tokenizer, encoder and donor pins before applying the paired adapter and connector. Its local profile supplies the hardware placement, service addresses and credentials. The optional `PHOSPHOR_PRISM_RESIDENT=1` setting requires a 66,000 MiB decoder allowance, compatible kernels and sufficient additional memory for speech. Other installations retain their configured placement. Jetson installations cache the Prism graft for transfer to a compatible backend.

The [grafting guide](https://github.com/robit-man/fine_tuning_suite/blob/b6f791883cd6baa0681d55bb6d5497abd5340e19/experiments/phosphor-prism/DUPLEX_GRAFT_GUIDE.md) records the replay path, timing and open gates. Check the active voice service, model startup log and verified component hashes after updating. A running timer indicates scheduled update checks. The one-shot update service normally returns to inactive after success.

### Expressive voice delivery

When the active bundle includes `speech/affect-controls.json`, the language model may choose an optional reply-leading marker such as `[affect=joy:light]` based on conversational context and the speaker's request. The grades are `light` and `strong`. Supported styles are anger, breath, cadence, fear, intimate, joy, laugh, relief, restraint, sadness, sigh, sly, speech_laugh, suggestive, sultry, surprise, teasing and whisper. The runtime strips this marker from spoken text and applies learned acoustic controls during native PCM generation. Native inline vocal events and emphasis still work. Neutral speech uses the original delivery path. A conversational turn with confirmed or uncertain addressee evidence can use a typed speech-or-tools decision and a separate enumerated delivery field. When the runtime offers conversation disposition controls, the model may also select silence for unrelated speech or requested repetition, subject to the existing conversation checks. When actual work is necessary, the model can select the native tool menu, and an acknowledgment alone does not establish completion. Malformed public speech is reported independently of native tool validation and can be regenerated with the same typed delivery contract. Spoken intent assessment listens to the original utterance alongside the recognition hypothesis. It retains a separately identified acoustic interpretation when there is a material ambiguity, and carries that evidence into response generation and review. The model can ask the caller to clarify unclear words while continuing independently clear work. Quiet recognized PCM receives bounded gain and DC correction with headroom preserved; healthy input stays byte-identical. The installer prepares a pinned CPU Faster Whisper reference when supported. When independent transcript hypotheses differ, the local model can resolve the meaning or generate a focused clarification before acting on ambiguous device work. The native acoustic bridge stays active. On supported Ornith sessions, a fresh camera frame is attached directly to the next native generation, avoiding a separate vision-description request. The memory activity tool reports actual pending and completed consolidation, source-backed annotations, power policy and errors.

The published profile and active E2 checkpoint were tested on 37 explicit style-and-grade cases through the native Talker. Both ASR engines retained every word, including the endings, and no clip exceeded full scale. This fixed-sentence test supports the synthesis interface. Broader perceptual and spontaneous contextual selection qualification remains ongoing.

## Capabilities

The pinned adapter exposes 47 tools in 20 families. The harness adds headlines, live Wi-Fi and Bluetooth scans, and regex compilation. The model starts with shell execution when the adapter enables it, along with clock, approximate current location, system information, arithmetic, web access, and typed tool discovery. For local work the model can compose installed commands, use their output and exit status, and switch to desktop or device tools when useful. Discovery makes the adapter's catalog available by family and retains each selected family's exact schemas throughout the turn. The catalog includes session memory, shell execution, dedicated terminal sessions, workspace files, web, documents, notes and tasks, MCP, file delivery, browser, desktop, camera, and peripheral tools.

The harness preserves typed argument validation, native tool-result messages, and tool execution after the microphone turn commits. The tool server executes under the service user account, listens on loopback, and stores its bearer token in a private file.

Both profiles accept microphone audio. Ornith also accepts an operator-selected JPEG or PNG alongside the spoken request. Ask Phosphor to look to capture a still from the locally available cameras and inspect it with the visual projector. The camera stays idle during unrelated turns. Device discovery can list serial, USB, Bluetooth, and network hardware and pass exact device identifiers into the device tools. Desktop tools, configured connectors, archives, and background workers use the services available in the current session.

Ornith loads workflow guidance when a committed turn invokes or discovers relevant device or browser tools. Current progress comes from receipt statuses tied to the model's native call IDs. Later rounds see those outcomes alongside the observed device addresses or page state. Bluetooth name filters apply to the fresh advertising results before compaction and report how many devices matched. Browse and device steps remain ordinary tool calls and follow the voice turn's cancellation rules.

A tool result longer than 12,000 characters stays readable. The model sees its head and tail, with a page's address, title, text and elements placed first, and the complete result is saved under `state/tool-outputs/` with its path in the result, so the model can read the rest with the shell or workspace tools. Browser navigation runs as the model asks and the model sees what the page actually returned. Links written relative to the page, such as `/robotaxi`, count as observed on that page.

### Computer use

When a graphical session is reachable, the model has a `computer` tool that works the screen the way a person does. It can take screenshots, move, click, double-click, right-click and drag the pointer, type text, press keys such as `ctrl+l`, `Page_Down` or `alt+Left`, scroll and wait. Each action returns a fresh screenshot, and the model sees the newest one as an image. Ornith receives it through its visual projector, and Prism through Qwen4's own image tower inside the tool result. Earlier screenshots stay in context as short text receipts, so long tasks can continue turn after turn without the context filling with images. Coordinates are pixels of the latest screenshot, which is at most 1280 pixels on its longest side.

Three actions make navigation fast and precise:

- `find_text` reads the screen with Tesseract OCR and returns the click point of every visible match, such as a heading, link or button. On a 1440 by 2500 desktop it answers in under two seconds.
- `grid` splits the screen into numbered cells, 3 by 3 or quadrants, and returns the chosen cell enlarged. The model can zoom again with a longer cell path and then click that path, so a small target takes a few steps.
- `steps` chains several actions into one call with one screenshot at the end, such as focusing the address bar, typing a URL, pressing Return and waiting.

On X11, capture uses `scrot` or ImageMagick. On Wayland, it uses the GNOME compositor's PipeWire stream, Spectacle on Plasma, or `grim` where the compositor supports it. Missing capture support and black frames return a tool error. Phosphor keeps its newest 40 screenshots under `state/screenshots/`.

Input uses `xdotool` on X11 and the compositor input service on GNOME Wayland. GNOME may show a sharing indicator while the local desktop input session is active. The harness closes that session after 30 seconds of inactivity. Other Wayland desktops can use `ydotool` 1.0+ with an authorized `ydotoold` instance. Set `YDOTOOL_SOCKET` to select its socket explicitly. `ydotool` uses relative motion for absolute clicks, so precise pointing requires an appropriate pointer acceleration profile. Set `PHOSPHOR_COMPUTER_DISPLAY` to target a specific X display, such as Xvfb.

Use `computer` for clicks, Tab focus, F1–F12, and shortcuts such as `Ctrl+L` and `Shift+Tab`. Install `tesseract-ocr` to use `find_text` and `click_text`. `read_focused_text` and `select_text` use AT-SPI to inspect and select text in an accessible editor or field. `open_file` sends a known absolute file path to the desktop’s default application. Confirm playback or other intended effects in the application. The `diagnostics` action shows recent failures with the backend, failed action, completed actions, and a recovery hint. Its bounded local history excludes typed text, file paths and screenshots.

The `desktop_controls` tool reads album, artist, playback, and shuffle state and can control playback and shuffle through MPRIS. `audio_info` reads a local file's format and duration. `audio_play` plays a short file once on the current speaker at unity stream gain and waits for playback to complete. X11 and XWayland window actions use EWMH and verify focus, placement, and graceful close requests. `window_status` also reports active GNOME tiling bindings when available. `capabilities` lists the system controls it can see, including keyboard backlights exposed through UPower or the Linux LED subsystem. Display brightness uses GNOME or `brightnessctl`, and output volume uses `wpctl` or `pactl`. The corresponding `XF86` keys use those same controls. Physical Fn-layer behavior depends on the keyboard firmware.

`media_open_link` opens a catalog link supplied in the current request or found by a search tool. It uses a compatible native URI scheme reported by the desktop player. The model checks the opened item and playback in subsequent actions.

`workspace_file` supports verified byte-for-byte copies and SHA-256 checksums when the shell executor is available. An exact existing destination can be reused.

### Learned browser skills

Phosphor can learn a procedure for following a named link on the current Chrome page. A demonstration must inspect the page, click a link observed in that inspection, and reach the stated same-site destination. Phosphor takes a second browser snapshot to verify the destination independently. Two settled turns with distinct source and destination pages activate the procedure as a native tool. Later turns can use it with one model tool call.

The owner-local skill store keeps fingerprints of the verified pages and records replay outcomes. A missing or ambiguous link stops the procedure before clicking. An attempted click whose destination cannot be verified retires the procedure. Fresh verified demonstrations can activate it again. Use `phosphor skills` to inspect its status, supporting evidence, and replay counters.

## Prepare the shared runtime

The source and weight pins are in [sources.lock.json](sources.lock.json). Install PyTorch for the target CUDA platform and keep the adapter tool environment separate from the model environment. On Orin, use the build selected for your JetPack release. The installer keeps PyTorch pinned, ignores packages in `~/.local` and installs the requirements of the voice environment's own packages inside it.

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
  --state runtime/state --workspace runtime/state/workspace --camera
```

In a CUDA-enabled model environment, install this repository and the inference dependencies. The evaluated Orin package versions are in [requirements-orin-voice.txt](requirements-orin-voice.txt). Install the original Sophon engine dependencies in the Talker environment. The microphone runner uses PulseAudio-compatible `parec` and `pacat`, NumPy, SciPy, SoundFile, ONNX Runtime, Transformers, and the Fine-Tuning Suite acoustic loader. The Orin deployment exercised Transformers 4.57.6 and NVIDIA PyTorch 2.4.0a0 for the 4B model. The Talker may need its own Transformers and torchaudio environment.

## Run Ornith 1.5 9B with Sophon speech

Ornith uses the published Q4_K_M language weights and combined BF16 projector. The same loaded 9B model first transcribes committed audio with the trained projector, then responds to the transcript or emits native structured calls. Only visible assistant text reaches the original Sophon Talker. The 9B profile inherits the same tool catalog and six-turn history.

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

In a separate terminal and the Talker environment, start the original speech worker. Add `--orin` on Jetson Orin. Where Triton is not installed, as with NVIDIA's JetPack PyTorch, the launcher selects the Talker's PyTorch quantization path and refuses only the optional FP8 mode. To use a compatible private voice profile, supply a separate speech layout containing that profile under `voices/`.

```bash
python -m sophon_harness.talker \
  --source runtime/sources/sophon_realtime \
  --speech-weights runtime/weights/sophon_speech
```

Start the microphone client using [ornith-profile.example.json](ornith-profile.example.json). Choose the channel count for your hardware. The Egg's ReSpeaker uses channel 0 of a six-channel input.

```bash
sophon-harness --token-file runtime/state/portal.token \
  voice --suite runtime/sources/fine_tuning_suite --profile ornith-profile.example.json \
  --ornith-url http://127.0.0.1:18215 \
  --vad runtime/sources/sophon_realtime/e2e/config/silero_vad.onnx --channels 6
```

## Run the native Qwen 4B profile

The tested Qwen 4B acoustic bundle is `qwen4b-sophon-native-midpoint-cac37de`, supplied by the operator. It contains the Qwen3 weights, Omni donor projector, and trained connector. Start the original Talker as above and copy [profile.example.json](profile.example.json) beside the local acoustic bundle. Set the paths in your copy.

```bash
sophon-harness --token-file runtime/state/portal.token \
  voice --suite runtime/sources/fine_tuning_suite --profile /path/to/profile.json \
  --vad runtime/sources/sophon_realtime/e2e/config/silero_vad.onnx \
  --memory-mib 16384 --orin --channels 6
```

Speak into the microphone and pause for a response. Capture rearms after a short quiet interval following playback to reject the speaker's tail. Add `--probe /path/to/input.wav --probe-only` for an offline audio replay. Repeat `--probe` with `--probe-history` to replay a multi-turn conversation.

The 9B profile accepts `"duplex": true` or `--duplex` for spoken interruptions. The microphone remains open through generation and playback. The harness uses a private PulseAudio echo-cancelled source and sink and keeps the configured system defaults. For multichannel microphones, the harness selects the configured zero-based `--channel` from the physical channel map before echo cancellation, with remixing disabled. Use `--echo-cancelled-input` when an external echo canceller or isolated audio route already supplies the input.

Automatic capture prefers a connected ReSpeaker and checks the actual PulseAudio stream route. The harness reconnects when the device disappears and rebinds a diverted capture stream. Use `--source` to select a specific device. Duplex playback starts with 900 ms of PCM or a complete shorter segment by default. Jetson uses the single-session Talker KV graph and measures the rate of arriving PCM. It builds a longer lead when synthesis falls behind, up to a minute of queued audio, and plays the original PCM at 24 kHz. The pressure recovery path uses the eager decoder. Set `playback_prebuffer_ms` to tune the minimum or zero for immediate streaming. An interruption clears queued speech.

Duplex mode uses the pinned acoustic session's draft and commit controls. Speech that resumes before commit revises the draft with the retained audio. A barge-in cancels the active response, clears queued playback, and captures the new speech. An early interruption can merge the utterances before any tool starts. Tools and audible output wait for the committed turn. This profile uses Silero speech boundaries with the current backplane. The original speech model's learned turn and backchannel classification requires separate qualification.

Set `"episodic_memory": true` in the duplex profile and run the local tool portal with `--episodic-memory`. Use `--episodic-memory-root` to point at the existing adapter's private owner store. The portal retains committed transcripts, spoken replies, and tool receipt summaries through the adapter's episode recorder. Natural recall requests search that store. An optional `--episodic-embeddings-cpu` mode uses the configured local Ollama embedding model on CPU for semantic retrieval.

With duplex enabled, ask the model to enable or disable spoken reasoning. The model calls `speak-thinking` to save the setting across restarts. When enabled, the harness sends plain text from the local model's structured reasoning stream to the same Talker and configured voice. Reasoning plays at normal pitch and tempo, with gain reduced by 12 dB. Set `reasoning_prebuffer_ms` to tune the 1,200 ms startup and recovery buffer. Spoken reasoning is off by default. A ready reply or spoken interruption cancels its Talker session and discards queued audio. Final replies use the configured normal voice and rate.

The Prism route uses the backend reasoning setting when its installed acoustic client predates per-turn reasoning controls. Clients supporting per-turn controls receive the selected setting at each speech stop. The managed voice server uses a compact initial tool catalog and exposes additional typed capabilities through discovery. A camera capability is advertised only when the local portal and current native backplane can use it. Wireless playback prepares the selected Bluetooth transport with silence during committed inference before the untouched speech PCM arrives.

A locally managed Prism backend and tool portal can identify their user units in `state/managed-prism-backend.json` with `service`, `portal_service` and `runtime_managed: true`. Launch them from the installed `current` release and its pinned source directory so package updates refresh the actual running services.

A managed Prism server can optionally receive CPU recognition evidence for the same original acoustic input. Set `PHOSPHOR_PRISM_REFERENCE_MODEL` to an installed faster-whisper model directory and, if needed, set `PHOSPHOR_PRISM_REFERENCE_PYTHON` to the Python interpreter that has faster-whisper installed. The native audio projection remains available to the model. Recognition failures fall back to the native acoustic path.

Set `"log_voice_diagnostics": true` in a duplex profile to log the committed transcript, acoustic observation, tool names sent to the model, tool-choice mode, and final reply text. The events carry a shared generation number. The diagnostic events exclude terminal password turns and live reasoning text.

For deployed-service acceptance runs, `"live_validation_audio": true` enables a local PCM socket under a private temporary directory. Feed 16 kHz mono PCM to the endpoint and frame size in the `voice_validation_ready` event. The running service handles each fixture through its regular acoustic bridge, model, tools, and speaker. Record a physical microphone check separately. Leave the setting off for normal use.

With the 9B profile, add `--image /path/to/image.png` to attach the current contents of a JPEG or PNG file at commit. The vision projector receives the image pixels alongside the transcribed request. The backplane carries the resulting visual evidence through that turn's structured tool calls. Keep the image at or below 8 MiB.

## Inspect and use tools

```bash
sophon-harness --token-file runtime/state/portal.token tools
```

For work in a specific browser or an existing desktop window, Phosphor can find the installed application, open a known address in that application, and inspect the actual window before and after input. The `computer` tool can bind input to the foreground application reported by Linux accessibility and to a window ID where the display server provides one. General web tasks can use a managed Chromium tab with an isolated profile.

The tool server can enable local cameras with `--camera`. The automatic setup enables on-demand camera capture. Automatic camera recognition during speech requires the separate opt-in under **Memory and dreaming** in the tray. Use `--manual --no-camera` to disable capture, or specify each permitted `--camera-device`. Exact tools receive permissions from the current OS account and session. If a dedicated terminal is at an echo-disabled password prompt, the harness can request the credential aloud. Say “password is” followed by the credential, spell its characters, or say cancel. Spoken recognition can mishear characters. Use the original terminal when exact entry is required.

Use `attach /path/to/document.pdf` with the same CLI options to index an operator-selected document in the current voice session. Attach an audio or video file the same way to use the adapter's media inspection tools. These tools report observed media metadata. Native image input uses `voice --image`.

When Chromium and the lookup provider are available, the location tool estimates the system's city, region, country, and time zone. It reports approximate precision and excludes the IP address from its output. Use `location --file /path/to/location.json` with the same CLI options to provide a session override with a city, region, and country. Use `location --clear` to remove the override. The tool reports unavailable when neither source provides a result.

Tool failures retain the executor's reason, exit code, or approved alternatives. The model can correct invalid arguments or choose an indicated capability. A transient read can repeat the exact request once. A failed shell verification can be repeated once per verified file change. When the request explicitly calls for a recheck, the harness offers the exact verifier as the next native call. An explicit request for the shell's `stdin` field makes that field required. A redundant leading literal `printf` is removed when it supplies the same input. A rejected schema is repaired before dispatch.

For literal file replacements with a stated count, the harness preserves that precondition and constrains an authorized retry to the count reported by the executor. Regex requests can read a positive fixture through `regex_example` and use `regex_build` to assemble a Python pattern. For consistent `key=value` records, `regex_infer_fields` can infer the pattern from positive fixtures and capture declarations in the workspace specification. The model chooses the destination and the workspace tool saves the exact compiled pattern. The shell runs the requested validator.

Explicit requests naming registered tools expose those schemas for the current turn. A clear request to use a single supported read-only tool requires a native call with validated arguments. When that tool returns a capability error, the harness presents its suggested alternatives and typed discovery for the remainder of the recovery.

Direct requests for today's date use the local clock tool and speak the calendar date from its receipt.

For English audio turns, the 9B backplane can extract an ordered list of visible links and a local clock reading from the request before it acts. The browser portion uses the learned link tool when it is available. A verified intermediate link leaves later links pending, and a browser result cannot satisfy a clock request. The model emits the native calls and the harness checks them against the pending work. The reply uses the verified title and clock fields. A missing label can trigger one repair using labels Chrome observed and the user named. When the label remains ambiguous, the harness asks for clarification using the observed choices. Other requests continue through the regular tool loop.

On Jetson, Phosphor reads the GGUF layout before warming the Talker. The planner charges attention KV by token and recurrent state by sequence. The single inference slot keeps its active KV, limits recurrent checkpoints to four and disables the separate host prompt cache. Phosphor checks live Linux `MemAvailable` against remaining service and parent cgroup limits after warmup, before each load, at backplane readiness, when listening starts and at speech onset. Swap stays outside the RAM budget. If a GPU placement exceeds the budget, Phosphor can use CPU memory mapping with the same text and vision models. On discrete GPUs it checks host RAM and free VRAM separately and can place KV in host memory. `--manual --context TOKENS` requests a fixed window subject to these checks.

The user service journal records `system_memory` events with the required budget, live headroom, cgroup usage and swap availability. The service samples shared memory every 250 ms and records the lowest observed headroom during each turn. Speech that resumes during a turn shares its original reservation. The service tracks separate peaks for a resident model and a model waking from idle sleep. This measures the whole machine, including other activity. Automatic context growth requires a completed turn, sustained idle headroom for the largest observed draw and room for the additional KV. The pressure guard releases workers immediately at critical pressure and allows brief dips below the operating reserve. Recovery retries after 30 to 120 seconds and lowers the last attempted automatic context by one tier. The installer also limits CUDA build concurrency to available host and cgroup memory.

For short fitted contexts, the harness budgets the complete prompt and native tool definitions together. On text-only turns it can consult the actual server template and tokenizer. When the definitions are too large, it exposes a context-sized menu while retaining `tool_search` and the general Bash interface where they fit. Tool discovery reveals the original typed schemas in subsequent turns. This avoids overwhelming the window while allowing the model to choose the next action.

Completed tool calls and receipts are stored in content-addressed local archives. An accompanying context graph records call order, observed reuse of structured values, parent checkpoints and exact receipt references. Active context favors verified effects, reused observations, failures and recent results; the model can retrieve the full archived evidence using its tools. This follows the separation between persistent execution memory and bounded live context explored in [ContextRender](https://arxiv.org/abs/2609.37743), [GAM](https://arxiv.org/abs/2604.12285) and [AgeMem](https://arxiv.org/abs/2601.01885). The lightweight local graph retains observable tool evidence and has not been benchmarked as a full implementation of those research systems.

The voice profile accepts `tool_timeout_s` for longer calls. A transport timeout may leave the outcome unknown, so verify command effects before requesting another execution.

The harness uses the running server’s actual context size to compact long conversations before they fill the window, and retries when the server reports context pressure. It preserves the system prompt, original operator request, recent native calls and matching receipts. Earlier completed tool rounds are checkpointed into private, readable JSON archives with a bounded factual progress summary. The model can inspect the full receipts through its tools and continue the same task.

The 9B profile can set `transcription_url` to a loopback `/v1/audio/transcriptions` endpoint for ordinary user utterances. The bundled worker accepts a local Faster Whisper model path and requires an explicit device and compute type. This profile uses the selected worker's transcript for language and tool routing. The native acoustic bridge handles spoken terminal credentials.

```bash
python scripts/run_transcription_worker.py --weights /path/to/local/whisper-checkpoint \
  --device cpu --compute-type int8
```

## Verification on Jetson AGX Orin

- Ornith 9B answered six of seven recorded conversation turns correctly. It called the clock and calculator, returned 56 for eight times seven, and repeated a phrase only when asked to do so in this replay. It gave a wrong answer to the cow question. The earlier 4B replay answered two of the seven correctly and used a generation-only harness.
- The separate spoken news replay called the headlines tool and produced a spoken answer. The documents replay discovered the typed search tool and reported the empty result. These tests exercised four paths through the 48-schema catalog. Other tools may require their own service setup and validation.
- First non-silent PCM for the seven 9B replays ranged from 5.561 to 8.627 seconds after turn commit, with a median of 5.789 seconds. The live device uses the ReSpeaker microphone and its configured speaker output with the operator's existing voice profile.
- The 9B results above use the turn-based capture path. The runtime sends the transcript through the backplane's native chat template. Duplex evaluation measures spoken interruption and draft revision separately.

## Source and attribution

The tool API and catalog come from Qwen Omni Adapters. The committed-turn runtime and the Ornith audio bridge come from Fine-Tuning Suite. [Ornith 1.5 9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) is MIT-licensed. Its [published GGUF artifacts](https://huggingface.co/cudabenchmarktest/Ornith-1.5-9B-Omni-Audio-Bridge-GGUF) include Apache-2.0 components from Qwen3-Omni. The Talker, decoder, and vocoder come from [Sophon Realtime 4B E2E](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-E2E) under Apache-2.0. Operator checkpoints, cloned voice profiles, credentials, and recorded conversations live outside this repository.

### Live resource discovery

The authenticated local tool portal reports passive host inventory before each
voice turn. The runtime uses that inventory to select device tool schemas,
action enums and typed discovery results. Camera candidates are checked through
OS metadata. Camera capture occurs on request or when automatic camera recognition
is enabled. Device classes,
audio endpoints, desktop controls, connectivity and sensor availability are
observed again on the next turn, so hot-plugged hardware does not require a model
restart. The same authenticated inventory names the actual shell starting directory
and workspace base so the model can resolve relative paths immediately. Bash and
the general inventory interface remain available for further inspection. Model-native tool receipts continue to be the authority for whether
an operation succeeded.

Retained acoustic conversation history keeps the original projected caller audio
with its separately labeled recognition hypothesis. Native tool feedback reports
repeated unchanged observations without choosing a tool for the model. An
unfinished draft that repeats a sustained token pattern is discarded before
any public speech or tool dispatch.

The resident backbone makes a small native intent assessment using the current
recognition hypothesis and recent conversation. Both native paths confirm a proposed
suppression against the actual audio when recognition is uncertain.
It can remain silent for
unrelated room dialogue, recognize a request to render supplied words, or
participate normally. The actual audio and device tool catalog remain available
to the main native generation. Silence is an explicit completed turn without
PCM or device actions and is excluded from main conversation history. A small
session-local record of recent unaddressed speech helps the intent model
recognize an ongoing side conversation, and is discarded when a new addressed
turn begins. The native assessment distinguishes the addressee from the
requested action or wording. New actions after an unresolved side conversation
need a genuine invitation to participate. A natural follow-up can retain the most recent interrupted request; successive unfinished drafts
without observed tool results do not accumulate as caller-only turns. PulseAudio remapping and echo-cancellation routes carry their creator's
process identity, birth time and route identifier. The next connection reclaims
abandoned owned routes, in dependency order, while preserving routes owned by
live processes and unrelated audio modules.

Live speech refreshes its synthesis idle deadline when PCM arrives and excludes
consumer backpressure from the synthesis clock. This uses the pinned speech
engine's existing streaming controls, preserving frame validation and
cancellation semantics. A failed utterance logs the actual speech error category,
message, and received/submitted PCM bytes. Its retained history marks the earlier
turn as interrupted or failed and leaves the speaker's newest request in charge.

Unpublished copied or accumulated drafts receive a separate native semantic
review of the actual caller intent and proposed words. A genuinely requested
reading, quotation, repetition, or repeated factual answer can pass this review.
An unrelated utterance can end silently. Otherwise the model retries with its
original audio and tool evidence, and a persistently copied draft is rejected
before speech or external action. These controls apply to the native acoustic
and Ornith paths. In recorded-input qualification, fixture PCM and silence
drive the real capture clock; physical microphone speech cannot accidentally
mix with frozen input. Local recorded-input validation leaves the persistent
owner episode store untouched by default. For an explicitly authorized learning
qualification, `live_validation_record_memory` enables actual episode recording
with recorded-input provenance. Successful shell actions retain bounded executable
and option shapes, observed mutation/verification receipts and reusable process
evidence; raw command operands and stream contents stay out of these added
receipts. The normal microphone path is restored after testing.

In the tray's **Personality…** dialog, the top slider sets interpersonal
demeanor, from Evil through Neurotic, Sardonic, Sly, Neutral, Kind, and
Helpful to Loving. The lower slider controls emotional mood, from Distraught
through Depressive, Melancholic, Neutral, Excited, Teasing, and Sultry to
Horny. The two settings can be mixed independently.
The mean, dry, terse, cruel, sultry and expressive traits and additional
personality direction are also editable. Both sliders feed the prompt
refreshed at each native turn on local Phosphor and managed Prism. The model
uses those preferences for its wording and selection of supported native
affect cues. An explicit request about delivery takes precedence.

In live task conversations, a native assistant round may contain short public
speech alongside its own tool calls. The runtime dispatches the calls while the
selected Talker renders the public words. Finished progress segments release
the playback buffer while the tools continue. The model sees elapsed time and
actual tool receipt counts since its previous public speech, so it can choose
when a meaningful update is appropriate. The optional `conversation_update`
native function exposes the same public speech channel to a tool-oriented model,
including before it has chosen its next device action. The native admission decision can also
include an optional public acknowledgment for an addressed task, rendered after the input commit
and before the main task decoding starts. The model chooses its words and whether they are warranted.
The runtime keeps the latest acoustic
recognition hypothesis alongside the original audio and reviews copied or
unchanged failed-call drafts against the current task. Duplicate historical
failure receipts are compacted without removing verified successful effects.

The default conversational prompt asks every personality to end thoughts naturally,
with specific follow-ups where appropriate, and avoid stock customer-service sign-offs.

The live harness has no aggregate utterance duration cap. The pinned speech
engine chains successive native generation sessions within one PCM stream. Its
text router adds a word-boundary fence to unusually long unpunctuated sentences
when a native generation session needs a new context. Existing standalone
synthesis callers retain their default duration setting. The live playback
path preserves original PCM frames, progress-aware idle timing, and cancellation.
