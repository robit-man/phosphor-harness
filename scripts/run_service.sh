#!/usr/bin/env bash
set -euo pipefail
umask 077

source "$1"
root=${1%/*}
export PYTHONPATH="$code:$sources/neural_commits/src:$sources/neural_commits_bridge/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
mapfile -t user_preferences < <("$voice_python" -m sophon_harness.preferences "$root" "$profile")
(( ${#user_preferences[@]} == 5 )) || exit 1
read -r resource_mode reserve_mib cpu_threads cache_mib microbatch <<< "${user_preferences[4]}"
export PHOSPHOR_RESERVE_MIB="$reserve_mib" PHOSPHOR_MICROBATCH="$microbatch"
[[ ${user_preferences[0]} == - ]] || microphone=${user_preferences[0]}
[[ ${user_preferences[1]} == - ]] || speaker=${user_preferences[1]}
if [[ ${user_preferences[2]} != - && -n ${user_preferences[2]} ]]; then gpu=${user_preferences[2]}; fi
memory_args=()
if [[ ${user_preferences[3]} == yes ]]; then memory_args=(--episodic-memory --dreaming-root "$root"); fi
unlink "$state/voice-activity.json" 2>/dev/null || :
unlink "$state/dreaming.active" 2>/dev/null || :
selected=$("$voice_python" -m sophon_harness.control selected "$root")
export PHOSPHOR_DUPLEX_UPSTREAM="$sources/sophon_realtime/finetune"
if [[ "$weights" == "$root/weights" && -f "$weights/.hub-components.json" ]]; then
    graft=$("$tools_python" "$code/scripts/fetch_phosphor.py" "$weights" --native-graft "$selected")
    if [[ "$graft" == native ]]; then
        export PHOSPHOR_TEST_MODEL_FLOOR="$selected" PHOSPHOR_NATIVE_DUPLEX_TIMING=1
        if [[ "$selected" == phosphor ]]; then
            export PHOSPHOR_SPECULATIVE_AUDIO_RESPONSE=native PHOSPHOR_SPECULATIVE_REPLY_ADMISSION=stream-private-evidence
            export PHOSPHOR_TEST_THINKER_SLOTS=2
            speech_models=$("$tools_python" "$code/scripts/fetch_phosphor.py" "$weights" --public-speech phosphor)
            if [[ -n "$speech_models" ]]; then
                export PHOSPHOR_ADDRESSEE_MODEL_DIR="$speech_models/address"
                export PHOSPHOR_ADDRESSEE_CHECK_DIR="$speech_models/check"
                export PHOSPHOR_ADDRESSEE_DELIVERY_DIR="$speech_models/delivery"
                export PHOSPHOR_QUOTATION_MODEL_DIR="$speech_models/quotation"
            fi
        fi
        printf 'Phosphor native duplex graft active for %s\n' "$selected"
    fi
fi
if [[ "$selected" == prism ]]; then
    export PHOSPHOR_DUPLEX_COMPONENT="$weights/voice-components/Phosphor-Prism/speech/duplex-turn"
    "$voice_python" -m sophon_harness.control start-managed-prism "$root"
    if [[ ${PHOSPHOR_TEST_MODEL_FLOOR:-} == prism ]]; then
        export PYTHONPATH="$sources/fine_tuning_suite:$PYTHONPATH"
    else
        export PYTHONPATH="$sources/prism_client:$PYTHONPATH"
    fi
    exec "$voice_python" -m sophon_harness.prism --root "$root" \
        --vad "$sources/sophon_realtime/e2e/config/silero_vad.onnx" \
        --ready "$state/voice.ready" --source "$microphone" --sink "$speaker"
fi
export PHOSPHOR_DUPLEX_COMPONENT="$weights/voice-components/Phosphor/speech/duplex-turn"
printf 'Phosphor resources: %s, reserve %s MiB, CPU threads %s, host cache %s MiB, GPU microbatch %s\n' \
    "$resource_mode" "$reserve_mib" "$cpu_threads" "$cache_mib" "$microbatch"
resource_args=(--threads "$cpu_threads" --threads-batch "$cpu_threads")
memory_tool="$(dirname "$0")/context_size.py"
performance_tool="$(dirname "$0")/performance_profile.py"
# Older installations lack the new setting. Retain their qualified launch
# behavior; a pressure recovery also returns to the conservative profile.
requested_performance=${performance_profile:-balanced}
effective_performance=$requested_performance
if [[ ${PHOSPHOR_MEMORY_RECOVERY:-0} == 1 ]]; then
    effective_performance=balanced
fi
if [[ ${PHOSPHOR_MEMORY_RECOVERY:-0} == 1 && "$use_broker" == yes && ${2:-} != --scoped ]]; then
    "$voice_python" "$memory_tool" --host-preflight
fi
if [[ ${2:-} != --scoped ]]; then
    if [[ "$use_broker" == yes ]]; then
        docker gpu discover
        scope_args=()
        if [[ ${PHOSPHOR_TEST_MODEL_FLOOR:-} == phosphor && -n ${PHOSPHOR_VRAM_MIB:-} ]]; then
            scope_args=(--vram-mib "$PHOSPHOR_VRAM_MIB")
        fi
        exec docker gpu run --owner "phosphor-$(id -un)" --justification "Phosphor voice service" \
            "${scope_args[@]}" \
            --gpu "$gpu" --ready-command 'curl -fsS http://127.0.0.1:18215/health >/dev/null && curl -fsS http://127.0.0.1:18213/health >/dev/null' \
            -- bash "$0" "$1" --scoped
    fi
    export CUDA_VISIBLE_DEVICES="$gpu"
fi

pids=()
stop_workers() {
    local pid deadline=$((SECONDS + 5))
    for pid in "$@"; do kill -TERM "$pid" 2>/dev/null || :; done
    for pid in "$@"; do
        while kill -0 "$pid" 2>/dev/null; do
            if (( SECONDS >= deadline )); then
                printf 'Phosphor worker %s did not stop after SIGTERM; forcing shutdown.\n' "$pid" >&2
                kill -KILL "$pid" 2>/dev/null || :
                break
            fi
            sleep 0.1
        done
        wait "$pid" 2>/dev/null || :
    done
}
cleanup() {
    unlink "$state/voice.ready" 2>/dev/null || :
    stop_workers "${pids[@]}"
}
trap cleanup EXIT
trap 'exit 0' TERM INT HUP
stop_for_memory() {
    for pid in "${pids[@]}"; do kill -KILL "$pid" 2>/dev/null || :; done
    exit 75
}
trap stop_for_memory USR1
trap 'exit 76' USR2

unlink "$state/voice.ready" 2>/dev/null || :
start() {
    "$@" &
    pids+=("$!")
}
loading_progress_kib() {
    local progress
    progress=$(awk '/^rchar:/ {read_kib=$2/1024} /^VmRSS:/ {resident=$2} END {printf "%d\n", read_kib+resident}' \
        "/proc/$1/io" "/proc/$1/status" 2>/dev/null) || progress=0
    printf '%s\n' "$progress"
}
ready() {
    local url=$1 pid=$2 expected=${3:-200} seconds=${4:-360}
    local maximum=${5:-$seconds} deadline=$((SECONDS + seconds))
    local limit=$((SECONDS + maximum)) progress=0 sample
    if ((maximum > seconds)); then progress=$(loading_progress_kib "$pid"); fi
    while ((SECONDS < deadline)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            printf 'Phosphor worker exited before readiness at %s\n' "$url" >&2
            return 1
        fi
        if [[ $(curl --max-time 2 -s -o /dev/null -w '%{http_code}' "$url") == "$expected" ]]; then return 0; fi
        if ((maximum > seconds)); then
            sample=$(loading_progress_kib "$pid")
            if ((sample >= progress + 8192)); then
                progress=$sample
                deadline=$((SECONDS + seconds))
                if ((deadline > limit)); then deadline=$limit; fi
            fi
        fi
        sleep 1
    done
    printf 'Phosphor worker exceeded its readiness budget at %s\n' "$url" >&2
    return 2
}

"$voice_python" - <<'PY'
import socket
from contextlib import ExitStack
with ExitStack() as stack:
    for port in (18213, 18214, 18215):
        probe = stack.enter_context(socket.socket())
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise SystemExit(f"Phosphor needs free loopback port {port}: {error}")
PY
mkdir -p "$state/workspace"
guard_args=()
unified_flags=()
model=$weights/backplane/model-q4_k_m.gguf
projector=$weights/backplane/mmproj-bf16.gguf
model_args=(--model "$model" --projector "$projector" --gguf-path "$sources/llama_cpp/gguf-py")
if (( ${#jetson_args[@]} )); then
    export GGML_CUDA_DISABLE_GRAPHS=1
    export PHOSPHOR_UNIFIED_MEMORY=1
    unlink "$state/turn-memory.json" 2>/dev/null || :
    guard_args=(--unified-memory --state "$state")
    flags=$("$voice_python" "$memory_tool" --unified-flags)
    read -ra unified_flags <<< "$flags"
    # Inspect the GGUF only once, before the Talker and its CUDA libraries
    # occupy the shared pool. Later measurements use the same dimensions.
    dimensions=$("$voice_python" "$memory_tool" --describe-model "${model_args[@]}")
    read -ra model_args <<< "$dimensions"
    model_args=(--dimensions "${model_args[@]}")
    "$voice_python" "$memory_tool" --talker-preflight "$weights/speech"
elif [[ ${PHOSPHOR_MEMORY_RECOVERY:-0} == 1 && "$use_broker" != yes ]]; then
    "$voice_python" "$memory_tool" --host-preflight
fi
if (( ${#jetson_args[@]} == 0 )); then
    resource_args+=(--cache-ram "$cache_mib" --ubatch-size "$microbatch")
fi
start "$voice_python" "$memory_tool" --watch-supervisor "$$" "${guard_args[@]}"
PYTHONPATH="$sources/fine_tuning_suite:$PYTHONPATH" start "$talker_python" -m sophon_harness.talker \
    --source "$sources/sophon_realtime" --speech-weights "$weights/speech" --voice-state "$state" "${jetson_args[@]}"
talker_pid=${pids[-1]}
ready http://127.0.0.1:18213/health "$talker_pid"
# Reuse the existing advertised n-gram profile on native Jetson when
# the installer picked the default. Respect explicit operator profiles.
if [[ ${#jetson_args[@]} -gt 0 && ${PHOSPHOR_TEST_MODEL_FLOOR:-} == phosphor &&
      ${PHOSPHOR_MEMORY_RECOVERY:-0} != 1 && ${performance_profile_explicit:-no} == no &&
      "$requested_performance" == balanced ]]; then
    effective_performance=accelerated
fi
server_help=
profile_hardware=()
if [[ "$effective_performance" != balanced ]]; then
    if (( ${#jetson_args[@]} )); then
        profile_hardware=(--unified-memory)
    else
        capacity=$(timeout --kill-after=1 4 nvidia-smi --id="$gpu" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || :)
        if [[ "$capacity" =~ ^[[:space:]]*([0-9]+)[[:space:]]*$ ]]; then
            profile_hardware=(--gpu-memory-mib "${BASH_REMATCH[1]}")
        fi
    fi
    if ! server_help=$(timeout --kill-after=2 15 "$llama" --help 2>&1); then
        printf 'Phosphor performance capability probe failed; keeping the balanced flags.\n' >&2
        effective_performance=balanced
    fi
fi
printf 'Phosphor performance profile: requested %s, candidate %s\n' "$requested_performance" "$effective_performance"
context_args=()
automatic_context=no
[[ "$context" != auto ]] || automatic_context=yes
if [[ "$context" != auto ]]; then
    context_args=(--context "$context")
elif [[ -n ${PHOSPHOR_RECOVERY_MAX_CONTEXT:-} ]]; then
    context_args=(--max-context "$PHOSPHOR_RECOVERY_MAX_CONTEXT")
fi
if (( ${#jetson_args[@]} )); then
    memory_args_plan=(--unified-memory --plan-costs)
    if [[ ${PHOSPHOR_TEST_MODEL_FLOOR:-} == phosphor ]]; then
        # A saved context ceiling still permits a fully resident placement
        # when current measurements show that the mapped weights fit.
        memory_args_plan+=(--prefer-gpu)
        if [[ "$automatic_context" == yes && ${PHOSPHOR_CONTEXT_GROWING:-0} != 1 ]] &&
                (( ${PHOSPHOR_RECOVERY_MAX_CONTEXT:-65536} >= 16384 )); then
            # A saved pressure ceiling is an upper bound. Start with two 8192-token
            # slots even after a reboot, then grow only with measured idle headroom.
            context_args=(--max-context 16384)
        fi
    fi
else
    memory_args_plan=(--gpu "${CUDA_VISIBLE_DEVICES:-$gpu}")
    if [[ "$effective_performance" != balanced ]]; then
        memory_args_plan+=(--prefer-gpu)
    fi
fi
plan_text=$("$voice_python" "$memory_tool" "${model_args[@]}" "${memory_args_plan[@]}" "${context_args[@]}")
mapfile -t plans <<< "$plan_text"
backplane_ready=no
pressure_miss=no
accelerated_timeout=no
backplane_deadline=360
backplane_limit=360
if (( ${#jetson_args[@]} )); then backplane_deadline=150; backplane_limit=540; fi
for plan in "${plans[@]}"; do
    kill -0 "$talker_pid" 2>/dev/null || { printf 'Phosphor Talker exited while allocating the backplane\n' >&2; exit 1; }
    read -r context placement required <<< "$plan"
    if [[ ${PHOSPHOR_TEST_THINKER_SLOTS:-1} == 2 ]] && (( context >= 8192 )); then
        # Keep the two native requests within the memory plan for the server.
        context=$((context / 2))
    fi
    [[ "$placement" == cpu-mmap || "$accelerated_timeout" == no ]] || continue
    device_args=(--device CUDA0 --mmproj-device CUDA0)
    placement_args=(--gpu-layers 99 --fit off --flash-attn on)
    cache_args=(--cache-type-k q8_0 --cache-type-v q8_0)
    launcher=("$llama")
    case "$placement" in
        host-kv) placement_args+=(--no-kv-offload) ;;
        fit-kv) placement_args=(--gpu-layers auto --fit on --fit-target "$((reserve_mib > 1536 ? reserve_mib : 1536))" --flash-attn on) ;;
        fit) placement_args=(--gpu-layers auto --fit on --fit-target "$((reserve_mib > 1536 ? reserve_mib : 1536))" --no-kv-offload --flash-attn on) ;;
        gpu-mapped)
            placement_args+=(--load-mode mmap --no-repack --no-warmup)
            ;;
        hybrid-*)
            device_args=(--device CUDA0 --no-mmproj-offload)
            placement_args=(--gpu-layers "${placement#hybrid-}" --fit off --load-mode mmap --no-repack --no-warmup --flash-attn on)
            launcher=(env PHOSPHOR_MMAP_CPU_PROJECTOR=1 "$llama")
            ;;
        cpu-mmap)
            device_args=(--device none --no-mmproj-offload)
            placement_args=(--gpu-layers 0 --fit off --no-kv-offload --load-mode mmap --no-repack --no-warmup --flash-attn off)
            cache_args=(--cache-type-k q8_0 --cache-type-v f16)
            launcher=(env PHOSPHOR_MMAP_CPU_PROJECTOR=1 "$llama")
            ;;
    esac
    interactive_gpu=no
    if (( ${#jetson_args[@]} )); then
        export GGML_CUDA_DISABLE_GRAPHS=1
    fi
    if [[ ${PHOSPHOR_TEST_MODEL_FLOOR:-} == phosphor && ${#jetson_args[@]} -gt 0 &&
          ${PHOSPHOR_MEMORY_RECOVERY:-0} != 1 && "$placement" == gpu* ]]; then
        interactive_gpu=yes
        unset GGML_CUDA_DISABLE_GRAPHS
        printf 'Native CUDA graph capture enabled on resident GPU placement.\n'
    fi
    printf 'Phosphor memory plan: %s tokens, placement %s\n' "$context" "$placement"
    sleep_args=()
    export PHOSPHOR_NEURAL_IDLE_SLEEP_SECONDS=0
    if [[ "$interactive_gpu" == no ]] && (( ${#jetson_args[@]} && ${#memory_args[@]} )) && [[ -f "$root/neural-commits-runtime.json" ]] &&
            "$voice_python" -c 'import sys; from pathlib import Path; from sophon_harness.preferences import read_preferences; p=read_preferences(Path(sys.argv[1])); sys.exit(0 if p.get("neural_memory", p.get("memory", False)) else 1)' "$root"; then
        if sleep_seconds=$("$voice_python" "$memory_tool" "${model_args[@]}" \
                --context "$context" --neural-sleep-placement "$placement") &&
                [[ "$sleep_seconds" =~ ^[0-9]+$ ]] && (( sleep_seconds > 0 )); then
            if sleep_help=$(timeout --kill-after=1 10 "$llama" --help 2>&1) && [[ "$sleep_help" == *--sleep-idle-seconds* ]]; then
                sleep_args=(--sleep-idle-seconds "$sleep_seconds")
                export PHOSPHOR_NEURAL_IDLE_SLEEP_SECONDS=$sleep_seconds
                printf 'Phosphor will release idle backplane memory after %s seconds for native learning.\n' "$sleep_seconds"
            fi
        fi
    fi
    if [[ "$interactive_gpu" == yes ]]; then
        printf 'Keeping the 9B voice backplane resident while listening. Idle memory work checks headroom.\n'
    fi
    if [[ -n ${PHOSPHOR_CONTEXT_ATTEMPT_FILE:-} ]]; then
        printf '%s\n' "$context" > "$PHOSPHOR_CONTEXT_ATTEMPT_FILE"
    fi
    profile_args=()
    if [[ "$effective_performance" != balanced ]]; then
        if profile_lines=$(printf '%s\n' "$server_help" | "$voice_python" "$performance_tool" \
                --profile "$effective_performance" --placement "${placement%-mapped}" --managed-microbatch "${profile_hardware[@]}"); then
            if [[ -n "$profile_lines" ]]; then mapfile -t profile_args <<< "$profile_lines"; fi
        else
            printf 'Phosphor performance profile selection failed; keeping the balanced flags.\n' >&2
            effective_performance=balanced
        fi
    fi
    while true; do
        active_performance=balanced
        if (( ${#profile_args[@]} )); then active_performance=$effective_performance; fi
        printf 'Phosphor backplane launch profile: %s, optional flags: %s\n' \
            "$active_performance" "${profile_args[*]:-none}"
        thinker_slots=1
        if (( ${#jetson_args[@]} )); then
            if ! sample=$("$voice_python" "$memory_tool" --measure "$required" --context "$context"); then
                pressure_miss=yes
                break
            fi
            read -ra before <<< "$sample"
        fi
        if [[ ${PHOSPHOR_TEST_THINKER_SLOTS:-1} == 2 ]]; then
            thinker_slots=2
        fi
        adapter_args=()
        if [[ ${2:-} == --scoped && ${PHOSPHOR_TEST_MODEL_FLOOR:-} == phosphor && -f "$weights/backplane/attention.gguf" ]]; then
            adapter_args=(--lora "$weights/backplane/attention.gguf")
        fi
        start "${launcher[@]}" --model "$model" --mmproj "$projector" "${adapter_args[@]}" \
            --alias phosphor --host 127.0.0.1 --port 18215 --no-webui --jinja \
            --cors-origins http://127.0.0.1:18215 --no-cors-credentials --reasoning-format deepseek \
            "${device_args[@]}" "${placement_args[@]}" --ctx-size "$((context * thinker_slots))" \
            --parallel "$thinker_slots" "${cache_args[@]}" "${resource_args[@]}" "${unified_flags[@]}" \
            "${profile_args[@]}" "${sleep_args[@]}"
        probe_status=0
        ready http://127.0.0.1:18215/health "${pids[-1]}" 200 "$backplane_deadline" "$backplane_limit" || probe_status=$?
        if ((probe_status == 0 && ${#jetson_args[@]} > 0)) &&
                ! "$voice_python" "$memory_tool" --loaded "${before[@]}"; then
            pressure_miss=yes
            probe_status=3
        fi
        if ((probe_status == 0 && ${#jetson_args[@]} == 0)); then
            headroom=$(timeout --kill-after=1 4 nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || :)
            if [[ ! "$headroom" =~ ^[[:space:]]*([0-9]+)[[:space:]]*$ ]] || (( BASH_REMATCH[1] < reserve_mib )); then
                printf 'Phosphor backplane left %s MiB free after loading; need %s MiB. Trying another placement.\n' \
                    "${headroom:-unknown}" "$reserve_mib" >&2
                pressure_miss=yes
                probe_status=3
            fi
        fi
        if ((probe_status == 0)) && kill -0 "$talker_pid" 2>/dev/null; then
            backplane_ready=yes
            backplane_pid=${pids[-1]}
            break 2
        fi
        if ((probe_status == 2 && ${#jetson_args[@]} > 0 && ${#profile_args[@]} == 0)) && [[ "$placement" != cpu-mmap ]]; then
            accelerated_timeout=yes
            printf 'Phosphor will try the CPU-mapped backplane after the Jetson GPU load timed out\n' >&2
        fi
        stop_workers "${pids[-1]}"
        unset 'pids[-1]'
        if (( ${#profile_args[@]} && probe_status != 3 )); then
            kill -0 "$talker_pid" 2>/dev/null || exit 1
            printf 'Phosphor accelerated flags did not reach readiness; retrying without them.\n' >&2
            profile_args=()
            effective_performance=balanced
            continue
        fi
        break
    done
done
if [[ "$backplane_ready" != yes && "$pressure_miss" == yes ]]; then exit 75; fi
[[ "$backplane_ready" == yes ]] || exit 1
context=$(curl -fsS --max-time 5 http://127.0.0.1:18215/props | "$voice_python" -c \
    'import json, sys; print(int(json.load(sys.stdin)["default_generation_settings"]["n_ctx"]))')
printf 'Phosphor context size: %s tokens, placement %s, performance profile %s\n' "$context" "$placement" "$active_performance"
export PHOSPHOR_CONTEXT_TOKENS="$context"
export PHOSPHOR_FAST_ACOUSTIC_ADMISSION=1
# On constrained discrete GPUs, keep the initial typed menu compact. The
# model can discover all other available interfaces through tool_search.
export PHOSPHOR_TOOL_SCHEMA_BUDGET=0
if [[ ${PHOSPHOR_TEST_MODEL_FLOOR:-} == phosphor && $context -le 8192 ]]; then
    export PHOSPHOR_TOOL_SCHEMA_BUDGET=2048
fi
if [[ ${PHOSPHOR_TEST_MODEL_FLOOR:-} == phosphor && ${#jetson_args[@]} -gt 0 &&
      ${PHOSPHOR_MEMORY_RECOVERY:-0} != 1 ]]; then
    # The Talker can stream on CUDA even when the backplane splits its layers.
    export PHOSPHOR_STREAMING_PLAYBACK=1
fi
if (( ${#jetson_args[@]} == 0 && context <= 32768 )) && [[ "$effective_performance" != balanced ]]; then
    export PHOSPHOR_TOOL_SCHEMA_BUDGET=4096
fi
start "$tools_python" -m sophon_harness.portal_server \
    --adapters "$sources/qwen_omni_adapters" --state "$state" --workspace "$state/workspace" \
    --backplane-url http://127.0.0.1:18215 --backplane-context "$context" \
    --voice-python "$voice_python" --voice-suite "$sources/fine_tuning_suite" \
    --voice-upstream "$sources/sophon_realtime" --voice-model "$weights/speech" "${camera[@]}" "${memory_args[@]}"
ready http://127.0.0.1:18214/api/status "${pids[-1]}" 401
audio_devices=()
if [[ -n "$microphone" ]]; then audio_devices+=(--source "$microphone"); fi
if [[ -n "$speaker" ]]; then audio_devices+=(--sink "$speaker"); fi
if [[ -f "$weights/speech/affect-controls.json" ]]; then
    export PHOSPHOR_AFFECT_AVAILABLE=1
else
    export PHOSPHOR_AFFECT_AVAILABLE=0
fi
start "$voice_python" -m sophon_harness.cli --token-file "$state/portal.token" \
    voice --suite "$sources/fine_tuning_suite" --profile "$profile" --ornith-url http://127.0.0.1:18215 \
    --ornith-model phosphor --vad "$sources/sophon_realtime/e2e/config/silero_vad.onnx" \
    "${audio_devices[@]}" --channels "$channels" --channel "$channel" --preferences-root "$root" --ready-file "$state/voice.ready"
voice_pid=${pids[-1]}
watch_placement=no
if [[ "$placement" == gpu* ]] && ((context < 65536)); then
    watch_placement=yes
elif [[ ( "$placement" == hybrid-* || "$placement" == cpu-mmap ) && ${PHOSPHOR_TEST_MODEL_FLOOR:-} == phosphor &&
        ${PHOSPHOR_CONTEXT_GROWING:-0} != 1 && ${PHOSPHOR_MEMORY_RECOVERY:-0} != 1 ]]; then
    # Allow one idle retry. A failed retry must not cycle the listener.
    watch_placement=yes
fi
if [[ "$automatic_context" == yes && "$watch_placement" == yes && -n ${PHOSPHOR_CONTEXT_GROWTH_FILE:-} ]] && (( ${#jetson_args[@]} )); then
    start "$voice_python" "$memory_tool" --watch-supervisor "$$" --grow-context "$context" \
        --growth-file "$PHOSPHOR_CONTEXT_GROWTH_FILE" --state "$state" --placement "$placement" \
        --backplane-pid "$backplane_pid" --slots "$thinker_slots" \
        "${model_args[@]}"
fi
worker_status=0
wait -n -p finished_pid || worker_status=$?
if [[ ${finished_pid:-} == "$voice_pid" && "$worker_status" == 75 ]]; then exit 75; fi
if [[ ${finished_pid:-} == "$backplane_pid" && "$automatic_context" == yes ]] &&
        (( worker_status == 134 || worker_status == 137 )); then
    printf 'Phosphor backplane exited with signal status %s; recovering with a smaller automatic context.\n' "$worker_status" >&2
    exit 75
fi
# A worker exiting normally is also a service failure when it was meant to stay up.
exit 1
