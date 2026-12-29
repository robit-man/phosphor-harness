#!/usr/bin/env bash
set -euo pipefail

worker="$(dirname "$0")/run_service.sh"
delay=30
recovering=0
growing=0
context_cap=""
cap_file=""
cap_signature=""
if [[ -f ${1:-} ]]; then
    source "$1"
    if [[ ${context:-} == auto && -n ${weights:-} && -d ${state:-} ]]; then
        cap_file=$state/context-pressure-cap
        cap_signature=$(python3 "$(dirname "$worker")/context_size.py" --pressure-signature \
            --preferences "${1%/*}/preferences.json" \
            --model "$weights/backplane/model-q4_k_m.gguf" --projector "$weights/backplane/mmproj-bf16.gguf" 2>/dev/null || :)
        if [[ -n "$cap_signature" && -f "$cap_file" ]]; then
            read -r saved_signature saved_cap < "$cap_file" || :
            if [[ ${saved_signature:-} == "$cap_signature" && ${saved_cap:-} =~ ^[0-9]+$ ]] && ((saved_cap >= 4096)); then
                # Persist the measured context ceiling. A fresh worker measures
                # available memory again before choosing its CUDA placement.
                context_cap=$saved_cap
            fi
        fi
    fi
fi
remember_cap() {
    if [[ -n "$cap_signature" && -n "$context_cap" ]]; then
        local temporary
        temporary=$(mktemp "$cap_file.XXXXXX")
        printf '%s %s\n' "$cap_signature" "$context_cap" > "$temporary"
        mv "$temporary" "$cap_file"
    fi
}
context_attempt=$(mktemp)
context_growth=$(mktemp)
trap 'rm -f "$context_attempt" "$context_growth"' EXIT

while true; do
    status=0
    : > "$context_attempt"
    : > "$context_growth"
    PHOSPHOR_MEMORY_RECOVERY=$recovering PHOSPHOR_RECOVERY_MAX_CONTEXT="$context_cap" \
        PHOSPHOR_CONTEXT_GROWING=$growing \
        PHOSPHOR_CONTEXT_ATTEMPT_FILE="$context_attempt" PHOSPHOR_CONTEXT_GROWTH_FILE="$context_growth" \
        bash "$worker" "$@" || status=$?
    if ((status == 76)) && [[ -s "$context_growth" ]]; then
        read -r context_cap < "$context_growth"
        remember_cap
        printf 'Phosphor will recheck placement and context up to %s tokens after sustained idle headroom.\n' "$context_cap" >&2
        # A growth request is a clean restart with measured spare memory.
        # A later pressure exit still takes the conservative retry below.
        recovering=0
        growing=1
        delay=30
        continue
    fi
    if ((status != 75)); then exit "$status"; fi
    # A pressure recovery should reduce the last attempted context by one tier,
    # then re-evaluate current memory. A preflight miss has no new context to reduce.
    if [[ -s "$context_attempt" ]]; then
        read -r attempted < "$context_attempt"
        context_cap=$(python3 "$(dirname "$worker")/context_size.py" --lower-context "$attempted")
        remember_cap
        printf 'Phosphor recovery will consider up to %s tokens using current memory.\n' "$context_cap" >&2
    fi
    printf 'Phosphor released its workers for memory pressure. Checking capacity again in %s seconds.\n' "$delay" >&2
    sleep "$delay"
    recovering=1
    growing=0
    if ((delay < 120)); then delay=$((delay * 2)); fi
done
