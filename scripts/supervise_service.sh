#!/usr/bin/env bash
set -euo pipefail

worker="$(dirname "$0")/run_service.sh"
delay=30
recovering=0
context_cap=""
context_attempt=$(mktemp)
context_growth=$(mktemp)
trap 'rm -f "$context_attempt" "$context_growth"' EXIT

while true; do
    status=0
    : > "$context_attempt"
    : > "$context_growth"
    PHOSPHOR_MEMORY_RECOVERY=$recovering PHOSPHOR_RECOVERY_MAX_CONTEXT="$context_cap" \
        PHOSPHOR_CONTEXT_ATTEMPT_FILE="$context_attempt" PHOSPHOR_CONTEXT_GROWTH_FILE="$context_growth" \
        bash "$worker" "$@" || status=$?
    if ((status == 76)) && [[ -s "$context_growth" ]]; then
        read -r context_cap < "$context_growth"
        printf 'Phosphor will expand to up to %s tokens after sustained idle headroom.\n' "$context_cap" >&2
        recovering=1
        delay=30
        continue
    fi
    if ((status != 75)); then exit "$status"; fi
    # A pressure recovery should reduce the last attempted context by one tier,
    # then re-evaluate current memory. A preflight miss has no new context to reduce.
    if [[ -s "$context_attempt" ]]; then
        read -r attempted < "$context_attempt"
        context_cap=$(python3 "$(dirname "$worker")/context_size.py" --lower-context "$attempted")
        printf 'Phosphor recovery will consider up to %s tokens using current memory.\n' "$context_cap" >&2
    fi
    printf 'Phosphor released its workers for memory pressure. Checking capacity again in %s seconds.\n' "$delay" >&2
    sleep "$delay"
    recovering=1
    if ((delay < 120)); then delay=$((delay * 2)); fi
done
