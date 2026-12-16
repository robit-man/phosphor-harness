#!/usr/bin/env bash
set -euo pipefail

worker="$(dirname "$0")/run_service.sh"
delay=30
recovering=0

while true; do
    status=0
    PHOSPHOR_MEMORY_RECOVERY=$recovering bash "$worker" "$@" || status=$?
    if ((status != 75)); then exit "$status"; fi
    printf 'Phosphor released its workers for memory pressure. Checking capacity again in %s seconds.\n' "$delay" >&2
    sleep "$delay"
    recovering=1
    if ((delay < 120)); then delay=$((delay * 2)); fi
done
