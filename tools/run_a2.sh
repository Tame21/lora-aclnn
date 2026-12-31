#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from an environment with the CANN toolkit and torch extension installed.
set -eo pipefail
if [[ ! ${1:-0} =~ ^[0-9]+$ ]] || [[ $# -gt 1 && $2 != --composite && $2 != --sgmv ]]; then
    echo "Usage: bash tools/run_a2.sh [logical-device-id] [--composite|--sgmv [options...]]" >&2
    exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
device=${1:-0}
vendor=${LORA_VENDOR:-"$PWD/install/vendors/lora_aclnn"}
if [[ ! -f "$vendor/bin/set_env.bash" ]]; then
    echo 'Set LORA_VENDOR to the installed vendors/lora_aclnn directory.' >&2
    exit 2
fi
source "$vendor/bin/set_env.bash"
export LORA_VENDOR="$vendor"
python3 tools/check_package.py "$vendor"

if [[ ${2:-} == --sgmv || ${2:-} == --composite ]]; then
    selection=()
    if [[ $2 == --sgmv ]]; then
        selection=(--op sgmv_shrink sgmv_expand)
    fi
    python3 -m tools.run_composites --device "$device" "${selection[@]}" "${@:3}"
    exit $?
fi

mkdir -p output
out=$(mktemp -d "output/a2-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Reports: $out"
status=0
# Each benchmark has its own numerical precheck, even if other shapes fail.
python3 -m tools.accuracy --suite full --mode both --device "$device" --output "$out/accuracy.json" \
    2>&1 | tee "$out/accuracy.log" || status=1
python3 -m tools.benchmark --dtype both --mode both --device "$device" --output "$out/benchmark.json" \
    2>&1 | tee "$out/benchmark.log" || status=1
echo "Reports: $out"
exit "$status"
