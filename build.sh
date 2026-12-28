#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build="$root/build"
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}

# op_build reports dlopen and generator failures via CANN's log service.
# Route these messages to CMake for this configure step only.
mkdir -p "$build"
log="$build/configure.log"
ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-2} \
    cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release "$@" 2>&1 | tee "$log" || {
    status=$?
    library="$build/autogen/libascend_all_ops.so"
    if grep -q 'opbuild ops error' "$log" && [[ -f "$library" ]] && command -v ldd >/dev/null; then
        echo "Checking OpBuild dependencies in $library" | tee -a "$log"
        ldd -r "$library" 2>&1 | grep -E 'not found|undefined symbol|libstdc\+\+|libregister' | tee -a "$log" || true
    fi
    exit "$status"
}
cmake --build "$build" --target binary --parallel "$jobs"
cmake --build "$build" --target package --parallel "$jobs"

shopt -s nullglob
packages=("$build"/*.run)
if (( ${#packages[@]} == 0 )); then
    echo "CANN did not produce a .run package in $build" >&2
    exit 1
fi
printf 'Built %s\n' "${packages[@]}"
