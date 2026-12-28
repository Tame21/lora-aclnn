#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output="$root/build"
build="$output"
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}

# Use the host toolchain for both OpBuild and the installed libraries. A separate
# build tree keeps CMake and OpBuild from reusing objects from a Conda compiler.
if [[ ${1:-} == --system-gcc ]]; then
    shift
    if [[ ! -x /usr/bin/gcc || ! -x /usr/bin/g++ ]]; then
        echo "--system-gcc requires /usr/bin/gcc and /usr/bin/g++ with C++17 support." >&2
        exit 1
    fi
    build="$output/system-gcc"
    export CC=/usr/bin/gcc CXX=/usr/bin/g++
    unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
    set -- "$@" -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DLORA_PACKAGE_DIR="$output"
fi

# op_build reports dlopen and generator failures via CANN's log service.
# Route these messages to CMake for this configure step only.
mkdir -p "$build"
log="$output/configure.log"
ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-2} \
    cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release "$@" 2>&1 | tee "$log" || {
    status=$?
    library="$build/autogen/libascend_all_ops.so"
    if grep -q 'opbuild ops error' "$log" && [[ -f "$library" ]] && command -v ldd >/dev/null; then
        echo "Checking OpBuild dependencies in $library" | tee -a "$log"
        ldd -r "$library" 2>&1 | grep -E 'not found|undefined symbol|libstdc\+\+|libregister' | tee -a "$log" || true
    fi
    if [[ "$build" == "$output" ]] && grep -Eq '(GLIBCXX|CXXABI)_[0-9.]+.*not found' "$log"; then
        echo "C++ runtime mismatch. Retry with: bash build.sh --system-gcc" | tee -a "$log"
    fi
    exit "$status"
}
cmake --build "$build" --target binary --parallel "$jobs"
cmake --build "$build" --target package --parallel "$jobs"

shopt -s nullglob
packages=("$output"/*.run)
if (( ${#packages[@]} == 0 )); then
    echo "CANN did not produce a .run package in $output" >&2
    exit 1
fi
printf 'Built %s\n' "${packages[@]}"
