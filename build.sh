#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build="$root/build"
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}

cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$build" --target binary --parallel "$jobs"
cmake --build "$build" --target package --parallel "$jobs"

shopt -s nullglob
packages=("$build"/*.run)
if (( ${#packages[@]} == 0 )); then
    echo "CANN did not produce a .run package in $build" >&2
    exit 1
fi
printf 'Built %s\n' "${packages[@]}"
