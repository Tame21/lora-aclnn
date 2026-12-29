# SPDX-License-Identifier: Apache-2.0
"""Benchmark individual or composite LoRA calls and graph replays on Ascend 910B."""

import argparse
import sys
from pathlib import Path

if not __package__:  # Also support python tools/benchmark.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.lora_cases import (
    ADD_EXPAND,
    ADD_LORA,
    ADD_SHRINK,
    ADD_SHRINK_OUT,
    EXPAND,
    FUSED_A,
    FUSED_B,
    QUANT,
    SGMV_EXPAND,
    SGMV_SHRINK,
    SHRINK,
    benchmark_cases,
)
from tools.lora_runner import common_args, run_suite


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=positive, default=[1, 16, 128])
    parser.add_argument("--rank", type=positive, default=16)
    parser.add_argument("--hidden", type=positive, default=4096, help="Projection input/output width per slice")
    parser.add_argument("--slices", type=int, choices=range(1, 5), default=2, help="Slices per multi-slice projection")
    parser.add_argument("--slots", type=positive, default=4)
    parser.add_argument("--quant-width", type=positive, default=2048, help="SwiGLU output width")
    parser.add_argument("--top-k", type=positive, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=positive, default=100, help="Calls per repeat")
    parser.add_argument("--repeats", type=positive, default=10)
    opts, dtypes = common_args(parser, dtype="bf16", mode="both")
    selected = set(opts.op)
    if opts.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if selected & {SHRINK, SGMV_SHRINK, ADD_LORA, ADD_SHRINK, ADD_SHRINK_OUT} and (
        opts.rank > 64 or opts.rank >= opts.hidden
    ):
        parser.error("BGMV/SGMV shrink requires rank <= 64 and rank < hidden")
    if selected & {EXPAND, SGMV_EXPAND, ADD_EXPAND} and (
        opts.rank not in (1, 2, 4, 8, 16, 32, 64) or opts.rank > opts.hidden
    ):
        parser.error("BGMV/SGMV expand requires a power-of-two rank <= 64 and rank <= hidden")
    if selected & {FUSED_A, FUSED_B, ADD_LORA} and (opts.rank not in (8, 16, 32, 64) or opts.hidden % 16):
        parser.error("Fused projections require rank 8, 16, 32 or 64 and hidden divisible by 16")
    if QUANT in selected and (opts.quant_width > 4096 or opts.quant_width % 64):
        parser.error("--quant-width must be a multiple of 64 in [64, 4096]")
    cases = benchmark_cases(
        dtypes, opts.tokens, opts.rank, opts.hidden, opts.slices, opts.slots, opts.quant_width, opts.top_k
    )
    return run_suite(opts, cases, benchmark=True)


if __name__ == "__main__":
    raise SystemExit(main())
