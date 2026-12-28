# SPDX-License-Identifier: Apache-2.0
"""Measure already prepared eager calls or ACL Graph replays on the current NPU stream."""

import math
from collections.abc import Callable
from typing import Optional

import torch

# Bound event resources even when a benchmark requests thousands of iterations.
_EVENT_BATCH = 128


def measure(
    run: Callable[[], object],
    reset: Optional[Callable[[], object]],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> list[float]:
    """Return one mean latency in microseconds per repeat.

    Both callbacks must enqueue on the current stream. For accumulating ops,
    reset restores the original output in place before every call, including
    warmup. Keep allocations, graph capture and correctness checks outside run.
    """
    if warmup < 0 or iterations < 1 or repeats < 1:
        raise ValueError("warmup must be nonnegative and iterations and repeats must be positive")

    stream = torch.npu.current_stream()
    for _ in range(warmup):
        if reset is not None:
            reset()
        run()

    # NPU events are initialized lazily. Prime them outside all timed intervals.
    capacity = 1 if reset is None else min(iterations, _EVENT_BATCH)
    pairs = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(capacity)]
    for start, end in pairs:
        start.record(stream)
        end.record(stream)
    pairs[-1][1].synchronize()

    samples = []
    for _ in range(repeats):
        if reset is None:
            start, end = pairs[0]
            start.record(stream)
            for _ in range(iterations):
                run()
            end.record(stream)
            end.synchronize()
            elapsed_ms = start.elapsed_time(end)
        else:
            elapsed_ms = 0.0
            for offset in range(0, iterations, capacity):
                batch = pairs[: iterations - offset]
                for start, end in batch:
                    reset()
                    start.record(stream)
                    run()
                    end.record(stream)
                # All earlier intervals on this stream are now complete. Read
                # the timestamps before reusing these events for another batch.
                batch[-1][1].synchronize()
                elapsed_ms += math.fsum(start.elapsed_time(end) for start, end in batch)
        if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
            raise RuntimeError(
                f"Invalid NPU event time ({elapsed_ms} ms). Check the selected stream and event support."
            )
        samples.append(1000.0 * elapsed_ms / iterations)
    return samples
