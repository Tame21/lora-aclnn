# SPDX-License-Identifier: Apache-2.0
"""Simulate an asynchronous stream, including lazy event creation, on CPU."""

from types import SimpleNamespace

import pytest
from tools import lora_timing


@pytest.fixture
def stream(monkeypatch):
    clock = SimpleNamespace(ms=0, completed=-1, syncs=0, events=0)

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            clock.events += 1
            self.timestamp = None

        def record(self, stream):
            assert stream is clock
            if self.timestamp is None:
                clock.ms += 10
            self.timestamp = clock.ms

        def synchronize(self):
            clock.syncs += 1
            clock.completed = self.timestamp

        def elapsed_time(self, end):
            assert self.timestamp <= end.timestamp <= clock.completed
            return end.timestamp - self.timestamp

    npu = SimpleNamespace(Event=Event, current_stream=lambda: clock)
    monkeypatch.setattr(lora_timing.torch, "npu", npu, raising=False)
    return clock


def test_contiguous_calls_use_one_interval_per_repeat(stream):
    durations = iter([90, 80, 0.01, 0.02, 0.03, 0.04])

    def run():
        stream.ms += next(durations)

    samples = lora_timing.measure(run, None, warmup=2, iterations=2, repeats=2)
    assert samples == pytest.approx([15.0, 35.0])
    assert stream.events == 2
    assert stream.syncs == 3  # Priming plus one fence per repeat.


def test_reset_before_every_call_excluded_from_timing(stream, monkeypatch):
    monkeypatch.setattr(lora_timing, "_EVENT_BATCH", 3)
    output = None
    calls = 0

    def reset():
        nonlocal output
        output = 0
        stream.ms += 30  # Deliberately much larger than the operator latency.

    def run():
        nonlocal output, calls
        assert output == 0
        output += 1
        calls += 1
        stream.ms += calls

    samples = lora_timing.measure(run, reset, warmup=1, iterations=5, repeats=2)
    assert calls == 11
    assert samples == [4000, 9000]
    assert stream.events == 6
    assert stream.syncs == 5  # Priming, then batches of three and two per repeat.


def test_reject_unmeasurable_call(stream):
    with pytest.raises(RuntimeError, match="Invalid NPU event time"):
        lora_timing.measure(lambda: None, None, warmup=0, iterations=1, repeats=1)


@pytest.mark.parametrize("warmup,iterations,repeats", [(-1, 1, 1), (0, 0, 1), (0, 1, 0)])
def test_invalid_counts(warmup, iterations, repeats):
    with pytest.raises(ValueError):
        lora_timing.measure(lambda: None, None, warmup=warmup, iterations=iterations, repeats=repeats)
