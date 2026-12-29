# SPDX-License-Identifier: Apache-2.0
"""CPU checks for numerical failures, case selection, reports and graph replay."""

import csv
import json
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from tools import accuracy, benchmark, lora_runner
from tools.lora_cases import (
    ADD_LORA,
    BUILD_INDEX,
    EXPAND,
    FUSED_B,
    INDEX,
    OPS,
    QUANT,
    SINGLE_OPS,
    Case,
    accuracy_cases,
    make_inputs,
)
from tools.lora_reference import reference
from tools.lora_validation import compare


def test_suite_names_and_coverage():
    cases = list(accuracy_cases(("fp16", "bf16"), True))
    assert {c.op for c in cases} == set(OPS)
    assert len({c.name for c in cases}) == len(cases)
    assert {c.dtype for c in cases if c.op == INDEX} == {"i32-i32", "i32-i64", "i64-i32", "i64-i64"}
    assert {c.add for c in cases if c.op == FUSED_B} == {False, True}


@pytest.mark.parametrize("cli, count", [(accuracy, 24), (benchmark, 24)])
def test_composites_are_opt_in(cli, count, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["test", "--list"])
    assert cli.main() == 0
    default = capsys.readouterr().out.splitlines()
    assert len(default) == count and {name.split("-")[0] for name in default} == set(SINGLE_OPS)
    monkeypatch.setattr(sys, "argv", ["test", "--list", "--op", ADD_LORA, BUILD_INDEX])
    assert cli.main() == 0
    names = capsys.readouterr().out.splitlines()
    assert any(name.startswith(BUILD_INDEX) for name in names)
    for offset in (0, 3):
        assert any(name.startswith(ADD_LORA + "-") and f"-offset{offset}-" in name for name in names)
    if cli is accuracy:
        monkeypatch.setattr(sys, "argv", ["test", "--list", "--case", names[0]])
        assert cli.main() == 0
        assert capsys.readouterr().out.strip() == names[0]


def test_quant_zero_row_and_corruption():
    case = Case(QUANT, "bf16", 4, widths=(64,))
    args = make_inputs(case, 7)
    ref = reference(QUANT, args)
    got = {k: v.clone() for k, v in ref.items()}
    got["y"][0] = 71
    assert all(m["passed"] for m in compare(case, args, ref, got).values())
    got["y"][1, 1] = -100 if ref["y"][1, 1] >= 0 else 100
    got["scale"][0] = 1e-9
    got["act"][2, 0] = float("nan")
    checks = compare(case, args, ref, got)
    assert all(m["failed"] == 1 for m in checks.values())
    assert checks["act"]["max_abs"] is None
    json.dumps(checks, allow_nan=False)


def test_inactive_row_and_sentinel_are_exact():
    case = Case(EXPAND, "bf16", 7, 8, (32,), offset=1, tail=2)
    args = make_inputs(case, 1)
    ref = reference(EXPAND, args)
    got = ref["y"].clone()
    got[0, 0] += 0.005
    got[3, 7] += 0.005
    got[0, -1] += 0.005
    assert compare(case, args, ref, {"y": got})["y"]["failed"] == 3


@pytest.fixture
def fake_npu(monkeypatch):
    state = SimpleNamespace(capturing=None, replays=0)

    @contextmanager
    def capture(graph, stream):
        state.capturing = graph
        try:
            yield
        finally:
            state.capturing = None

    def expand(x, w, indices, y, offset, size):
        def launch():
            for i, slot in enumerate(indices.tolist()):
                if 0 <= slot < w.shape[0]:
                    dst = y[i, offset : offset + size]
                    dst.copy_(w[slot].float() @ x[i] + dst.float())

        if state.capturing is not None:

            def replay():
                state.replays += 1
                launch()

            state.capturing.replay = replay
        launch()

    npu = SimpleNamespace(
        Stream=object,
        stream=nullcontext,
        current_stream=object,
        NPUGraph=SimpleNamespace,
        graph=capture,
        synchronize=lambda: None,
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(lora_runner, "setup_device", lambda index, selected: {"device": "cpu"})
    monkeypatch.setattr(lora_runner, "_operator", lambda name: expand)
    return state


def test_graph_cli_and_report(fake_npu, tmp_path, monkeypatch):
    path = tmp_path / "accuracy.json"
    monkeypatch.setattr(sys, "argv", ["accuracy", "--op", EXPAND, "--mode", "both", "--output", str(path)])
    assert accuracy.main() == 0
    report = json.loads(path.read_text())
    assert fake_npu.replays == 2
    assert report["planned"] == len(report["results"]) == 4
    assert all(row["passed"] for row in report["results"])


def test_composite_invocation_and_reset(monkeypatch):
    case = Case(ADD_LORA, "bf16", 7, 8, (16, 32), offset=3, tail=13)
    args = make_inputs(case, 1)
    monkeypatch.setattr(lora_runner, "_operator", lambda op: lambda *args: args[0].add_(1))
    call = lora_runner.Invocation(case, args, "cpu")
    assert call.args[2][0] is not args[2][0] and call.args[3][1] is not args[3][1]
    for _ in range(2):
        torch.testing.assert_close(call.outputs()["y"], args[0] + 1)
    ref = reference(case.op, args)
    got = ref["y"].clone()
    got[-1, 7] += 0.005  # Last ID is missing, so this must fail even below the BF16 tolerance.
    assert compare(case, args, ref, {"y": got})["y"]["failed"] == 1


def test_benchmark_resets_and_rejects_bad_outputs(fake_npu, tmp_path, monkeypatch):
    path = tmp_path / "perf.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--op",
            EXPAND,
            "--mode",
            "graph",
            "--tokens",
            "4",
            "--hidden",
            "64",
            "--output",
            str(path),
        ],
    )

    def measure(run, reset, **kwargs):
        assert reset is not None
        reset()
        run()
        return [2.0, 6.0, 4.0]

    monkeypatch.setattr(lora_runner, "measure", measure)
    assert benchmark.main() == 0
    with path.with_suffix(".csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert float(row["median_us"]) == 4 and float(row["throughput"]) == 1e6
    monkeypatch.setattr(lora_runner, "_operator", lambda name: lambda *args: None)
    monkeypatch.setattr(
        sys, "argv", ["benchmark", "--op", EXPAND, "--mode", "eager", "--tokens", "4", "--output", str(path)]
    )
    assert benchmark.main() == 1
    row = json.loads(path.read_text())["results"][0]
    assert not row["passed"] and "timing" not in row and row["checks"]["y"]["failed"] > 0


def test_invalid_shape_does_not_load_npu(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["benchmark", "--rank", "3"])
    with pytest.raises(SystemExit) as failure:
        benchmark.main()
    assert failure.value.code == 2
