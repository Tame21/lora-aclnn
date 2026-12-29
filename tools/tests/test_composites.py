# SPDX-License-Identifier: Apache-2.0
"""Exercise the A2 batch driver, replay checks and output-buffer contracts on CPU."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from tools import lora_runner, run_composites
from tools.lora_cases import (
    ADD_EXPAND,
    ADD_LORA,
    ADD_SHRINK,
    ADD_SHRINK_OUT,
    BUILD_INDEX,
    COMPOSITE_OPS,
    SGMV_EXPAND,
    SGMV_OPS,
    accuracy_cases,
    benchmark_cases,
)
from tools.lora_reference import reference


@pytest.fixture
def cpu_graph(monkeypatch):
    state = SimpleNamespace(graph=None, stale=False, replays=0)

    @contextmanager
    def capture(graph, stream):
        state.graph = graph
        try:
            yield
        finally:
            state.graph = None

    def operator(name):
        def invoke(*args):
            # A replay must write to the original captured tensor addresses.
            def launch():
                values = reference(name, args)
                if name in (ADD_LORA, ADD_EXPAND):
                    args[0].copy_(values["y"])
                elif name in SGMV_OPS:
                    args[4].copy_(values["y"])
                elif name == ADD_SHRINK_OUT:
                    for dst, src in zip(args[0], values.values(), strict=True):
                        dst.copy_(src)
                elif name == ADD_SHRINK:
                    return list(values.values())
                else:
                    return values["out"]

            result = launch()
            if state.graph is not None:

                def replay():
                    state.replays += 1
                    if state.stale and state.replays > 1:
                        return
                    updated = launch()
                    if isinstance(result, list):
                        for dst, src in zip(result, updated, strict=True):
                            dst.copy_(src)
                    elif result is not None:
                        result.copy_(updated)

                state.graph.replay = replay
            return result

        return invoke

    npu = SimpleNamespace(current_stream=object, NPUGraph=SimpleNamespace, graph=capture, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(lora_runner, "_operator", operator)
    return state


@torch.inference_mode()
def test_composites_and_sgmv_replay_and_time(cpu_graph, monkeypatch):
    opts = SimpleNamespace(seed=42, warmup=2, iters=3, repeats=2)
    tested = set(COMPOSITE_OPS) | set(SGMV_OPS)
    cases = [c for c in accuracy_cases(("fp16", "bf16"), True) if c.op in tested]
    assert {c.op for c in cases} == tested
    for case in cases:
        result = lora_runner._run_case(case, "graph", opts, "cpu", False)
        assert result["passed"], (case.name, result)
        assert list(result["replays"]) == ["initial", "changed", "disabled", "restored"]
        for state in result["replays"].values():
            assert set(state) == {"eager_vs_cpu", "graph_vs_cpu", "graph_vs_eager"}
    assert cpu_graph.replays == 4 * len(cases)

    def measure(run, reset, **kwargs):
        assert (reset is not None) == (case.op in (ADD_EXPAND, ADD_LORA, SGMV_EXPAND))
        if reset:
            reset()
        run()
        return [1.0, 3.0]

    monkeypatch.setattr(lora_runner, "measure", measure)
    for case in benchmark_cases(("bf16",), [8], 16, 128, 2, 4, 64, 2):
        if case.op in tested:
            for mode in ("eager", "graph"):
                result = lora_runner._run_case(case, mode, opts, "cpu", True)
                assert result["passed"] and result["timing"]["median_us"] == 2


@torch.inference_mode()
def test_stale_replay_fails_after_correct_first_result(cpu_graph):
    cpu_graph.stale = True
    case = next(c for c in accuracy_cases(("fp16",), False) if c.op == BUILD_INDEX)
    result = lora_runner._run_case(case, "graph", SimpleNamespace(seed=42), "cpu", False)
    assert result["checks"]["out"]["passed"] and not result["passed"]
    assert "changed.graph_vs_eager.out" in result["error"]
    assert result["replays"]["disabled"]["graph_vs_cpu"]["out"]["failed"] > 0


def test_op_overload_dispatch(monkeypatch):
    shrink = SimpleNamespace(default=object(), out=object())
    fake = SimpleNamespace(lora_aclnn=SimpleNamespace(add_lora_shrink=shrink))
    monkeypatch.setattr(lora_runner, "torch", SimpleNamespace(ops=fake))
    assert lora_runner._operator(ADD_SHRINK) is shrink.default
    assert lora_runner._operator(ADD_SHRINK_OUT) is shrink.out


def test_script_plan_and_summary(tmp_path, monkeypatch, capsys):
    argv = ["run", "--device", "2", "--output-dir", str(tmp_path), "--quick", "--op", ADD_SHRINK_OUT]
    monkeypatch.setattr(sys, "argv", [*argv, "--list"])
    assert run_composites.main() == 0
    plan = capsys.readouterr().out.splitlines()
    assert len(plan) == 4 and all("--device 2" in line and "--op add_lora_shrink.out" in line for line in plan)
    assert not list(tmp_path.iterdir())

    monkeypatch.setattr(sys, "argv", ["run", "--op", *SGMV_OPS, "--list"])
    assert run_composites.main() == 0
    plan = capsys.readouterr().out.splitlines()
    assert len(plan) == 4 and all("--op sgmv_shrink sgmv_expand" in line for line in plan)

    def stage(name, args, directory):
        return {"passed": name != "npugraph_ex", "log": name + ".log", "completed": 1, "planned": 1}

    monkeypatch.setattr(run_composites, "run_stage", stage)
    monkeypatch.setattr(sys, "argv", argv)
    assert run_composites.main() == 1
    summary = json.loads(next(tmp_path.glob("*/summary.json")).read_text())
    assert not summary["passed"] and summary["stages"]["ge"]["passed"]
    monkeypatch.setattr(sys, "argv", [*argv, "--compile", "none"])
    assert run_composites.main() == 0
    assert len(list(tmp_path.glob("*/summary.json"))) == 2


def test_stage_detects_incomplete_report_even_on_zero_exit(tmp_path):
    child = "import json,sys; print('driver test'); json.dump(dict(results=[],planned=2),open(sys.argv[-1],'w'))"
    result = run_composites.run_stage("accuracy", ["-c", child], tmp_path)
    assert result["returncode"] == 0 and not result["passed"]
    assert "driver test" in (tmp_path / result["log"]).read_text()
