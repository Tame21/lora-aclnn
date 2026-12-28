# SPDX-License-Identifier: Apache-2.0
"""Ascend 910B LoRA ACLNN dispatch, full-graph compilation and capture/replay."""

from importlib import import_module

import pytest
import torch

from lora_aclnn import graph_ops, register_lora_ge_converters

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend 910B required")

_INITIAL_INDICES = (3, 1, -1, 2, -1, -1)


def _make_inputs(use_fused, dest_dtype=torch.int32, expert_dtype=torch.int64):
    # Two local experts starting at global ID 4. The last token is padding.
    x = torch.full((6, 32), 1 / 32, dtype=torch.float16, device="npu")
    a = torch.arange(1, 5, device="npu").to(x.dtype).view(4, 1, 1, 1).expand(4, 1, 8, 32).contiguous()
    b = x.new_full((4, 1, 64, 8), 1 / 8)
    # Keep half the channels unchanged so the int8 values also vary as slots change.
    b[:, :, 32:] = 0
    return {
        "dest": torch.tensor([[3, 0], [-1, 1], [2, -1]], device="npu", dtype=dest_dtype),
        "experts": torch.tensor([[4, 5], [4, 5], [4, 7]], device="npu", dtype=expert_dtype),
        "slots": torch.tensor([1, 0], device="npu", dtype=torch.long),
        "enabled": torch.ones(2, device="npu", dtype=torch.int32),
        "x": x,
        "a": a,
        "b": b,
        "use_fused": use_fused,
    }


def _pipeline(dest, experts, slots, enabled, x, a, b, use_fused):
    idx = graph_ops.build_combined_lora_idx(dest, experts, slots, enabled, 4, 2, 2)
    delta = x.new_full((x.shape[0], 128), -7)
    graph_ops.add_lora(delta, x, [a, a], [b, b], idx, [64, 64], 0, 0.5, False, use_fused=use_fused)
    act, quant, scale = torch.ops.lora_aclnn.add_lora_swiglu_quant(torch.ones_like(delta), delta, 2.0)
    return idx, delta, act, quant, scale


def _check_outputs(outputs, expected_indices, input_sum):
    idx, delta, act, quant, scale = outputs
    expected_idx = torch.tensor(expected_indices, dtype=torch.long)
    torch.testing.assert_close(idx.cpu(), expected_idx)

    # Both slices get the same projection. Inactive rows must overwrite the -7 sentinel.
    projection = torch.zeros((6, 64), dtype=torch.float32)
    projection[:, :32] = (expected_idx.float() + 1).unsqueeze(1) * (input_sum / 2)
    torch.testing.assert_close(delta.float().cpu(), projection.repeat(1, 2))
    clamped = (1 + projection).clamp(max=2)
    expected_act = torch.nn.functional.silu(clamped) * clamped
    expected_scale = expected_act.amax(dim=1) / 127
    expected_quant = (expected_act / expected_scale.unsqueeze(1)).round().to(torch.int8)
    torch.testing.assert_close(act.float().cpu(), expected_act, atol=2e-3, rtol=1e-3)
    torch.testing.assert_close(quant.cpu(), expected_quant, atol=1, rtol=0)
    torch.testing.assert_close(scale.cpu(), expected_scale, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("dest_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("expert_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("use_fused", [True, False])
@torch.inference_mode()
def test_lora_aclnn_pipeline(dest_dtype, expert_dtype, use_fused):
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        inputs = _make_inputs(use_fused, dest_dtype, expert_dtype)
        outputs = _pipeline(**inputs)
    stream.synchronize()
    _check_outputs(outputs, _INITIAL_INDICES, 1.0)


def _check_routing_updates(inputs, run):
    """Keep tensor addresses and dispatch flags fixed across all invocations."""
    _check_outputs(run(), _INITIAL_INDICES, 1.0)

    inputs["slots"].copy_(inputs["slots"].new_tensor([0, 1]))
    inputs["x"].fill_(1 / 64)
    _check_outputs(run(), (1, 3, -1, 0, -1, -1), 0.5)

    inputs["dest"].copy_(inputs["dest"].new_tensor([[0, 3], [1, -1], [2, -1]]))
    inputs["enabled"][1].zero_()
    _check_outputs(run(), (0, -1, -1, 1, -1, -1), 0.5)

    inputs["enabled"].zero_()
    _check_outputs(run(), (-1,) * 6, 0.5)

    inputs["enabled"].fill_(1)
    inputs["experts"].copy_(inputs["experts"].new_tensor([[5, 4], [5, 4], [4, 7]]))
    inputs["x"].fill_(1 / 128)
    _check_outputs(run(), (1, 3, -1, 0, -1, -1), 0.25)


@pytest.mark.parametrize("use_fused", [True, False])
@torch.inference_mode()
def test_lora_aclnn_graph_replay(use_fused):
    inputs = _make_inputs(use_fused)
    # Warm up op loading and workspace allocation before capture.
    _pipeline(**inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = _pipeline(**inputs)

    def replay():
        graph.replay()
        return outputs

    _check_routing_updates(inputs, replay)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_shrink_fused_active_row_before_inactive(dtype):
    # Multiple rows per AIV. Each active row must survive the following zero store.
    x = torch.ones((128, 16), device="npu", dtype=dtype)
    a = x.new_ones((2, 8, 16))
    a[1].fill_(2)
    slots = torch.tensor([0, -1, 1, 2] * 32, device="npu", dtype=torch.long)
    args = (x, a, a, a, a, slots, 1, 1.0)
    expected = torch.tensor([16.0, 0.0, 32.0, 0.0] * 32).view(1, 128, 1).expand(1, 128, 8)
    shrink = torch.ops.lora_aclnn.lora_shrink_fused
    torch.testing.assert_close(shrink(*args).cpu(), expected, atol=0, rtol=0)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = shrink(*args)
    for shift in (1, 2, 3, 0):
        slots.copy_(slots.roll(1))
        graph.replay()
        torch.testing.assert_close(result.cpu(), expected.roll(shift, dims=1), atol=0, rtol=0)


def _npu_backend():
    try:
        compiler = import_module("npugraph_ex")
    except ModuleNotFoundError as exc:
        if exc.name != "npugraph_ex":
            raise
        compiler = import_module("torchair")
        config = compiler.CompilerConfig()
        config.mode = "reduce-overhead"
    else:
        config = compiler.CompilerConfig()
    return compiler.get_npu_backend(compiler_config=config)


@pytest.mark.parametrize("use_fused", [True, False])
@torch.inference_mode()
def test_lora_aclnn_compile_fullgraph(use_fused):
    inputs = _make_inputs(use_fused)
    backend = _npu_backend()
    compilations = 0

    def count_compilations(gm, example_inputs):
        nonlocal compilations
        compilations += 1
        return backend(gm, example_inputs)

    compiled = torch.compile(_pipeline, backend=count_compilations, fullgraph=True, dynamic=False)
    _check_routing_updates(inputs, lambda: compiled(**inputs))
    assert compilations == 1


@pytest.mark.parametrize("use_fused", [True, False])
@torch.inference_mode()
def test_lora_aclnn_ascend_ir(use_fused):
    inputs = _make_inputs(use_fused)
    torchair = pytest.importorskip("torchair")
    assert register_lora_ge_converters()
    config = torchair.CompilerConfig()
    config.mode = "max-autotune"
    backend = torchair.get_npu_backend(compiler_config=config)
    compiled = torch.compile(_pipeline, backend=backend, fullgraph=True, dynamic=False)
    _check_routing_updates(inputs, lambda: compiled(**inputs))
