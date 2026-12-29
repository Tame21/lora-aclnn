# SPDX-License-Identifier: Apache-2.0
"""Ascend 910B LoRA ACLNN dispatch, full-graph compilation and capture/replay."""

from importlib import import_module

import pytest
import torch

from lora_aclnn import get_lora_ge_backend, graph_ops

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


def _pipeline(dest, experts, slots, enabled, x, a, b, use_fused, *, split=False):
    idx = graph_ops.build_combined_lora_idx(dest, experts, slots, enabled, 4, 2, 2)
    delta = x.new_full((x.shape[0], 128), -7)
    if split:
        z = graph_ops.add_lora_shrink(x, [a, a], idx, 0.5)
        graph_ops.add_lora_expand(delta, z, [b, b], idx, [64, 64], 0, False)
    else:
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


@pytest.mark.parametrize("add_inputs", [True, False])
@torch.inference_mode()
def test_combined_and_split_projection_replay(add_inputs):
    # Nonzero offset forces BGMV. Two missing slot IDs must be padded with -1.
    ops = torch.ops.lora_aclnn
    x = torch.full((6, 32), 1 / 32, dtype=torch.bfloat16, device="npu")
    a0 = x.new_ones((2, 8, 32))
    a0[1].fill_(2)
    a = [a0, -a0]
    b = [x.new_full((2, 16, 8), 1 / 8), x.new_full((2, 32, 8), 1 / 4)]
    slots = torch.tensor([1, -1, 2, 0], dtype=torch.int32, device="npu")

    def project():
        y = x.new_full((6, 56), 7)
        split = y.clone()
        ops.add_lora(y, x, a, b, slots, [16, 32], 3, 0.5, add_inputs, True)
        z = ops.add_lora_shrink(x, a, slots, 0.5)
        ops.add_lora_expand(split, z, b, slots, [16, 32], 3, add_inputs)
        preallocated = [torch.full_like(buf, 9) for buf in z]
        graph_ops.shrink(preallocated, x, a, slots, 0.5)
        return y, split, z, preallocated

    def check(outputs, values):
        y, split, z, preallocated = outputs
        shrink = torch.tensor(values, dtype=torch.float32).view(6, 1)
        assert len(z) == 2
        for got, existing, expected in zip(z, preallocated, (shrink, -shrink)):
            torch.testing.assert_close(got.cpu(), expected.expand(6, 8), atol=0, rtol=0)
            kept = expected.masked_fill(shrink == 0, 9)
            torch.testing.assert_close(existing.cpu(), kept.expand(6, 8), atol=0, rtol=0)
        # Preserve both sentinel regions, including in overwrite mode.
        expected = torch.full((6, 56), 7, dtype=x.dtype)
        base = 7 if add_inputs else 0
        expected[:, 3:19] = base + shrink
        expected[:, 19:51] = base - 2 * shrink
        for got in (y, split):
            torch.testing.assert_close(got.cpu(), expected, atol=0, rtol=0)

    check(project(), [1, 0, 0, 0.5, 0, 0])
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = project()
    for ids, values in (
        ([2, 0, 1, -1], [0, 0.5, 1, 0, 0, 0]),
        ([-1] * 4, [0] * 6),
        ([1, -1, 2, 0], [1, 0, 0, 0.5, 0, 0]),
    ):
        slots.copy_(slots.new_tensor(ids))
        graph.replay()
        check(outputs, values)


@torch.inference_mode()
def test_composite_boundaries():
    ops = torch.ops.lora_aclnn
    inputs = _make_inputs(True)
    x, a, b, slots = (inputs[name] for name in ("x", "a", "b", "slots"))
    y = x.new_full((6, 128), 7)
    # An invalid second weight must not clear the output or apply the first slice.
    with pytest.raises(RuntimeError, match="Incompatible A and B"):
        ops.add_lora(y, x, [a, a], [b, b[..., :4]], slots, [64, 64], 0, 1.0, False)
    ops.add_lora(y, x, [], [], slots, [], 0, 1.0, False)
    torch.testing.assert_close(y.cpu(), torch.full((6, 128), 7, dtype=x.dtype))
    assert ops.add_lora_shrink(x[:0], [a], slots, 1.0)[0].shape == (0, 8)
    # More slices than the fused kernels can accept. Clip the last slot ID and
    # verify each slice writes only its own columns in the packed workspace path.
    weights = [a * i for i in range(1, 6)]
    result = x.new_full((6, 80), -7)
    indices = slots.new_tensor([0, 1, -1, 2, 3, -1, 0])
    ops.add_lora(result, x, weights, [b[..., :16, :]] * 5, indices, [16] * 5, 0, 1.0, False)
    rows = torch.tensor([1, 2, 0, 3, 4, 0], dtype=x.dtype).view(-1, 1)
    expected = torch.cat([rows.expand(-1, 16) * i for i in range(1, 6)], dim=1)
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
    for disabled in ("slots", "enabled"):
        args = [inputs[k][:0] if k == disabled else inputs[k] for k in ("dest", "experts", "slots", "enabled")]
        idx = ops.build_combined_lora_idx(*args, 4, 2, 2)
        torch.testing.assert_close(idx.cpu(), torch.full((6,), -1, dtype=torch.long))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_sgmv_projection_replay(dtype):
    # Sequences span several AIVs. Change boundaries without replacing either
    # captured metadata tensor. The final sequence may end before or after T.
    rows = 129
    x = torch.full((rows, 32), 1 / 32, dtype=dtype, device="npu")
    a = x.new_ones((2, 1, 8, 32))
    a[1].fill_(2)
    b = x.new_full((2, 16, 8), 1 / 8)
    slots = torch.tensor([0, -1, 1, 2, 0], device="npu", dtype=torch.long)
    lengths = slots.new_tensor([33, 0, 65, 5, 17])

    def project():
        z = x.new_full((rows, 8), 9, dtype=torch.float32)
        y = x.new_full((rows, 32), 7)
        combined = y.clone()
        graph_ops.sgmv_shrink(x, a, slots, lengths, z, 0.5)
        result = graph_ops.sgmv_expand(z, b, slots, lengths, y, 0, 16)
        assert result is y
        graph_ops.add_lora(combined, x, [a], [b], slots.int(), [16], 0, 0.5, True, seq_len=lengths.int())
        return z, y, combined

    def check(outputs):
        z, y, combined = outputs
        ids = slots.cpu().repeat_interleave(lengths.cpu().clamp_min(0))[:rows]
        ids = torch.nn.functional.pad(ids, (0, rows - ids.numel()), value=-1)
        delta = (ids == 0).float() * 0.5 + (ids == 1).float()
        expected = torch.full((rows, 32), 7, dtype=dtype)
        expected[:, :16] += delta[:, None]
        shrink = delta.masked_fill(delta == 0, 9)
        torch.testing.assert_close(z.cpu(), shrink[:, None].expand(rows, 8), atol=0, rtol=0)
        for result in (y, combined):
            torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)

    check(project())
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = project()
    for ids, counts in (
        ([1, 0, -1, 1, 0], [0, 1, 3, 109, 40]),
        ([1, 0, -1, 1, 0], [0, 0, 0, 0, 0]),
        ([0, -1, 1, 2, 0], [33, 0, 65, 5, 17]),
    ):
        slots.copy_(slots.new_tensor(ids))
        lengths.copy_(lengths.new_tensor(counts))
        graph.replay()
        check(outputs)

    # Reject mismatched metadata before any in-place overwrite.
    y = x.new_full((rows, 32), 7)
    with pytest.raises(RuntimeError, match="one LoRA index"):
        graph_ops.add_lora(y, x, [a], [b], slots, [16], 0, 1.0, False, seq_len=lengths[:-1])
    torch.testing.assert_close(y.cpu(), torch.full((rows, 32), 7, dtype=dtype))
    graph_ops.add_lora(y, x, [a], [b], slots[:0], [16], 0, 1.0, False, seq_len=lengths[:0])
    expected = torch.full((rows, 32), 7, dtype=dtype)
    expected[:, :16].zero_()
    torch.testing.assert_close(y.cpu(), expected)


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


@pytest.mark.parametrize("use_fused,split", [(True, False), (False, False), (False, True)])
@torch.inference_mode()
def test_lora_aclnn_compile_fullgraph(use_fused, split):
    inputs = {**_make_inputs(use_fused), "split": split}
    backend = _npu_backend()
    compilations = 0

    def count_compilations(gm, example_inputs):
        nonlocal compilations
        compilations += 1
        return backend(gm, example_inputs)

    compiled = torch.compile(_pipeline, backend=count_compilations, fullgraph=True, dynamic=False)
    _check_routing_updates(inputs, lambda: compiled(**inputs))
    assert compilations == 1


@pytest.mark.parametrize("use_fused,split", [(True, False), (False, False), (False, True)])
@torch.inference_mode()
def test_lora_aclnn_ascend_ir(use_fused, split):
    inputs = {**_make_inputs(use_fused), "split": split}
    torchair = pytest.importorskip("torchair")
    config = torchair.CompilerConfig()
    config.mode = "max-autotune"
    backend = get_lora_ge_backend(compiler_config=config)
    compiled = torch.compile(_pipeline, backend=backend, fullgraph=True, dynamic=False)
    _check_routing_updates(inputs, lambda: compiled(**inputs))
