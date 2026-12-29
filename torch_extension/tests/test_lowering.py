# SPDX-License-Identifier: Apache-2.0
"""Run the GE backend's pre-AOT rewrite against PyTorch on CPU, without TorchAir."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd

from lora_aclnn import ge_converters, get_lora_ge_backend, graph_ops


@pytest.fixture(scope="module")
def primitives():
    # Tiny CPU kernels make each slice distinguishable. No CPU implementation
    # of the composites is installed, so an unlowered call fails immediately.
    lib = torch.library.Library("lora_aclnn", "IMPL", "CPU")

    def finalize(dest, topk_ids, lora_indices, adapter_enabled, inv, first_expert_idx, num_experts, top_k):
        return torch.where(dest[inv] < 0, -1, lora_indices[inv // top_k])

    def shrink(x, weight, indices, y, scale):
        active = indices >= 0
        y[active] = (x[active].float() @ weight[0].float().T) * scale

    def expand(x, weight, indices, y, slice_offset, slice_size):
        active = indices >= 0
        y.narrow(1, slice_offset, slice_size)[active] += (x[active] @ weight[0].float().T).to(y.dtype)

    def fused_shrink(x, wa0, wa1, wa2, wa3, indices, num_slices, scale):
        assert num_slices == 2
        z = torch.zeros((2, x.shape[0], wa0.shape[-2]))
        shrink(x, wa0, indices, z[0], scale)
        shrink(x, wa1, indices, z[1], scale)
        return z

    def fused_expand(z1, wb0, wb1, wb2, wb3, indices, y, add_inputs):
        assert not add_inputs
        y[:, :32].zero_()
        expand(z1[0], wb0, indices, y, 0, 16)
        expand(z1[1], wb1, indices, y, 16, 16)

    lib.impl("combined_lora_idx_finalize", finalize)
    lib.impl("bgmv_shrink", shrink)
    lib.impl("bgmv_expand_", expand)
    lib.impl("lora_shrink_fused", fused_shrink)
    lib.impl("lora_expand_fused", fused_expand)
    yield lib


@pytest.mark.parametrize("path", ["fused", "offset", "split", "preallocated", "implicit_out"])
@torch.inference_mode()
def test_ge_composites_before_aot(monkeypatch, primitives, path):
    captured = []

    def compiler(gm, inputs):
        captured.append(gm)
        return gm.forward

    def get_npu_backend(compiler_config):
        assert compiler_config == "test"
        return aot_autograd(fw_compiler=compiler)

    monkeypatch.setattr(ge_converters, "register_lora_ge_converters", lambda: True)
    monkeypatch.setitem(sys.modules, "torchair", SimpleNamespace(get_npu_backend=get_npu_backend))
    backend = get_lora_ge_backend(compiler_config="test")
    offset = 0 if path == "fused" else 3

    def pipeline(y, x, a, b, dest, ids, slots, enabled):
        idx = graph_ops.build_combined_lora_idx(dest, ids, slots, enabled, 0, 1, 1)
        if path in ("preallocated", "implicit_out"):
            xs = [x.new_full((3, 8), 9, dtype=torch.float32) for _ in a]
            if path == "preallocated":
                graph_ops.shrink(xs, x, a, idx, 0.5)
            else:
                torch.ops.lora_aclnn.add_lora_shrink(xs, x, a, idx, 0.5)
            graph_ops.expand(y, xs, b, idx, [16, 16], offset, False)
            return idx, xs[0]
        if path == "split":
            xs = torch.ops.lora_aclnn.add_lora_shrink.default(x, a, idx, 0.5)
            graph_ops.add_lora_expand(y, xs, b, idx, [16, 16], offset, False)
        else:
            torch.ops.lora_aclnn.add_lora.default(y, x, a, b, idx, [16, 16], offset, 0.5, False)
        return idx, y

    compiled = torch.compile(pipeline, backend=backend, fullgraph=True, dynamic=False)
    x = torch.full((3, 32), 1 / 32, dtype=torch.float16)
    a = [x.new_ones((1, 8, 32)), x.new_full((1, 8, 32), -2)]
    b = [x.new_full((1, 16, 8), 1 / 8), x.new_full((1, 16, 8), 1 / 4)]
    dest = torch.tensor([1, -1, 0], dtype=torch.int32)
    for slots, expected in (([0, 0, -1], [-1, 0, -1]), ([-1, 0, 0], [0, -1, -1])):
        y = x.new_full((3, 48), 7)
        idx, out = compiled(y, x, a, b, dest, torch.zeros_like(dest), torch.tensor(slots), torch.ones(1))
        assert idx.tolist() == expected
        # Check the caller's storage after AOT has functionalized both writes.
        target = torch.full_like(y, 7)
        target[:, offset : offset + 32] = 0
        target[idx >= 0, offset : offset + 16] = 0.5
        target[idx >= 0, offset + 16 : offset + 32] = -2
        torch.testing.assert_close(y, target)
        if path in ("preallocated", "implicit_out"):
            assert (out[idx < 0] == 9).all()
    assert len(captured) == 1
    code = captured[0].code
    assert "lora_aclnn.combined_lora_idx_finalize" in code and "sort" in code
    assert "lora_aclnn.add_lora" not in code
    if path == "fused":
        assert "lora_aclnn.lora_shrink_fused" in code and "lora_aclnn.lora_expand_fused" in code
    else:
        assert code.count("lora_aclnn.bgmv_expand_") == code.count("lora_aclnn.bgmv_shrink") == 2
