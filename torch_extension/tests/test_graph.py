# SPDX-License-Identifier: Apache-2.0
"""Trace the complete graph on Meta tensors without CANN or torch-npu."""

import pytest
import torch

from lora_aclnn import graph_ops


@pytest.mark.parametrize("use_fused", [True, False])
def test_meta_fullgraph(use_fused):
    captured = []

    def backend(gm, inputs):
        captured.append(gm)
        return gm.forward

    def pipeline(x, a, b, dest, ids, slots, enabled):
        idx = graph_ops.build_combined_lora_idx(dest, ids, slots, enabled, 4, 2, 2)
        y = x.new_zeros((x.shape[0], 128))
        graph_ops.add_lora(y, x, [a, a], [b, b], idx, [64, 64], 0, 0.5, False, use_fused=use_fused)
        return idx, *torch.ops.lora_aclnn.add_lora_swiglu_quant(y)

    compiled = torch.compile(pipeline, backend=backend, fullgraph=True, dynamic=False)
    x = torch.empty((6, 32), device="meta", dtype=torch.float16)
    a, b = x.new_empty((4, 1, 8, 32)), x.new_empty((4, 1, 64, 8))
    pairs = x.new_empty((3, 2), dtype=torch.int32)
    slots = x.new_empty((2,), dtype=torch.long)
    idx, act, quant, scale = compiled(x, a, b, pairs, pairs, slots, slots)
    assert idx.shape == (6,) and idx.dtype == torch.long
    assert act.shape == quant.shape == (6, 64)
    assert act.dtype == x.dtype and quant.dtype == torch.int8
    assert scale.shape == (6,) and scale.dtype == torch.float32
    assert len(captured) == 1
    names = [str(node.target) for node in captured[0].graph.nodes if str(node.target).startswith("lora_aclnn.")]
    assert names == ["lora_aclnn.build_combined_lora_idx", "lora_aclnn.add_lora", "lora_aclnn.add_lora_swiglu_quant"]
    assert all("sort" not in str(node.target) for node in captured[0].graph.nodes)


def test_split_projection_meta():
    x = torch.empty((5, 32), device="meta", dtype=torch.bfloat16)
    a = [x.new_empty((4, 8, 32)), x.new_empty((4, 1, 16, 32))]
    b = [x.new_empty((4, 32, 8)), x.new_empty((4, 1, 64, 16))]
    slots = x.new_empty((3,), dtype=torch.int32)
    xs = graph_ops.add_lora_shrink(x, a, slots, 1.0)
    assert [t.shape for t in xs] == [(5, 8), (5, 16)]
    assert all(t.dtype == torch.float32 for t in xs)
    assert graph_ops.shrink(xs, x, a, slots, 0.5) is None
    assert graph_ops.expand(x.new_empty((5, 100)), xs, b, slots, [32, 64], 3, True) is None
    assert graph_ops.add_lora_shrink(x, [], slots, 1.0) == []


def test_token_padding_and_clipping():
    indices = torch.tensor([1, 0, -1], dtype=torch.int32)
    assert graph_ops.token_indices(indices, 5).tolist() == [1, 0, -1, -1, -1]
    assert graph_ops.token_indices(indices, 1).tolist() == [1]


def test_segmented_projection_meta():
    captured = []

    def backend(gm, inputs):
        captured.append(gm)
        return gm.forward

    def pipeline(x, a, b, slots, lengths):
        z = x.new_zeros((x.shape[0], a.shape[-2]), dtype=torch.float32)
        y = x.new_zeros((x.shape[0], 32))
        graph_ops.sgmv_shrink(x, a, slots, lengths, z, 0.25)
        return graph_ops.sgmv_expand(z, b, slots, lengths, y, 3, 16)

    x = torch.empty((12, 32), device="meta", dtype=torch.float16)
    a, b = x.new_empty((2, 8, 32)), x.new_empty((2, 16, 8))
    slots = x.new_empty((3,), dtype=torch.int64)
    compiled = torch.compile(pipeline, backend=backend, fullgraph=True, dynamic=False)
    y = compiled(x, a, b, slots, slots.clone())
    assert y.shape == (12, 32) and y.dtype == x.dtype
    assert len(captured) == 1
    names = [str(n.target) for n in captured[0].graph.nodes if str(n.target).startswith("lora_aclnn.")]
    assert names == ["lora_aclnn.sgmv_shrink", "lora_aclnn.sgmv_expand"]
