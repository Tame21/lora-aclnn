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
    projections = (
        ["lora_aclnn.lora_shrink_fused", "lora_aclnn.lora_expand_fused"]
        if use_fused
        else ["lora_aclnn.bgmv_shrink"] * 2 + ["lora_aclnn.bgmv_expand_"] * 2
    )
    assert names == ["lora_aclnn.combined_lora_idx_finalize", *projections, "lora_aclnn.add_lora_swiglu_quant"]


def test_token_padding_and_clipping():
    indices = torch.tensor([1, 0, -1], dtype=torch.int32)
    assert graph_ops.token_indices(indices, 5).tolist() == [1, 0, -1, -1, -1]
    assert graph_ops.token_indices(indices, 1).tolist() == [1]
