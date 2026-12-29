# SPDX-License-Identifier: Apache-2.0
"""Small, hand-computed CPU examples for the accuracy oracle."""

import math

import pytest
import torch
from tools.lora_reference import reference


def test_bgmv_preserves_skipped_rows_and_neighbor_columns():
    x = torch.ones(4, 16, dtype=torch.bfloat16)
    w = torch.stack((x, x * 2)).unsqueeze(1)
    slots = torch.tensor([1, -1, 0, 2])
    initial = torch.full((4, 4), 7.0)
    z = reference("bgmv_shrink", (x, w, slots, initial, -0.5))["y"]
    assert z.dtype == torch.float32
    assert z.tolist() == [[-16] * 4, [7] * 4, [-8] * 4, [7] * 4]
    assert (initial == 7).all()

    base = x.new_full((4, 10), -3)
    b = x.new_ones((2, 5, 4))
    out = reference("bgmv_expand", (z, b, slots, base, 2, 5))["y"]
    assert out.dtype == base.dtype
    assert out.tolist() == [[-3] * 2 + [v] * 5 + [-3] * 3 for v in (-67, -3, -35, -3)]
    assert (base == -3).all()


@pytest.mark.parametrize("add_inputs", [True, False])
def test_fused_two_slices_preserve_padding(add_inputs):
    x = torch.ones(3, 16, dtype=torch.float16)
    a = x.new_ones((1, 8, 16))
    slots = torch.tensor([0, 1, -1])
    z = reference("lora_shrink_fused", (x, a, -a, a, a, slots, 2, 0.5))["z1"]
    assert z.shape == (2, 3, 8) and z.dtype == torch.float32
    assert (z[0, 0] == 8).all() and (z[1, 0] == -8).all() and (z[:, 1:] == 0).all()
    base = x.new_full((3, 64), 5)
    b1 = x.new_ones((1, 16, 8))
    b2 = x.new_full((1, 32, 8), 0.5)
    out = reference("lora_expand_fused", (z, b1, b2, b1, b1, slots, base, add_inputs))["y"]
    bias = 5 if add_inputs else 0
    assert out[0].tolist() == [bias + 64] * 16 + [bias - 32] * 32 + [5] * 16
    assert (out[1:, :48] == bias).all() and (out[:, 48:] == 5).all()
    assert (base == 5).all()
    # Nonzero offset and one missing ID should shift the same two projections.
    args = (base, x, [a, -a], [b1, b2], slots[:2].int(), [16, 32], 3, 0.5, add_inputs, True)
    torch.testing.assert_close(reference("add_lora", args)["y"], out.roll(3, dims=1))
    assert (base == 5).all()


def test_swiglu_limit_zero_row_and_fp16_rounding():
    gate_up = torch.zeros(2, 128, dtype=torch.float16)
    gate_up[0, :64] = 2
    gate_up[0, 64:67] = torch.tensor([2.0, 0.0827, -2.0])
    delta = torch.zeros_like(gate_up)
    delta[0, 67] = 0.25
    outputs = reference("add_lora_swiglu_quant", (gate_up, delta, 1.0))
    peak = 1 / (1 + math.exp(-1))
    torch.testing.assert_close(outputs["scale"], torch.tensor([peak / 127, 0.0]))
    assert outputs["act"].dtype == torch.float16 and outputs["y"].dtype == torch.int8
    # 127 * fp16(0.0827) = 10.5032..., rounded first to 10.5 and then to even.
    assert outputs["y"][0, :4].tolist() == [127, 10, -127, 32]
    assert (outputs["act"][1] == 0).all()
    assert (outputs["y"][1].float() * outputs["scale"][1] == 0).all()


def test_combined_indices_apply_permutation_and_filter_inactive_pairs():
    dest = torch.tensor([2, 0, 1, 3, 4, 5, 6, 7, 8, -1, 9, 10], dtype=torch.int32)
    ids = torch.tensor([4, 5] * 4 + [6, 4, 4, 5])
    slots = torch.tensor([1, 0, -1, 2, 1])  # Last token is padding.
    enabled = torch.tensor([0, 1], dtype=torch.int32)
    inv = torch.tensor([1, 2, 0, 3, 4, 5, 6, 7, 8, 10, 11, 9])
    args = (dest, ids, slots, enabled, inv, 4, 2, 2)
    out = reference("combined_lora_idx_finalize", args)["out"]
    assert out.dtype == torch.long and out.tolist() == [3, -1, 2] + [-1] * 9
    build_args = (dest.view(-1, 2), ids.view(-1, 2), slots, enabled, 4, 2, 2)
    torch.testing.assert_close(reference("build_combined_lora_idx", build_args)["out"], out)
    inv[:3] = torch.tensor([-1, -1, dest.numel()])
    assert (reference("combined_lora_idx_finalize", args)["out"] == -1).all()
