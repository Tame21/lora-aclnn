# SPDX-License-Identifier: Apache-2.0
"""Small, hand-computed CPU examples for the accuracy oracle."""

import math

import pytest
import torch
from tools.lora_cases import ADD_EXPAND, ADD_SHRINK, ADD_SHRINK_OUT, Case, make_inputs
from tools.lora_reference import reference
from tools.lora_validation import compare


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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_split_shrink_and_expand_with_short_indices(dtype):
    x = torch.ones(4, 16, dtype=dtype)
    a = [x.new_ones((1, 2, 16)), x.new_full((1, 1, 4, 16), -0.5)]
    slots = torch.tensor([0, 1, -1], dtype=torch.int32)
    buffers = [torch.full((4, 2), 7.0), torch.full((4, 4), 9.0)]
    args = (x, a, slots, -0.5)
    new = reference(ADD_SHRINK, args)
    reused = reference(ADD_SHRINK_OUT, (buffers, *args))
    assert list(new) == list(reused) == ["y0", "y1"]
    for i, (rank, value, sentinel) in enumerate(((2, -8, 7), (4, 4, 9))):
        key = f"y{i}"
        assert new[key].dtype == reused[key].dtype == torch.float32
        assert new[key].tolist() == [[value] * rank] + [[0] * rank] * 3
        assert reused[key].tolist() == [[value] * rank] + [[sentinel] * rank] * 3
        assert (buffers[i] == sentinel).all()

    y = x.new_full((4, 11), 3)
    b = [x.new_ones((1, 3, 2)), x.new_ones((1, 1, 5, 4))]
    for add in (True, False):
        out = reference(ADD_EXPAND, (y, list(reused.values()), b, slots, [3, 5], 1, add))["y"]
        base = 3 if add else 0
        assert out[0].tolist() == [3] + [base - 16] * 3 + [base + 16] * 5 + [3, 3]
        assert out[1:].tolist() == [[3] + [base] * 8 + [3, 3]] * 3
        assert (y == 3).all()


@pytest.mark.parametrize("op", [ADD_SHRINK, ADD_SHRINK_OUT, ADD_EXPAND])
def test_split_inactive_rows_are_exact(op):
    case = Case(op, "fp16", 7, 8, (32, 32), offset=3, tail=5, add=False)
    args = make_inputs(case, 2026)
    expected = reference(op, args)
    got = {k: v.clone() for k, v in expected.items()}
    key = "y" if op == ADD_EXPAND else "y1"
    # The last ID is missing. A difference smaller than the numeric tolerance
    # must still be flagged here, even on a non-leading shrink slice.
    got[key][-1, 4] += 1e-5
    checks = compare(case, args, expected, got)
    assert checks[key]["failed"] == 1
    assert sum(c["failed"] for c in checks.values()) == 1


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
