# SPDX-License-Identifier: Apache-2.0
"""Check per-sequence LoRA routing independently of the device implementation."""

import pytest
import torch
from tools import check_package
from tools.lora_cases import (
    EXPAND,
    SGMV_EXPAND,
    SGMV_OPS,
    SGMV_SHRINK,
    SHRINK,
    SLOT_INPUT,
    Case,
    accuracy_cases,
    benchmark_cases,
    make_inputs,
)
from tools.lora_reference import reference, token_slots
from tools.lora_runner import _replay_inputs
from tools.lora_validation import compare


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sgmv_segments_add_and_preserve_sentinels(dtype):
    # The first two and last three active rows use adapter 0. Invalid slots
    # consume their entire segments. A short sum leaves the last row uncovered.
    slots = torch.tensor([0, 1, 0, 1, -1, 2, 0])
    lengths = torch.tensor([2, 0, -3, 1, 2, 1, 3])
    x = torch.ones((10, 4), dtype=dtype)
    a = x.new_ones((2, 1, 2, 4))
    a[1].neg_()
    base = torch.full((10, 2), 7.0)
    z = reference(SGMV_SHRINK, (x, a, slots, lengths, base, 0.5))["y"]
    assert z.tolist() == [[v] * 2 for v in [2, 2, -2, 7, 7, 7, 2, 2, 2, 7]]
    assert (base == 7).all()

    b = x.new_ones((2, 3, 2))
    b[1].fill_(3)
    y = x.new_full((10, 5), 5)
    args = (z, b, slots, lengths, y, 1, 3)
    expected = reference(SGMV_EXPAND, args)
    assert expected["y"].tolist() == [[5, v, v, v, 5] for v in [9, 9, -7, 5, 5, 5, 9, 9, 9, 5]]
    assert (y == 5).all()
    # A one-ULP change in an inactive row or outside the slice must fail.
    corrupted = expected["y"].clone()
    for row, col in ((0, 0), (0, 4), (3, 1), (5, 1), (9, 1)):
        corrupted[row, col] = torch.nextafter(corrupted[row, col], y.new_tensor(6))
    case = Case(SGMV_EXPAND, "fp16" if dtype == torch.float16 else "bf16", 10, 2, (3,), slots=2, offset=1, tail=1)
    assert compare(case, args, expected, {"y": corrupted})["y"]["failed"] == 5


def test_token_slots_boundaries():
    assert token_slots(torch.tensor([0, 1]), torch.tensor([1, 2**63 - 1]), 3).tolist() == [0, 1, 1]
    empty = torch.empty(0, dtype=torch.long)
    assert token_slots(empty, empty, 2).tolist() == [-1, -1]
    with pytest.raises(ValueError, match="matching"):
        token_slots(torch.tensor([0]), empty, 2)


def test_package_requires_both_sgmv_apis(tmp_path, monkeypatch):
    # An older six-op installation must be caught before the first NPU call.
    for file in ("op_api/lib/libcust_opapi.so", "op_proto/proto.so", "op_impl/tiling.so"):
        path = tmp_path / file
        path.parent.mkdir(parents=True)
        path.touch()
    headers = tmp_path / "op_api/include"
    headers.mkdir()
    symbols = []
    monkeypatch.setattr(check_package.subprocess, "check_output", lambda *args, **kwargs: "\n".join(symbols))

    def install(name):
        (headers / f"aclnn_{name}.h").touch()
        func = "aclnn" + "".join(word.capitalize() for word in name.split("_"))
        symbols.extend([f"0000 T {func}GetWorkspaceSize", f"0001 T {func}"])

    for name in set(check_package.OPS) - set(SGMV_OPS):
        install(name)
    with pytest.raises(SystemExit) as missing:
        check_package.check(tmp_path)
    for func in ("aclnnSgmvShrink", "aclnnSgmvExpand"):
        assert func + "GetWorkspaceSize" in str(missing.value)
    for name in SGMV_OPS:
        install(name)
    check_package.check(tmp_path)


def test_benchmark_segments_cover_all_tokens_once():
    lengths = {1: (1,), 11: (3, 3, 3, 2)}
    cases = benchmark_cases(("bf16",), lengths, 8, 32, 2, 4, 64, 2)
    segmented = [c for c in cases if c.seq_len]
    assert len(segmented) == 6
    for case in segmented:
        assert case.seq_len == lengths[case.tokens]
        args = make_inputs(case, 2026)
        ids = token_slots(args[SLOT_INPUT[case.op]], args[case.seq_len_input], case.tokens)
        assert (ids >= 0).all() and (ids < case.slots).all()


def test_all_segments_match_per_token_projections_on_every_replay():
    for case in accuracy_cases(("fp16", "bf16"), True):
        if not case.seq_len:
            continue
        args = make_inputs(case, 2026)
        pos = SLOT_INPUT[case.op]
        for state, current, updated in _replay_inputs(case, args):
            lengths = current[case.seq_len_input]
            slots = current[pos]
            assert slots.shape == lengths.shape and case.seq_len_input in updated
            if state == "changed":
                assert not torch.equal(lengths, args[case.seq_len_input])
            if case.op in SGMV_OPS:
                assert slots.dtype == lengths.dtype == torch.long
            else:
                assert slots.dtype == lengths.dtype == torch.int32
            ids = slots.repeat_interleave(lengths.clamp_min(0))[: case.tokens].long()
            dense = list(current)
            dense[pos] = torch.nn.functional.pad(ids, (0, case.tokens - ids.numel()), value=-1)
            dense.pop(case.seq_len_input)
            token_op = {SGMV_SHRINK: SHRINK, SGMV_EXPAND: EXPAND}.get(case.op, case.op)
            torch.testing.assert_close(reference(case.op, current), reference(token_op, tuple(dense)), rtol=0, atol=0)
