# SPDX-License-Identifier: Apache-2.0
"""Check the complete output, including regions that should not be written."""

import torch

from .lora_cases import (
    ADD_SHRINK,
    ADD_SHRINK_OUT,
    BUILD_INDEX,
    FUSED_A,
    INDEX,
    QUANT,
    SGMV_SHRINK,
    SHRINK,
    SLOT_INPUT,
    Case,
)
from .lora_reference import token_slots

# Absolute and relative tolerances after rounding the CPU result to the output dtype.
TOLERANCES = {torch.float32: (1e-4, 1e-4), torch.float16: (2e-3, 2e-3), torch.bfloat16: (1e-2, 1e-2)}


def _exact_mask(case, args, key, expected):
    """Build a mask for sentinels, padding, zero rows and untouched columns."""
    if case.op in (INDEX, BUILD_INDEX):
        return True
    if case.op == QUANT:
        zero = expected["scale"] == 0
        return zero if key == "scale" else zero[:, None]
    lengths = args[case.seq_len_input] if case.seq_len_input is not None else None
    slots = token_slots(args[SLOT_INPUT[case.op]], lengths, case.tokens)
    if slots.numel() < case.tokens:
        slots = torch.nn.functional.pad(slots, (0, case.tokens - slots.numel()), value=-1)
    inactive = (slots < 0) | (slots >= case.slots)
    if case.op == FUSED_A:
        return inactive[None, :, None]
    if case.op in (SHRINK, SGMV_SHRINK, ADD_SHRINK, ADD_SHRINK_OUT):
        return inactive[:, None]
    columns = torch.arange(expected[key].size(1))
    return inactive[:, None] | (columns < case.offset) | (columns >= case.offset + sum(case.widths))


def compare(case: Case, args: tuple, expected: dict, actual: dict):
    """Return JSON-compatible per-output diagnostics. A single invalid float fails."""
    if expected.keys() != actual.keys():
        raise ValueError(f"Expected {list(expected)}, got {list(actual)}")
    checks = {}
    for key, ref in expected.items():
        got = actual[key].cpu()
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise ValueError(f"{key}: got {got.shape} {got.dtype}, expected {ref.shape} {ref.dtype}")
        count = ref.numel()
        extra = {}
        if ref.dtype == torch.int8:
            # The payload of an all-zero activation row is unspecified. Its
            # activation and scale are independently required to be exactly 0.
            active = (expected["scale"] > 0)[:, None].expand_as(ref)
            count = int(active.sum())
            diff = (got.int() - ref.int()).abs().masked_fill(~active, 0)
            fraction = int((diff != 0).sum()) / max(1, count)
            bad = diff > 1
            if fraction > 0.02:
                bad |= diff != 0
            extra["mismatch_fraction"] = fraction
        elif ref.dtype == torch.int64:
            bad = got != ref  # Never compare integer IDs via float conversion.
            diff = (got.double() - ref.double()).abs()
        else:
            atol, rtol = (1e-7, 1e-3) if key == "scale" else TOLERANCES[ref.dtype]
            diff = (got.float() - ref.float()).abs()
            exact = _exact_mask(case, args, key, expected)
            bad = ~torch.isfinite(diff) | (diff > atol + rtol * ref.float().abs()) | (exact & (got != ref))
            extra.update(atol=atol, rtol=rtol)
        failed = int(bad.sum())
        finite = torch.isfinite(diff).all().item()
        if failed:
            flat = int(bad.flatten().int().argmax())
            extra.update(
                first_flat_index=flat, actual=str(got.flatten()[flat].item()), expected=str(ref.flatten()[flat].item())
            )
        checks[key] = {
            "passed": failed == 0,
            "checked": count,
            "failed": failed,
            "max_abs": float(diff.max()) if finite else None,
            "mean_abs": float(diff.double().sum()) / max(1, count) if finite else None,
            **extra,
        }
    return checks
