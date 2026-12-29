# SPDX-License-Identifier: Apache-2.0
"""Independent CPU references for LoRA ACLNN calls and their C++ compositions."""

import torch


def token_slots(indices, seq_len, tokens):
    """Expand per-sequence slots on CPU without allocating sum(seq_len) rows."""
    if seq_len is None:
        return indices[:tokens]
    if seq_len.ndim != 1 or indices.shape != seq_len.shape:
        raise ValueError("Expected matching one-dimensional indices and segment lengths")
    # Upper bounds skip empty segments, including repeated prefix sums. Rows
    # past the final segment select the extra disabled slot.
    ends = seq_len.long().clamp(0, tokens).cumsum(0)
    requests = torch.searchsorted(ends, torch.arange(tokens), right=True)
    return torch.cat((indices, indices.new_tensor([-1])))[requests]


def _project(x, weight, indices, out, *, scale=1.0, add=False):
    """Write valid rows in FP32, casting once after scaling or adding the base."""
    # Flatten optional singleton/expert axes. Process one adapter at a time to
    # avoid building a [tokens, output_width, input_width] weight tensor.
    weight = weight.reshape(-1, *weight.shape[-2:])
    for slot in indices.unique().tolist():
        if not 0 <= slot < weight.size(0):
            continue
        matrix = weight[slot].float().T
        rows = (indices == slot).nonzero(as_tuple=True)[0]
        for group in rows.split(256):
            values = x[group].float() @ matrix
            if scale != 1.0:
                values.mul_(scale)
            if add:
                values.add_(out[group].float())
            out[group] = values.to(out.dtype)


def _bgmv_shrink(x, weight, indices, y, scale):
    result = y.clone()
    _project(x, weight, indices, result, scale=scale)
    return {"y": result}


def _bgmv_expand(x, weight, indices, y, slice_offset, slice_size):
    result = y.clone()
    _project(x, weight, indices, result.narrow(1, slice_offset, slice_size), add=True)
    return {"y": result}


def _sgmv_shrink(x, weight, indices, seq_len, y, scale):
    return _bgmv_shrink(x, weight, token_slots(indices, seq_len, x.size(0)), y, scale)


def _sgmv_expand(x, weight, indices, seq_len, y, slice_offset, slice_size):
    return _bgmv_expand(x, weight, token_slots(indices, seq_len, x.size(0)), y, slice_offset, slice_size)


def _lora_shrink_fused(x, wa0, wa1, wa2, wa3, indices, num_slices, scale):
    z1 = x.new_zeros((num_slices, x.size(0), wa0.size(-2)), dtype=torch.float32)
    for i, weight in enumerate((wa0, wa1, wa2, wa3)[:num_slices]):
        _project(x, weight, indices, z1[i], scale=scale)
    return {"z1": z1}


def _lora_expand_fused(z1, wb0, wb1, wb2, wb3, indices, y, add_inputs):
    result = y.clone()
    offset = 0
    for i, weight in enumerate((wb0, wb1, wb2, wb3)[: z1.size(0)]):
        target = result.narrow(1, offset, weight.size(-2))
        if not add_inputs:
            target.zero_()  # Overwrite mode also clears inactive rows in this slice.
        _project(z1[i], weight, indices, target, add=add_inputs)
        offset += target.size(1)
    return {"y": result}


def _add_lora_shrink(x, weights, indices, scale, seq_len=None, *, outputs=None):
    # Missing slot IDs never appear in _project's row groups.
    indices = token_slots(indices, seq_len, x.size(0))
    result = {}
    for i, weight in enumerate(weights):
        if outputs is None:
            z = x.new_zeros((x.size(0), weight.size(-2)), dtype=torch.float32)
        else:
            z = outputs[i].clone()  # Preallocated buffers retain their initial values on inactive rows.
        _project(x, weight, indices, z, scale=scale)
        result[f"y{i}"] = z
    return result


def _add_lora_shrink_out(outputs, x, weights, indices, scale, seq_len=None):
    return _add_lora_shrink(x, weights, indices, scale, seq_len, outputs=outputs)


def _add_lora_expand(y, xs, weights, indices, widths, offset, add_inputs, seq_len=None):
    result = y.clone()
    indices = token_slots(indices, seq_len, y.size(0))
    for z, wb, width in zip(xs, weights, widths, strict=True):
        target = result.narrow(1, offset, width)
        if not add_inputs:
            target.zero_()
        _project(z, wb, indices, target, add=add_inputs)
        offset += width
    return {"y": result}


def _add_lora(y, x, a, b, indices, widths, offset, scale, add_inputs, use_fused=True, seq_len=None):
    indices = token_slots(indices, seq_len, x.size(0))
    buffers = _add_lora_shrink(x, a, indices, scale)
    return _add_lora_expand(y, buffers.values(), b, indices, widths, offset, add_inputs)


def _add_lora_swiglu_quant(gate_up, delta=None, swiglu_limit=0.0):
    merged = gate_up.float()
    if delta is not None:
        merged = merged + delta.float()
    gate, up = merged.chunk(2, dim=1)
    if swiglu_limit > 0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(-swiglu_limit, swiglu_limit)
    act = up * (gate * gate.sigmoid())
    peak = act.abs().amax(dim=1)
    scale = peak * (1.0 / 127)
    # The device uses FP32 activations for quantization and rounds through
    # FP16 even on BF16 input. Zero-scale rows have no defined INT8 payload.
    gain = torch.full_like(peak, 127.0) / peak.masked_fill(peak == 0, 1.0)
    payload = (act * gain[:, None]).half().float().round().to(torch.int8)
    return {"act": act.to(gate_up.dtype), "y": payload, "scale": scale}


def _combined_lora_idx_finalize(
    dest, topk_ids, lora_indices, adapter_enabled, inv, first_expert_idx, num_experts, top_k
):
    out = torch.full_like(dest, -1, dtype=torch.long)
    if not dest.numel() or not lora_indices.numel() or not adapter_enabled.numel():
        return {"out": out}
    # Clamp only for safe gathers. Explicit masks reject padding and invalid IDs.
    pair = inv.clamp(0, dest.numel() - 1)
    token = pair // top_k
    slot = lora_indices[token.clamp_max(lora_indices.numel() - 1)]
    expert = topk_ids[pair].long() - first_expert_idx
    valid = (
        (pair == inv)
        & (dest[pair] >= 0)
        & (token < lora_indices.numel())
        & (slot >= 0)
        & (slot < adapter_enabled.numel())
        & (adapter_enabled[slot.clamp(0, adapter_enabled.numel() - 1)] != 0)
        & (expert >= 0)
        & (expert < num_experts)
    )
    out[valid] = slot[valid] * num_experts + expert[valid]
    return {"out": out}


def _build_combined_lora_idx(dest, topk_ids, lora_indices, adapter_enabled, first_expert_idx, num_experts, top_k):
    dest = dest.flatten()
    inv = torch.argsort(dest.long().masked_fill(dest < 0, dest.numel()))
    return _combined_lora_idx_finalize(
        dest, topk_ids.flatten(), lora_indices, adapter_enabled, inv, first_expert_idx, num_experts, top_k
    )


_REFERENCES = {
    "bgmv_shrink": _bgmv_shrink,
    "bgmv_expand": _bgmv_expand,
    "sgmv_shrink": _sgmv_shrink,
    "sgmv_expand": _sgmv_expand,
    "lora_shrink_fused": _lora_shrink_fused,
    "lora_expand_fused": _lora_expand_fused,
    "add_lora_swiglu_quant": _add_lora_swiglu_quant,
    "combined_lora_idx_finalize": _combined_lora_idx_finalize,
    "add_lora": _add_lora,
    "add_lora_shrink": _add_lora_shrink,
    "add_lora_shrink.out": _add_lora_shrink_out,
    "add_lora_expand": _add_lora_expand,
    "build_combined_lora_idx": _build_combined_lora_idx,
}


@torch.inference_mode()
def reference(op: str, args: tuple) -> dict[str, torch.Tensor]:
    """Evaluate the native schema's positional arguments without changing them."""
    values = (v for arg in args for v in (arg if isinstance(arg, list) else [arg]))
    if any(isinstance(v, torch.Tensor) and v.device.type != "cpu" for v in values):
        raise ValueError("Reference inputs must be CPU tensors")
    return _REFERENCES[op](*args)
