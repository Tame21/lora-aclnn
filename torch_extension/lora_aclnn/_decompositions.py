# SPDX-License-Identifier: Apache-2.0
"""Static-shape LoRA decompositions for TorchAir GE, traced before functionalization."""

import torch
import torch.nn.functional as F


def token_indices(indices: torch.Tensor, rows: int) -> torch.Tensor:
    if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("LoRA indices must be a 1D int32 or int64 tensor")
    indices = indices[:rows].long().contiguous()
    if indices.shape[0] < rows:
        indices = F.pad(indices, (0, rows - indices.shape[0]), value=-1)
    return indices


def build_combined_lora_idx(dest, topk_ids, lora_indices, adapter_enabled, first_expert_idx, num_experts, top_k):
    dest = dest.reshape(-1).contiguous()
    topk_ids = topk_ids.reshape(-1).contiguous()
    if dest.dtype not in (torch.int32, torch.int64) or topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected int32 or int64 routing pairs")
    if top_k <= 0 or num_experts <= 0 or dest.numel() != topk_ids.numel() or dest.numel() % top_k:
        raise ValueError("Invalid expert counts or pair counts for LoRA routing")
    if dest.numel() > 2**24:
        raise ValueError("FP32 routing keys support at most 2**24 pairs")
    if dest.numel() == 0 or lora_indices.numel() == 0 or adapter_enabled.numel() == 0:
        return torch.full_like(dest, -1, dtype=torch.long)
    keys = dest.float()
    inv = torch.argsort(keys.masked_fill(keys < 0, dest.numel()))
    return torch.ops.lora_aclnn.combined_lora_idx_finalize(
        dest,
        topk_ids,
        lora_indices.reshape(-1).long().contiguous(),
        adapter_enabled.reshape(-1).int().contiguous(),
        inv,
        first_expert_idx,
        num_experts,
        top_k,
    )


def _check_matrix(x):
    if x.ndim != 2 or x.dtype not in (torch.float16, torch.bfloat16) or x.shape[1] <= 0:
        raise ValueError("Expected an fp16 or bf16 matrix")


def _check_weight(w, matrix):
    if (
        w.dtype != matrix.dtype
        or w.device != matrix.device
        or (w.ndim != 3 and not (w.ndim == 4 and w.shape[1] == 1))
        or w.shape[0] <= 0
    ):
        raise ValueError("Expected weights [slots, (1,) rows, cols] matching the matrix")


def _check_output(y, widths, offset):
    _check_matrix(y)
    if not y.is_contiguous() or offset < 0 or any(w <= 0 for w in widths) or offset + sum(widths) > y.shape[1]:
        raise ValueError("Expected contiguous output with valid LoRA slices")


def _shrink(x, weights, idx, scale, outputs=None):
    if outputs is None:
        # Independent buffers avoid aliasing between slices during functionalization.
        outputs = [x.new_zeros((x.shape[0], w.shape[-2]), dtype=torch.float32) for w in weights]
    for a, out in zip(weights, outputs):
        torch.ops.lora_aclnn.bgmv_shrink(x, a.contiguous(), idx, out, scale)
    return outputs


def _expand(y, xs, weights, idx, widths, offset, add_inputs):
    if not add_inputs:
        y.narrow(1, offset, sum(widths)).zero_()
    for x, b, width in zip(xs, weights, widths):
        torch.ops.lora_aclnn.bgmv_expand_(x.contiguous(), b.contiguous(), idx, y, offset, width)
        offset += width


def _check_shrink(x, weights):
    _check_matrix(x)
    for a in weights:
        _check_weight(a, x)
        if a.shape[-1] != x.shape[1] or not 0 < a.shape[-2] <= 64 or a.shape[-2] >= x.shape[1]:
            raise ValueError("Invalid BGMV shrink dimensions")


def add_lora_shrink(x, weights, indices, scale):
    _check_shrink(x, weights)
    return _shrink(x.contiguous(), weights, token_indices(indices, x.shape[0]), scale)


def shrink(outputs, x, weights, indices, scale):
    _check_shrink(x, weights)
    if len(outputs) != len(weights):
        raise ValueError("Expected one output per weight")
    for out, a in zip(outputs, weights):
        if (
            out.device != x.device
            or not out.is_contiguous()
            or out.dtype != torch.float32
            or out.shape != (x.shape[0], a.shape[-2])
        ):
            raise ValueError("Expected contiguous FP32 outputs [tokens, rank]")
    _shrink(x.contiguous(), weights, token_indices(indices, x.shape[0]), scale, outputs)


def add_lora_expand(y, xs, weights, indices, widths, offset, add_inputs):
    _check_output(y, widths, offset)
    if not (len(xs) == len(weights) == len(widths)):
        raise ValueError("Expected matching inputs, weights and slice counts")
    for x, b, width in zip(xs, weights, widths):
        _check_weight(b, y)
        rank = b.shape[-1]
        if (
            x.dtype != torch.float32
            or x.shape != (y.shape[0], rank)
            or rank not in (1, 2, 4, 8, 16, 32, 64)
            or rank > width
            or b.shape[-2] != width
        ):
            raise ValueError("Invalid BGMV expand dimensions or dtype")
    if weights and y.shape[0]:
        _expand(y, xs, weights, token_indices(indices, y.shape[0]), widths, offset, add_inputs)


def _four_weights(weights):
    return tuple(weights) + (weights[0],) * (4 - len(weights))


def add_lora(y, x, a, b, indices, widths, offset, scale, add_inputs, use_fused=True):
    _check_matrix(x)
    _check_output(y, widths, offset)
    if not (len(a) == len(b) == len(widths)) or x.dtype != y.dtype or x.shape[0] != y.shape[0]:
        raise ValueError("Expected matching A/B slices, batch and dtype")
    if not a or x.shape[0] == 0:
        return
    rank = a[0].shape[-2]
    for ai, bi, width in zip(a, b, widths):
        _check_weight(ai, x)
        _check_weight(bi, y)
        if (
            ai.shape[-2:] != (rank, x.shape[1])
            or bi.shape[-2:] != (width, rank)
            or ai.shape[0] != a[0].shape[0]
            or bi.shape[0] != ai.shape[0]
        ):
            raise ValueError("Incompatible LoRA weights or output width")
    x = x.contiguous()
    idx = token_indices(indices, x.shape[0])
    if (
        use_fused
        and len(a) <= 4
        and offset == 0
        and rank in (8, 16, 32, 64)
        and x.shape[1] % 16 == 0
        and y.shape[1] % 16 == 0
        and all(w % 16 == 0 for w in widths)
    ):
        wa = _four_weights([w.contiguous() for w in a])
        wb = _four_weights([w.contiguous() for w in b])
        z1 = torch.ops.lora_aclnn.lora_shrink_fused(x, *wa, idx, len(a), scale)
        torch.ops.lora_aclnn.lora_expand_fused(z1, *wb, idx, y, add_inputs)
        return
    if rank not in (1, 2, 4, 8, 16, 32, 64) or rank >= x.shape[1] or any(w < rank for w in widths):
        raise ValueError("BGMV requires rank in {1,2,4,8,16,32,64}, rank < input width and rank <= each slice")
    buffers = _shrink(x, a, idx, scale)
    _expand(y, buffers, b, idx, widths, offset, add_inputs)
