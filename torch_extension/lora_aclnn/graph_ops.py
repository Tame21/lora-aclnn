# SPDX-License-Identifier: Apache-2.0
"""Tensor-only LoRA decode paths for Ascend 910B FX and TorchAir graphs.

Select the graph variant before capture. Slot numbers, disabled adapters and
routing permutations remain device data so they can change between replays.
"""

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
    """Keep sorting visible to FX. Only the post-sort gather is an Ascend IR op."""
    dest = dest.reshape(-1).contiguous()
    topk_ids = topk_ids.reshape(-1).contiguous()
    if top_k <= 0 or num_experts <= 0 or dest.numel() != topk_ids.numel() or dest.numel() % top_k:
        raise ValueError("Invalid expert counts or pair counts for LoRA routing")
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


def shrink(outputs, x, weights, indices, scale):
    """One float32 result per slice. Callers initialize skipped rows."""
    idx = token_indices(indices, x.shape[0])
    for i, a in enumerate(weights):
        torch.ops.lora_aclnn.bgmv_shrink(x, a, idx, outputs[i], scale)


def expand(y, xs, weights, indices, widths, offset, add_inputs):
    """The ref-only operator makes the mutation visible to functionalization."""
    idx = token_indices(indices, y.shape[0])
    if not add_inputs:
        y.narrow(1, offset, sum(widths)).zero_()
    for i, b in enumerate(weights):
        torch.ops.lora_aclnn.bgmv_expand_(xs[i], b, idx, y, offset, widths[i])
        offset += widths[i]


def _four_weights(weights):
    # Fused kernels ignore slots at or beyond the actual slice count.
    return tuple(weights) + (weights[0],) * (4 - len(weights))


def add_lora(y, x, a, b, indices, widths, offset, scale, add_inputs, *, use_fused=True):
    """Trace a decode projection without consulting request-dependent CPU flags."""
    if not (len(a) == len(b) == len(widths)):
        raise ValueError("Expected matching A, B and output slice counts")
    if x.ndim != 2 or y.ndim != 2 or x.dtype not in (torch.float16, torch.bfloat16) or y.dtype != x.dtype:
        raise ValueError("Expected matching fp16 or bf16 matrices")
    if not y.is_contiguous():
        raise ValueError("Expected a contiguous output matrix")
    if not a or x.shape[0] == 0:
        return
    rank = a[0].shape[-2]
    if offset < 0 or offset + sum(widths) > y.shape[1] or x.shape[0] != y.shape[0]:
        raise ValueError("Invalid LoRA batch or output slice")
    for ai, bi, width in zip(a, b, widths):
        if (
            width <= 0
            or ai.dtype != x.dtype
            or bi.dtype != x.dtype
            or ai.shape[-2:] != (rank, x.shape[1])
            or bi.shape[-2:] != (width, rank)
            or ai.shape[0] != a[0].shape[0]
            or bi.shape[0] != ai.shape[0]
            or (ai.ndim != 3 and not (ai.ndim == 4 and ai.shape[1] == 1))
            or (bi.ndim != 3 and not (bi.ndim == 4 and bi.shape[1] == 1))
        ):
            raise ValueError("Incompatible LoRA weights or output width")
    x = x.contiguous()
    a = tuple(w.contiguous() for w in a)
    b = tuple(w.contiguous() for w in b)
    if (
        use_fused
        and len(a) <= 4
        and offset == 0
        and rank in (8, 16, 32, 64)
        and x.shape[1] % 16 == 0
        and y.shape[1] % 16 == 0
        and all(w % 16 == 0 for w in widths)
    ):
        idx = token_indices(indices, x.shape[0])
        z1 = torch.ops.lora_aclnn.lora_shrink_fused(x, *_four_weights(a), idx, len(a), scale)
        torch.ops.lora_aclnn.lora_expand_fused(z1, *_four_weights(b), idx, y, add_inputs)
        return
    if rank not in (1, 2, 4, 8, 16, 32, 64) or rank >= x.shape[1] or any(w < rank for w in widths):
        raise ValueError("BGMV requires rank in {1,2,4,8,16,32,64}, rank < input width and rank <= each slice")
    # Independent buffers avoid aliasing between slices during AOT functionalization.
    buffers = [x.new_zeros((x.shape[0], rank), dtype=torch.float32) for _ in a]
    shrink(buffers, x, a, indices, scale)
    expand(y, buffers, b, indices, widths, offset, add_inputs)
