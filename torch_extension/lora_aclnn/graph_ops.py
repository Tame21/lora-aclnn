# SPDX-License-Identifier: Apache-2.0
"""PyTorch entry points for token and sequence LoRA projections on Ascend 910B."""

import torch

from ._decompositions import token_indices as token_indices


def build_combined_lora_idx(dest, topk_ids, lora_indices, adapter_enabled, first_expert_idx, num_experts, top_k):
    """Sort routing pairs and compute the adapter/expert indices on the current stream."""
    return torch.ops.lora_aclnn.build_combined_lora_idx(
        dest, topk_ids, lora_indices, adapter_enabled, first_expert_idx, num_experts, top_k
    )


def sgmv_shrink(x, weight, indices, seq_len, y, scale):
    """Project each sequence into preallocated FP32 rows. Inactive rows keep their values."""
    torch.ops.lora_aclnn.sgmv_shrink(x, weight, indices, seq_len, y, scale)


def sgmv_expand(x, weight, indices, seq_len, y, slice_offset, slice_size):
    """Accumulate the sequence projections into y and return that same tensor."""
    torch.ops.lora_aclnn.sgmv_expand(x, weight, indices, seq_len, y, slice_offset, slice_size)
    return y


def add_lora_shrink(x, weights, indices, scale, seq_len=None):
    """Allocate one FP32 matrix per slice. Inactive rows are zero."""
    return torch.ops.lora_aclnn.add_lora_shrink(x, weights, indices, scale, seq_len)


def shrink(outputs, x, weights, indices, scale, seq_len=None):
    """Write preallocated FP32 buffers, leaving inactive rows unchanged."""
    torch.ops.lora_aclnn.add_lora_shrink.out(outputs, x, weights, indices, scale, seq_len)


def add_lora_expand(y, xs, weights, indices, widths, offset, add_inputs, seq_len=None):
    """Expand FP32 slices into the requested columns of y."""
    torch.ops.lora_aclnn.add_lora_expand(y, xs, weights, indices, widths, offset, add_inputs, seq_len)


# Compatibility with the original pre-split Python API.
expand = add_lora_expand


def add_lora(y, x, a, b, indices, widths, offset, scale, add_inputs, *, use_fused=True, seq_len=None):
    """Update y in place. Supplying seq_len selects SGMV with one LoRA index per sequence."""
    torch.ops.lora_aclnn.add_lora(y, x, a, b, indices, widths, offset, scale, add_inputs, use_fused, seq_len)
