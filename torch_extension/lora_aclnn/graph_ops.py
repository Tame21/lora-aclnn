# SPDX-License-Identifier: Apache-2.0
"""PyTorch entry points for LoRA decode on Ascend 910B."""

import torch

from ._decompositions import token_indices as token_indices


def build_combined_lora_idx(dest, topk_ids, lora_indices, adapter_enabled, first_expert_idx, num_experts, top_k):
    """Sort routing pairs and compute the adapter/expert indices on the current stream."""
    return torch.ops.lora_aclnn.build_combined_lora_idx(
        dest, topk_ids, lora_indices, adapter_enabled, first_expert_idx, num_experts, top_k
    )


def add_lora_shrink(x, weights, indices, scale):
    """Allocate one FP32 matrix per slice. Inactive rows are zero."""
    return torch.ops.lora_aclnn.add_lora_shrink(x, weights, indices, scale)


def shrink(outputs, x, weights, indices, scale):
    """Write preallocated FP32 buffers, leaving inactive rows unchanged."""
    torch.ops.lora_aclnn.add_lora_shrink.out(outputs, x, weights, indices, scale)


def add_lora_expand(y, xs, weights, indices, widths, offset, add_inputs):
    """Expand FP32 slices into the requested columns of y."""
    torch.ops.lora_aclnn.add_lora_expand(y, xs, weights, indices, widths, offset, add_inputs)


# Compatibility with the original pre-split Python API.
expand = add_lora_expand


def add_lora(y, x, a, b, indices, widths, offset, scale, add_inputs, *, use_fused=True):
    """Apply the whole projection in one dispatcher call, updating y in place."""
    torch.ops.lora_aclnn.add_lora(y, x, a, b, indices, widths, offset, scale, add_inputs, use_fused)
