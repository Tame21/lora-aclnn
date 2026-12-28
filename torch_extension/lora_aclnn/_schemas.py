# SPDX-License-Identifier: Apache-2.0
"""Graph-visible schemas and fake kernels. Mutating operators only write y."""

import torch

_lib = torch.library.Library("lora_aclnn", "DEF")
_lib.define("bgmv_shrink(Tensor x, Tensor weight, Tensor indices, Tensor(a!) y, float scale) -> ()")
_lib.define(
    "bgmv_expand_(Tensor x, Tensor weight, Tensor indices, Tensor(a!) y, int slice_offset, int slice_size) -> ()"
)
_lib.define(
    "lora_shrink_fused(Tensor x, Tensor wa0, Tensor wa1, Tensor wa2, Tensor wa3, Tensor indices, "
    "int num_slices, float scale) -> Tensor"
)
_lib.define(
    "lora_expand_fused(Tensor z1, Tensor wb0, Tensor wb1, Tensor wb2, Tensor wb3, Tensor indices, "
    "Tensor(a!) y, bool add_inputs) -> ()"
)
_lib.define(
    "combined_lora_idx_finalize(Tensor dest, Tensor topk_ids, Tensor lora_indices, Tensor adapter_enabled, "
    "Tensor inv, int first_expert_idx, int num_experts, int top_k) -> Tensor"
)
_lib.define(
    "add_lora_swiglu_quant(Tensor gate_up, Tensor? delta=None, float swiglu_limit=0.0) -> "
    "(Tensor act, Tensor y, Tensor scale)"
)


@torch.library.register_fake("lora_aclnn::bgmv_shrink")
@torch.library.register_fake("lora_aclnn::bgmv_expand_")
@torch.library.register_fake("lora_aclnn::lora_expand_fused")
def _inplace(*args, **kwargs):
    return None


@torch.library.register_fake("lora_aclnn::lora_shrink_fused")
def _shrink(x, wa0, wa1, wa2, wa3, indices, num_slices, scale):
    return x.new_empty((num_slices, x.shape[0], wa0.shape[-2]), dtype=torch.float32)


@torch.library.register_fake("lora_aclnn::combined_lora_idx_finalize")
def _indices(dest, topk_ids, lora_indices, adapter_enabled, inv, first_expert_idx, num_experts, top_k):
    return dest.new_empty((dest.numel(),), dtype=torch.long)


@torch.library.register_fake("lora_aclnn::add_lora_swiglu_quant")
def _quant(gate_up, delta=None, swiglu_limit=0.0):
    rows, width = gate_up.shape
    shape = (rows, width // 2)
    return (
        gate_up.new_empty(shape),
        gate_up.new_empty(shape, dtype=torch.int8),
        gate_up.new_empty((rows,), dtype=torch.float32),
    )
