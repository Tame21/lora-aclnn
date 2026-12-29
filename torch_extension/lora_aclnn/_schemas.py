# SPDX-License-Identifier: Apache-2.0
"""Graph-visible schemas and fake kernels for the primitive and composite calls."""

import torch

_lib = torch.library.Library("lora_aclnn", "DEF")
_lib.define("bgmv_shrink(Tensor x, Tensor weight, Tensor indices, Tensor(a!) y, float scale) -> ()")
_lib.define(
    "bgmv_expand_(Tensor x, Tensor weight, Tensor indices, Tensor(a!) y, int slice_offset, int slice_size) -> ()"
)
_lib.define("sgmv_shrink(Tensor x, Tensor weight, Tensor indices, Tensor seq_len, Tensor(a!) y, float scale) -> ()")
_lib.define(
    "sgmv_expand(Tensor x, Tensor weight, Tensor indices, Tensor seq_len, Tensor(a!) y, "
    "int slice_offset, int slice_size) -> ()"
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

# A composite has one dispatcher entry even when it schedules multiple kernels.
_lib.define(
    "add_lora(Tensor(a!) y, Tensor x, Tensor[] a, Tensor[] b, Tensor indices, int[] widths, "
    "int offset, float scale, bool add_inputs, bool use_fused=True, Tensor? seq_len=None) -> ()"
)
_lib.define(
    "add_lora_shrink(Tensor x, Tensor[] weights, Tensor indices, float scale, Tensor? seq_len=None) -> Tensor[]"
)
_lib.define(
    "add_lora_shrink.out(Tensor(a!)[] outputs, Tensor x, Tensor[] weights, Tensor indices, "
    "float scale, Tensor? seq_len=None) -> ()"
)
_lib.define(
    "add_lora_expand(Tensor(a!) y, Tensor[] xs, Tensor[] weights, Tensor indices, int[] widths, "
    "int offset, bool add_inputs, Tensor? seq_len=None) -> ()"
)
_lib.define(
    "build_combined_lora_idx(Tensor dest, Tensor topk_ids, Tensor lora_indices, Tensor adapter_enabled, "
    "int first_expert_idx, int num_experts, int top_k) -> Tensor"
)


@torch.library.register_fake("lora_aclnn::add_lora_shrink")
def _slice_outputs(x, weights, indices, scale, seq_len=None):
    return [x.new_empty((x.shape[0], w.shape[-2]), dtype=torch.float32) for w in weights]


@torch.library.register_fake("lora_aclnn::build_combined_lora_idx")
def _combined_indices(dest, topk_ids, lora_indices, adapter_enabled, first_expert_idx, num_experts, top_k):
    return dest.new_empty((dest.numel(),), dtype=torch.long)


@torch.library.register_fake("lora_aclnn::add_lora")
@torch.library.register_fake("lora_aclnn::add_lora_shrink.out")
@torch.library.register_fake("lora_aclnn::add_lora_expand")
@torch.library.register_fake("lora_aclnn::bgmv_shrink")
@torch.library.register_fake("lora_aclnn::bgmv_expand_")
@torch.library.register_fake("lora_aclnn::sgmv_shrink")
@torch.library.register_fake("lora_aclnn::sgmv_expand")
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
