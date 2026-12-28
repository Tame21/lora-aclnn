// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <op_plugin/include/npu_cpp_extension.h>

namespace {
using at::Tensor;

// The package accepts ND tensors. Keep the caller's stream and device for
// both allocations and dispatch, including under ACL Graph capture.
void check_inputs(const Tensor &first, std::initializer_list<Tensor> rest)
{
    TORCH_CHECK(first.device().type() == c10::DeviceType::PrivateUse1 && first.is_contiguous(),
                "Expected contiguous NPU tensors");
    for (const auto &t : rest) {
        TORCH_CHECK(t.device() == first.device() && t.is_contiguous(),
                    "Expected contiguous tensors on the same NPU");
    }
}

void bgmv_shrink(const Tensor &x, const Tensor &weight, const Tensor &indices, Tensor y, double scale)
{
    check_inputs(x, {weight, indices, y});
    const c10::DeviceGuard guard(x.device());
    if (x.size(0) != 0) {
        EXEC_NPU_CMD_EXT(aclnnBgmvShrink, x, weight, indices, y, scale);
    }
}

void bgmv_expand_(const Tensor &x, const Tensor &weight, const Tensor &indices, Tensor y,
                  int64_t slice_offset, int64_t slice_size)
{
    check_inputs(x, {weight, indices, y});
    const c10::DeviceGuard guard(x.device());
    if (x.size(0) != 0) {
        EXEC_NPU_CMD_EXT(aclnnBgmvExpand, x, weight, indices, y, slice_offset, slice_size);
    }
}

Tensor lora_shrink_fused(const Tensor &x, const Tensor &wa0, const Tensor &wa1, const Tensor &wa2,
                         const Tensor &wa3, const Tensor &indices, int64_t num_slices, double scale)
{
    check_inputs(x, {wa0, wa1, wa2, wa3, indices});
    TORCH_CHECK(x.dim() == 2 && wa0.dim() >= 3 && num_slices >= 1 && num_slices <= 4,
                "Expected x[T,H], stacked A weights and 1 to 4 slices");
    const c10::DeviceGuard guard(x.device());
    auto z1 = at::empty({num_slices, x.size(0), wa0.size(-2)}, x.options().dtype(at::kFloat));
    if (x.size(0) != 0) {
        EXEC_NPU_CMD_EXT(aclnnLoraShrinkFused, x, wa0, wa1, wa2, wa3, indices, num_slices, scale, z1);
    }
    return z1;
}

void lora_expand_fused(const Tensor &z1, const Tensor &wb0, const Tensor &wb1, const Tensor &wb2,
                       const Tensor &wb3, const Tensor &indices, Tensor y, bool add_inputs)
{
    check_inputs(z1, {wb0, wb1, wb2, wb3, indices, y});
    const c10::DeviceGuard guard(z1.device());
    if (y.size(0) != 0) {
        EXEC_NPU_CMD_EXT(aclnnLoraExpandFused, z1, wb0, wb1, wb2, wb3, indices, y, add_inputs);
    }
}

Tensor combined_lora_idx_finalize(const Tensor &dest, const Tensor &topk_ids, const Tensor &lora_indices,
                                  const Tensor &adapter_enabled, const Tensor &inv, int64_t first_expert_idx,
                                  int64_t num_experts, int64_t top_k)
{
    check_inputs(dest, {topk_ids, lora_indices, adapter_enabled, inv});
    TORCH_CHECK(dest.dim() == 1 && topk_ids.sizes() == dest.sizes() && inv.sizes() == dest.sizes(),
                "Expected equally sized 1D pair tensors");
    const c10::DeviceGuard guard(dest.device());
    auto out = at::empty({dest.numel()}, dest.options().dtype(at::kLong));
    if (dest.numel() == 0 || lora_indices.numel() == 0 || adapter_enabled.numel() == 0) {
        return out.fill_(-1);
    }
    EXEC_NPU_CMD_EXT(aclnnCombinedLoraIdxFinalize, dest, topk_ids, lora_indices, adapter_enabled, inv,
                     first_expert_idx, num_experts, top_k, out);
    return out;
}

std::tuple<Tensor, Tensor, Tensor> add_lora_swiglu_quant(const Tensor &gate_up,
                                                        const c10::optional<Tensor> &delta,
                                                        double swiglu_limit)
{
    check_inputs(gate_up, {});
    TORCH_CHECK(gate_up.dim() == 2 && gate_up.size(1) >= 128 && gate_up.size(1) <= 8192 &&
                    gate_up.size(1) % 128 == 0, "Expected gate_up[T, 2W], W a multiple of 64 in [64, 4096]");
    if (delta.has_value()) {
        check_inputs(gate_up, {*delta});
        TORCH_CHECK(delta->sizes() == gate_up.sizes() && delta->scalar_type() == gate_up.scalar_type(),
                    "delta must match gate_up shape and dtype");
    }
    const c10::DeviceGuard guard(gate_up.device());
    const int64_t rows = gate_up.size(0), width = gate_up.size(1) / 2;
    auto act = at::empty({rows, width}, gate_up.options());
    auto y = at::empty({rows, width}, gate_up.options().dtype(at::kChar));
    auto scale = at::empty({rows}, gate_up.options().dtype(at::kFloat));
    if (rows != 0) {
        EXEC_NPU_CMD_EXT(aclnnAddLoraSwigluQuant, gate_up, delta, swiglu_limit, act, y, scale);
    }
    return {act, y, scale};
}
} // namespace

TORCH_LIBRARY_IMPL(lora_aclnn, PrivateUse1, m)
{
    m.impl("bgmv_shrink", &bgmv_shrink);
    m.impl("bgmv_expand_", &bgmv_expand_);
    m.impl("lora_shrink_fused", &lora_shrink_fused);
    m.impl("lora_expand_fused", &lora_expand_fused);
    m.impl("combined_lora_idx_finalize", &combined_lora_idx_finalize);
    m.impl("add_lora_swiglu_quant", &add_lora_swiglu_quant);
}
