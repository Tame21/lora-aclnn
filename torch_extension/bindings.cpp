// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdint>
#include <vector>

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

void check_segments(const Tensor &indices, const Tensor &seq_len)
{
    TORCH_CHECK(indices.dim() == 1 && seq_len.dim() == 1 && indices.numel() == seq_len.numel() &&
                    indices.numel() <= UINT32_MAX, "Expected one LoRA index per sequence length");
}

void check_sgmv_inputs(const Tensor &x, const Tensor &weight, const Tensor &indices, const Tensor &seq_len,
                       const Tensor &y)
{
    check_inputs(x, {weight, indices, seq_len, y});
    check_segments(indices, seq_len);
    TORCH_CHECK(indices.scalar_type() == at::kLong && seq_len.scalar_type() == at::kLong,
                "SGMV indices and seq_len must be int64");
    TORCH_CHECK(x.dim() == 2 && y.dim() == 2 && x.size(0) == y.size(0) &&
                    (weight.dim() == 3 || (weight.dim() == 4 && weight.size(1) == 1)) &&
                    weight.size(0) > 0 && weight.size(-1) == x.size(1) &&
                    (weight.scalar_type() == at::kHalf || weight.scalar_type() == at::kBFloat16),
                "Expected SGMV matrices x[T,K], y[T,H] and fp16/bf16 weights [slots, (1,) N, K]");
}

void sgmv_shrink(const Tensor &x, const Tensor &weight, const Tensor &indices, const Tensor &seq_len,
                 Tensor y, double scale)
{
    check_sgmv_inputs(x, weight, indices, seq_len, y);
    const auto rank = weight.size(-2);
    TORCH_CHECK(x.scalar_type() == weight.scalar_type() && y.scalar_type() == at::kFloat &&
                    rank == y.size(1) && rank > 0 && rank <= 64 && rank < x.size(1),
                "Expected SGMV shrink x[T,H], A[slots, (1,) R, H] and fp32 y[T,R] with 1 <= R <= 64 and R < H");
    if (x.size(0) != 0 && seq_len.numel() != 0) {
        const c10::DeviceGuard guard(x.device());
        EXEC_NPU_CMD_EXT(aclnnSgmvShrink, x, weight, indices, seq_len, y, scale);
    }
}

void sgmv_expand(const Tensor &x, const Tensor &weight, const Tensor &indices, const Tensor &seq_len,
                 Tensor y, int64_t slice_offset, int64_t slice_size)
{
    check_sgmv_inputs(x, weight, indices, seq_len, y);
    const auto rank = x.size(1);
    TORCH_CHECK(x.scalar_type() == at::kFloat && y.scalar_type() == weight.scalar_type() &&
                    rank > 0 && 64 % rank == 0 && rank <= slice_size && weight.size(-2) == slice_size &&
                    slice_offset >= 0 && slice_offset <= y.size(1) - slice_size,
                "Expected SGMV expand fp32 x[T,R], B[slots, (1,) W, R] and a valid slice with R dividing 64");
    if (x.size(0) != 0 && seq_len.numel() != 0) {
        const c10::DeviceGuard guard(x.device());
        EXEC_NPU_CMD_EXT(aclnnSgmvExpand, x, weight, indices, seq_len, y, slice_offset, slice_size);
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

// Keep all shape decisions on the host and all request-dependent values on
// the current NPU stream. The composite paths reuse the ACLNN bindings above.
bool is_index(const Tensor &t)
{
    return t.scalar_type() == at::kInt || t.scalar_type() == at::kLong;
}

struct Routing {
    Tensor indices;
    c10::optional<Tensor> seq_len;
};

Routing prepare_routing(const Tensor &indices, const Tensor &matrix, const c10::optional<Tensor> &seq_len)
{
    TORCH_CHECK(indices.device() == matrix.device() && indices.dim() == 1 && is_index(indices),
                "Expected 1D int32 or int64 LoRA indices on the same NPU");
    if (seq_len.has_value()) {
        // Keep one index per sequence, including zero-length segments. Lengths
        // and indices may change between graph replays without host reads.
        check_segments(indices, *seq_len);
        TORCH_CHECK(seq_len->device() == matrix.device() && is_index(*seq_len),
                    "Expected int32 or int64 sequence lengths on the same NPU");
        return {indices.to(at::kLong).contiguous(), seq_len->to(at::kLong).contiguous()};
    }
    const auto rows = matrix.size(0);
    auto idx = (indices.numel() > rows ? indices.narrow(0, 0, rows) : indices).to(at::kLong).contiguous();
    return {idx.numel() < rows ? at::constant_pad_nd(idx, {0, rows - idx.numel()}, -1) : idx, c10::nullopt};
}

void check_matrix(const Tensor &x)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && x.dim() == 2 &&
                    (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16) &&
                    x.size(0) <= UINT32_MAX && x.size(1) > 0 && x.size(1) <= UINT32_MAX,
                "Expected an fp16 or bf16 NPU matrix [tokens, width]");
}

void check_weight(const Tensor &w, const Tensor &matrix)
{
    TORCH_CHECK(w.device() == matrix.device() && w.scalar_type() == matrix.scalar_type() &&
                    (w.dim() == 3 || (w.dim() == 4 && w.size(1) == 1)) &&
                    w.size(0) > 0 && w.size(0) <= UINT32_MAX,
                "Expected LoRA weights [slots, (1,) rows, cols] matching matrix device and dtype");
}

int64_t check_output(const Tensor &y, at::IntArrayRef widths, int64_t offset)
{
    check_matrix(y);
    TORCH_CHECK(y.is_contiguous() && offset >= 0 && offset <= y.size(1),
                "Expected contiguous y and a valid output offset");
    int64_t end = offset;
    for (const auto width : widths) {
        TORCH_CHECK(width > 0 && width <= y.size(1) - end, "Invalid LoRA output slice");
        end += width;
    }
    return end - offset;
}

void run_shrink_out(at::TensorList outputs, const Tensor &x, at::TensorList weights, const Routing &routing,
                    double scale)
{
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto w = weights[i].contiguous();
        if (routing.seq_len.has_value()) {
            sgmv_shrink(x, w, routing.indices, *routing.seq_len, outputs[i], scale);
        } else {
            bgmv_shrink(x, w, routing.indices, outputs[i], scale);
        }
    }
}

std::vector<Tensor> run_shrink(const Tensor &x, at::TensorList weights, const Routing &routing, double scale)
{
    std::vector<Tensor> outputs;
    outputs.reserve(weights.size());
    for (const auto &w : weights) {
        // Both projection kernels skip inactive rows. Each output owns its storage.
        outputs.push_back(at::zeros({x.size(0), w.size(-2)}, x.options().dtype(at::kFloat)));
    }
    run_shrink_out(outputs, x, weights, routing, scale);
    return outputs;
}

void run_expand(Tensor y, at::TensorList xs, at::TensorList weights, const Routing &routing,
                at::IntArrayRef widths, int64_t offset, int64_t total_width, bool add_inputs)
{
    if (!add_inputs) {
        y.narrow(1, offset, total_width).zero_();
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto x = xs[i].contiguous();
        const auto w = weights[i].contiguous();
        if (routing.seq_len.has_value()) {
            sgmv_expand(x, w, routing.indices, *routing.seq_len, y, offset, widths[i]);
        } else {
            bgmv_expand_(x, w, routing.indices, y, offset, widths[i]);
        }
        offset += widths[i];
    }
}

void check_shrink(const Tensor &x, at::TensorList weights)
{
    check_matrix(x);
    for (const auto &w : weights) {
        check_weight(w, x);
        const auto rank = w.size(-2);
        TORCH_CHECK(w.size(-1) == x.size(1) && x.size(1) <= INT32_MAX &&
                        rank > 0 && rank <= 64 && rank < x.size(1),
                    "Expected A[slots, (1,) R, H] with 1 <= R <= 64 and R < H");
    }
}

std::vector<Tensor> add_lora_shrink(const Tensor &x, at::TensorList weights, const Tensor &indices, double scale,
                                    const c10::optional<Tensor> &seq_len)
{
    check_shrink(x, weights);
    const c10::DeviceGuard guard(x.device());
    return run_shrink(x.contiguous(), weights, prepare_routing(indices, x, seq_len), scale);
}

void add_lora_shrink_out(at::TensorList outputs, const Tensor &x, at::TensorList weights,
                         const Tensor &indices, double scale, const c10::optional<Tensor> &seq_len)
{
    check_shrink(x, weights);
    TORCH_CHECK(outputs.size() == weights.size(), "Expected one output per LoRA A weight");
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto &out = outputs[i];
        TORCH_CHECK(out.device() == x.device() && out.is_contiguous() && out.scalar_type() == at::kFloat &&
                        out.dim() == 2 && out.size(0) == x.size(0) && out.size(1) == weights[i].size(-2),
                    "Expected contiguous fp32 output [T,R] on the same NPU for slice ", i);
    }
    const c10::DeviceGuard guard(x.device());
    // The preallocated API preserves caller-provided values for inactive rows.
    run_shrink_out(outputs, x.contiguous(), weights, prepare_routing(indices, x, seq_len), scale);
}

void add_lora_expand(Tensor y, at::TensorList xs, at::TensorList weights, const Tensor &indices,
                     at::IntArrayRef widths, int64_t offset, bool add_inputs, const c10::optional<Tensor> &seq_len)
{
    TORCH_CHECK(xs.size() == weights.size() && widths.size() == weights.size(),
                "Expected matching inputs, weights and slice counts");
    const auto total_width = check_output(y, widths, offset);
    // Check every slice before clearing or writing any part of the caller's y.
    for (size_t i = 0; i < weights.size(); ++i) {
        check_weight(weights[i], y);
        const auto rank = weights[i].size(-1);
        TORCH_CHECK(xs[i].device() == y.device() && xs[i].scalar_type() == at::kFloat &&
                        xs[i].dim() == 2 && xs[i].size(0) == y.size(0) && xs[i].size(1) == rank &&
                        rank > 0 && 64 % rank == 0 && rank <= widths[i] &&
                        weights[i].size(-2) == widths[i] && y.size(1) <= INT32_MAX,
                    "Expected fp32 x[T,R] and B[slots, (1,) W, R] with R dividing 64 and R <= W");
    }
    if (weights.empty() || y.size(0) == 0) {
        return;
    }
    const c10::DeviceGuard guard(y.device());
    run_expand(y, xs, weights, prepare_routing(indices, y, seq_len), widths, offset, total_width, add_inputs);
}

std::array<Tensor, 4> four_weights(at::TensorList weights)
{
    std::array<Tensor, 4> padded;
    for (size_t i = 0; i < padded.size(); ++i) {
        padded[i] = i < weights.size() ? weights[i].contiguous() : padded[0];
    }
    return padded;
}

void add_lora(Tensor y, const Tensor &x, at::TensorList a, at::TensorList b, const Tensor &indices,
              at::IntArrayRef widths, int64_t offset, double scale, bool add_inputs, bool use_fused,
              const c10::optional<Tensor> &seq_len)
{
    TORCH_CHECK(a.size() == b.size() && a.size() == widths.size(), "Expected matching A, B and slice counts");
    check_matrix(x);
    const auto total_width = check_output(y, widths, offset);
    TORCH_CHECK(x.device() == y.device() && x.scalar_type() == y.scalar_type() && x.size(0) == y.size(0),
                "Expected matching input and output batch, dtype and device");
    if (a.empty() || x.size(0) == 0) {
        return;
    }
    const auto rank = a[0].size(-2);
    bool fused = !seq_len.has_value() && use_fused && a.size() <= 4 && offset == 0 &&
                 x.size(1) % 16 == 0 && y.size(1) % 16 == 0 &&
                 (rank == 8 || rank == 16 || rank == 32 || rank == 64);
    bool gemv = rank > 0 && 64 % rank == 0 && rank < x.size(1) &&
                x.size(1) <= INT32_MAX && y.size(1) <= INT32_MAX;
    for (size_t i = 0; i < a.size(); ++i) {
        check_weight(a[i], x);
        check_weight(b[i], y);
        TORCH_CHECK(a[i].size(0) == a[0].size(0) && b[i].size(0) == a[0].size(0) &&
                        a[i].size(-2) == rank && a[i].size(-1) == x.size(1) &&
                        b[i].size(-2) == widths[i] && b[i].size(-1) == rank,
                    "Incompatible A and B weights or output width for slice ", i);
        fused &= widths[i] % 16 == 0;
        gemv &= rank <= widths[i];
    }
    TORCH_CHECK(fused || gemv, "BGMV/SGMV requires rank dividing 64, rank < input width and rank <= each slice");
    const c10::DeviceGuard guard(y.device());
    const auto routing = prepare_routing(indices, x, seq_len);
    if (fused) {
        const auto wa = four_weights(a);
        const auto wb = four_weights(b);
        const auto z = lora_shrink_fused(x.contiguous(), wa[0], wa[1], wa[2], wa[3], routing.indices, a.size(), scale);
        lora_expand_fused(z, wb[0], wb[1], wb[2], wb[3], routing.indices, y, add_inputs);
    } else {
        // All ranks match here. Clear the entire private workspace in one launch.
        const auto buffers = at::zeros({static_cast<int64_t>(a.size()), x.size(0), rank},
                                       x.options().dtype(at::kFloat));
        const auto xs = buffers.unbind(0);
        run_shrink_out(xs, x.contiguous(), a, routing, scale);
        run_expand(y, xs, b, routing, widths, offset, total_width, add_inputs);
    }
}

Tensor build_combined_lora_idx(const Tensor &dest, const Tensor &topk_ids, const Tensor &lora_indices,
                               const Tensor &adapter_enabled, int64_t first_expert_idx, int64_t num_experts,
                               int64_t top_k)
{
    const auto pairs = dest.numel();
    TORCH_CHECK(dest.device().type() == c10::DeviceType::PrivateUse1 && topk_ids.device() == dest.device() &&
                    lora_indices.device() == dest.device() && adapter_enabled.device() == dest.device(),
                "Expected all routing tensors on the same NPU");
    // FP32 sort keys must distinguish every valid destination and the sentinel.
    TORCH_CHECK(pairs <= (1LL << 24), "FP32 routing supports at most 2^24 pairs");
    TORCH_CHECK(is_index(dest) && is_index(topk_ids) && topk_ids.numel() == pairs &&
                    top_k > 0 && top_k <= UINT32_MAX && pairs % top_k == 0 &&
                    num_experts > 0 && num_experts <= UINT32_MAX && lora_indices.numel() <= UINT32_MAX &&
                    adapter_enabled.numel() <= UINT32_MAX && adapter_enabled.numel() <= INT64_MAX / num_experts,
                "Expected matching int32/int64 routing pairs, valid expert counts and top_k");
    const c10::DeviceGuard guard(dest.device());
    if (pairs == 0 || lora_indices.numel() == 0 || adapter_enabled.numel() == 0) {
        return at::full({pairs}, -1, dest.options().dtype(at::kLong));
    }
    const auto flat = dest.reshape({-1}).contiguous();
    auto keys = flat.to(at::kFloat);
    keys.masked_fill_(keys.lt(0), pairs);
    const auto inv = at::argsort(keys);
    return combined_lora_idx_finalize(flat, topk_ids.reshape({-1}).contiguous(),
                                      lora_indices.reshape({-1}).to(at::kLong).contiguous(),
                                      adapter_enabled.reshape({-1}).to(at::kInt).contiguous(), inv,
                                      first_expert_idx, num_experts, top_k);
}
} // namespace

TORCH_LIBRARY_IMPL(lora_aclnn, PrivateUse1, m)
{
    m.impl("bgmv_shrink", &bgmv_shrink);
    m.impl("bgmv_expand_", &bgmv_expand_);
    m.impl("sgmv_shrink", &sgmv_shrink);
    m.impl("sgmv_expand", &sgmv_expand);
    m.impl("lora_shrink_fused", &lora_shrink_fused);
    m.impl("lora_expand_fused", &lora_expand_fused);
    m.impl("combined_lora_idx_finalize", &combined_lora_idx_finalize);
    m.impl("add_lora_swiglu_quant", &add_lora_swiglu_quant);
    m.impl("add_lora_shrink", &add_lora_shrink);
    m.impl("add_lora_shrink.out", &add_lora_shrink_out);
    m.impl("add_lora_expand", &add_lora_expand);
    m.impl("add_lora", &add_lora);
    m.impl("build_combined_lora_idx", &build_combined_lora_idx);
}
