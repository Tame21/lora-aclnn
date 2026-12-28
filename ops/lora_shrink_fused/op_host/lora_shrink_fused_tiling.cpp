// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "../../lora_fused_tiling.h"
#include "../op_kernel/lora_shrink_fused_tiling.h"

namespace optiling {
static ge::graphStatus TilingLoraShrinkFused(gert::TilingContext *context)
{
    using namespace lora_fused;
    const auto *x = context->GetInputShape(0);
    const auto *z1 = context->GetOutputShape(0);
    const auto *attrs = context->GetAttrs();
    LORA_CHECK_NOT_NULL(x);
    LORA_CHECK_NOT_NULL(z1);
    LORA_CHECK_NOT_NULL(attrs);
    const auto *slices = attrs->GetAttrPointer<int64_t>(0);
    const auto *scale = attrs->GetAttrPointer<float>(1);
    LORA_CHECK_NOT_NULL(slices);
    LORA_CHECK_NOT_NULL(scale);

    Projection p{};
    if (ReadProjection(context, z1->GetStorageShape(), Stage::Shrink, p) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto &shape = x->GetStorageShape();
    if (*slices != p.slices || shape.GetDimNum() != 2 || shape.GetDim(0) != p.batch ||
        !std::all_of(p.widths, p.widths + p.slices, [&](uint32_t width) { return width == shape.GetDim(1); })) {
        LORA_LOG_ERROR("Expected x [batch, inputWidth], A [*slots, rank, inputWidth], z1 [numSlices, batch, rank]");
        return ge::GRAPH_FAILED;
    }

    // Spread small batches over rank groups while keeping each fp32 store 32-byte aligned.
    auto *data = context->GetTilingData<LoraShrinkFusedTilingData>();
    LORA_CHECK_NOT_NULL(data);
    constexpr uint32_t RANK_ALIGNMENT = 8;
    const uint32_t targetGroups = p.batch == 0 ? 1 : lora::CeilDiv<uint64_t>(p.cores, p.batch);
    data->rankBlock = lora::CeilAlign(lora::CeilDiv(p.rank, targetGroups), RANK_ALIGNMENT);
    data->inputWidth = p.widths[0];
    data->scale = *scale;
    const uint32_t groups = lora::CeilDiv(p.rank, data->rankBlock);
    return PlanGrid(context, p, static_cast<uint64_t>(p.slices) * p.batch * groups, *data);
}

IMPL_OP_OPTILING(LoraShrinkFused).Tiling(TilingLoraShrinkFused);
}  // namespace optiling
