// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "../../lora_fused_tiling.h"
#include "../op_kernel/lora_expand_fused_tiling.h"

namespace optiling {
static ge::graphStatus TilingLoraExpandFused(gert::TilingContext *context)
{
    using namespace lora_fused;
    const auto *z1 = context->GetInputShape(0);
    const auto *y = context->GetInputShape(Y);
    const auto *attrs = context->GetAttrs();
    LORA_CHECK_NOT_NULL(z1);
    LORA_CHECK_NOT_NULL(y);
    LORA_CHECK_NOT_NULL(attrs);
    const auto *addInputs = attrs->GetAttrPointer<bool>(0);
    LORA_CHECK_NOT_NULL(addInputs);

    Projection p{};
    if (ReadProjection(context, z1->GetStorageShape(), Stage::Expand, p) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto *data = context->GetTilingData<LoraExpandFusedTilingData>();
    LORA_CHECK_NOT_NULL(data);
    int64_t totalWidth = 0;
    for (uint32_t i = 0; i < MAX_SLICES; ++i) {
        data->widths[i] = p.widths[i];  // Unused slices have zero width.
        totalWidth += p.widths[i];
    }
    const auto &shape = y->GetStorageShape();
    if (shape.GetDimNum() != 2 || shape.GetDim(0) != p.batch || shape.GetDim(1) < totalWidth ||
        shape.GetDim(1) > UINT32_MAX || shape.GetDim(1) % ALIGN_ELEMENTS != 0) {
        LORA_LOG_ERROR("Expected aligned y [batch, width] large enough for all B slices");
        return ge::GRAPH_FAILED;
    }
    data->yWidth = shape.GetDim(1);
    data->addInputs = *addInputs;

    // A chunk may span several slices but always holds a whole number of weight tiles.
    const uint64_t outPerTile = W_IN_TILE / p.rank;
    const uint64_t targetChunks = p.batch == 0 ? 1 : lora::CeilDiv<uint64_t>(p.cores, p.batch);
    const uint64_t tiles = lora::CeilDiv<uint64_t>(totalWidth, targetChunks * outPerTile);
    data->chunk = std::min<uint64_t>(Y_OUT_TILE, tiles * outPerTile);
    data->chunksPerToken = lora::CeilDiv<uint64_t>(totalWidth, data->chunk);
    return PlanGrid(context, p, static_cast<uint64_t>(p.batch) * data->chunksPerToken, *data);
}

IMPL_OP_OPTILING(LoraExpandFused).Tiling(TilingLoraExpandFused);
}  // namespace optiling
