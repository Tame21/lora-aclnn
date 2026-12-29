// SPDX-License-Identifier: Apache-2.0

#include "../../bgmv_tiling.h"
#include "../op_kernel/sgmv_shrink_tiling.h"

namespace optiling {
static ge::graphStatus TilingSgmvShrink(gert::TilingContext *context)
{
    auto *data = context->GetTilingData<SgmvShrinkTilingData>();
    LORA_CHECK_NOT_NULL(data);
    int64_t weightRows;
    if (bgmv::TileRows<true>(context, *data, weightRows) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    LORA_FAIL_IF(weightRows != data->outputWidth || data->inputWidth <= data->outputWidth ||
                    data->outputWidth > bgmv::MAX_RANK,
                "Expected weight[L,(1,)R,H], y[T,R] with H > R and 1 <= R <= 64");
    const auto *attrs = context->GetAttrs();
    LORA_CHECK_NOT_NULL(attrs);
    const auto *scale = attrs->GetAttrPointer<float>(0);
    LORA_CHECK_NOT_NULL(scale);
    data->scale = *scale;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SgmvShrink).Tiling(TilingSgmvShrink);
}  // namespace optiling
