// SPDX-License-Identifier: Apache-2.0

#include "../../bgmv_tiling.h"
#include "../op_kernel/sgmv_expand_tiling.h"

namespace optiling {
static ge::graphStatus TilingSgmvExpand(gert::TilingContext *context)
{
    auto *data = context->GetTilingData<SgmvExpandTilingData>();
    LORA_CHECK_NOT_NULL(data);
    int64_t weightRows;
    if (bgmv::TileRows<true>(context, *data, weightRows) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto *attrs = context->GetAttrs();
    LORA_CHECK_NOT_NULL(attrs);
    const auto *offset = attrs->GetAttrPointer<int64_t>(0);
    const auto *size = attrs->GetAttrPointer<int64_t>(1);
    LORA_CHECK_NOT_NULL(offset);
    LORA_CHECK_NOT_NULL(size);
    // The input vector must repeat an integral number of times in 64 fp32 lanes.
    const auto rank = data->inputWidth;
    LORA_FAIL_IF(bgmv::MAX_RANK % rank != 0 || rank > weightRows || *size != weightRows ||
                    *offset < 0 || *offset > data->outputWidth - weightRows,
                "Expected rank in {1,2,4,8,16,32,64} and a valid weight-sized slice of y");
    data->sliceOffset = static_cast<uint32_t>(*offset);
    data->sliceSize = static_cast<uint32_t>(*size);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SgmvExpand).Tiling(TilingSgmvExpand);
}  // namespace optiling
