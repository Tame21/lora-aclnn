// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../tiling_checks.h"
#include "../op_kernel/add_lora_swiglu_quant_tiling.h"

namespace optiling {
namespace {
constexpr uint32_t TILE_ELEMENTS = 8192;
// Two WholeReduceMax passes, each reducing up to 64 floats.
constexpr uint32_t MAX_WIDTH = SWIGLU_FP32_PER_REPEAT * SWIGLU_FP32_PER_REPEAT;

ge::graphStatus TilingAddLoraSwigluQuant(gert::TilingContext *context)
{
    const auto *input = context->GetInputShape(0);
    const auto *inputDesc = context->GetInputDesc(0);
    LORA_CHECK_NOT_NULL(input);
    LORA_CHECK_NOT_NULL(inputDesc);
    const auto &shape = input->GetStorageShape();
    LORA_FAIL_IF(shape.GetDimNum() != 2, "gate_up must be [T, 2W]");
    const int64_t batch = shape.GetDim(0);
    const int64_t twoWidth = shape.GetDim(1);
    LORA_FAIL_IF(batch < 0 || batch > UINT32_MAX || twoWidth <= 0 || twoWidth > 2 * MAX_WIDTH ||
                    twoWidth % (2 * SWIGLU_FP32_PER_REPEAT) != 0,
                "gate_up must be [T, 2W], W a multiple of 64 in [64, 4096]");
    const auto *delta = context->GetOptionalInputShape(1);
    if (delta != nullptr) {
        const auto *deltaDesc = context->GetOptionalInputDesc(1);
        LORA_CHECK_NOT_NULL(deltaDesc);
        LORA_FAIL_IF(delta->GetStorageShape() != shape || deltaDesc->GetDataType() != inputDesc->GetDataType(),
                    "delta shape and dtype must match gate_up");
    }

    const auto *attrs = context->GetAttrs();
    LORA_CHECK_NOT_NULL(attrs);
    const auto *limit = attrs->GetAttrPointer<float>(0);
    auto *platform = context->GetPlatformInfo();
    LORA_CHECK_NOT_NULL(platform);
    const uint32_t aiv = platform_ascendc::PlatformAscendC(platform).GetCoreNumAiv();
    LORA_FAIL_IF(aiv == 0, "No vector cores available");

    auto *tiling = context->GetTilingData<AddLoraSwigluQuantTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    LORA_CHECK_NOT_NULL(tiling);
    LORA_CHECK_NOT_NULL(workspace);
    tiling->batchSize = static_cast<uint32_t>(batch);
    tiling->numTokensPerCore = batch == 0 ? 1 : static_cast<uint32_t>(lora::CeilDiv<int64_t>(batch, aiv));
    tiling->width = static_cast<uint32_t>(twoWidth / 2);
    tiling->numRowsPerTile = std::min(TILE_ELEMENTS / tiling->width, SWIGLU_MAX_ROWS_PER_TILE);
    tiling->hasDelta = delta != nullptr;
    tiling->swigluLimit = limit == nullptr ? 0.0f : *limit;
    context->SetBlockDim(batch == 0 ? 1 : static_cast<uint32_t>(lora::CeilDiv<int64_t>(batch, tiling->numTokensPerCore)));
    context->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(AddLoraSwigluQuant).Tiling(TilingAddLoraSwigluQuant);
}  // namespace optiling
