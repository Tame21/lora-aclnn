// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../tiling_checks.h"
#include "../op_kernel/combined_lora_idx_finalize_tiling.h"

namespace optiling {
namespace {
enum InputIndex { DEST, TOPK_IDS, LORA_INDICES, ADAPTER_ENABLED, INV, INPUT_COUNT };

ge::graphStatus TilingCombinedLoraIdxFinalize(gert::TilingContext *context)
{
    int64_t lengths[INPUT_COUNT];
    for (size_t i = 0; i < INPUT_COUNT; ++i) {
        const auto *input = context->GetInputShape(i);
        LORA_CHECK_NOT_NULL(input);
        const auto &shape = input->GetStorageShape();
        LORA_FAIL_IF(shape.GetDimNum() != 1 || shape.GetDim(0) < 0 || shape.GetDim(0) > UINT32_MAX,
                    "Expected a 1D input with a uint32 length at index %zu", i);
        lengths[i] = shape.GetDim(0);
    }
    const int64_t numPairs = lengths[DEST];
    LORA_FAIL_IF(lengths[TOPK_IDS] != numPairs || lengths[INV] != numPairs,
                "dest, topk_ids and inv must have matching lengths");

    const auto *attrs = context->GetAttrs();
    LORA_CHECK_NOT_NULL(attrs);
    const auto *firstExpertIdx = attrs->GetAttrPointer<int64_t>(0);
    const auto *numExperts = attrs->GetAttrPointer<int64_t>(1);
    const auto *topK = attrs->GetAttrPointer<int64_t>(2);
    LORA_CHECK_NOT_NULL(firstExpertIdx);
    LORA_CHECK_NOT_NULL(numExperts);
    LORA_CHECK_NOT_NULL(topK);
    LORA_FAIL_IF(*topK <= 0 || *topK > UINT32_MAX || numPairs % *topK != 0,
                "top_k must be a positive uint32 divisor of the pair count");
    LORA_FAIL_IF(*numExperts <= 0 || *numExperts > UINT32_MAX || lengths[ADAPTER_ENABLED] > INT64_MAX / *numExperts,
                "Invalid expert count or combined index exceeds int64");

    auto *platform = context->GetPlatformInfo();
    LORA_CHECK_NOT_NULL(platform);
    const uint32_t aiv = platform_ascendc::PlatformAscendC(platform).GetCoreNumAiv();
    LORA_FAIL_IF(aiv == 0, "No vector cores available");
    auto *tiling = context->GetTilingData<CombinedLoraIdxFinalizeTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    LORA_CHECK_NOT_NULL(tiling);
    LORA_CHECK_NOT_NULL(workspace);
    tiling->firstExpertIdx = *firstExpertIdx;
    tiling->numPairs = static_cast<uint32_t>(numPairs);
    tiling->topK = static_cast<uint32_t>(*topK);
    tiling->numValidTokens = static_cast<uint32_t>(std::min(numPairs / *topK, lengths[LORA_INDICES]));
    tiling->numExperts = static_cast<uint32_t>(*numExperts);
    tiling->numSlots = static_cast<uint32_t>(lengths[ADAPTER_ENABLED]);
    tiling->units = static_cast<uint32_t>(lora::CeilDiv<int64_t>(numPairs, COMBINED_LORA_ROWS_PER_UNIT));
    tiling->unitsPerCore = std::max(1u, lora::CeilDiv(tiling->units, aiv));
    context->SetBlockDim(std::max(1u, lora::CeilDiv(tiling->units, tiling->unitsPerCore)));
    context->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(CombinedLoraIdxFinalize).Tiling(TilingCombinedLoraIdxFinalize);
}  // namespace optiling
