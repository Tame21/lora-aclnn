// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_checks.h"

namespace optiling::bgmv {
constexpr uint32_t MAX_RANK = 64;

// BGMV uses one index per token. SGMV inserts a length vector before yRef
// and uses one index per sequence. Only shapes are needed to plan the grid.
template <bool Segmented = false, typename T>
ge::graphStatus TileRows(gert::TilingContext *context, T &data, int64_t &weightRows)
{
    const auto *xShape = context->GetInputShape(0);
    const auto *weightShape = context->GetInputShape(1);
    const auto *indicesShape = context->GetInputShape(2);
    const auto *yShape = context->GetInputShape(Segmented ? 4 : 3);
    LORA_CHECK_NOT_NULL(xShape);
    LORA_CHECK_NOT_NULL(weightShape);
    LORA_CHECK_NOT_NULL(indicesShape);
    LORA_CHECK_NOT_NULL(yShape);

    const auto &x = xShape->GetStorageShape();
    const auto &weight = weightShape->GetStorageShape();
    const auto &indices = indicesShape->GetStorageShape();
    const auto &y = yShape->GetStorageShape();
    const auto dims = weight.GetDimNum();
    LORA_FAIL_IF(x.GetDimNum() != 2 || y.GetDimNum() != 2 || indices.GetDimNum() != 1 ||
                    (dims != 3 && dims != 4) || (dims == 4 && weight.GetDim(1) != 1),
                "Expected x[T,K], weight[L,(1,)N,K], 1D indices and y[T,H]");

    const int64_t batch = x.GetDim(0);
    const int64_t adapters = weight.GetDim(0);
    const int64_t inputWidth = x.GetDim(1);
    const int64_t outputWidth = y.GetDim(1);
    weightRows = weight.GetDim(dims - 2);
    LORA_FAIL_IF(batch < 0 || batch > UINT32_MAX || batch != y.GetDim(0) ||
                    adapters <= 0 || adapters > UINT32_MAX || inputWidth <= 0 || inputWidth > INT32_MAX ||
                    inputWidth != weight.GetDim(dims - 1) || outputWidth <= 0 || outputWidth > INT32_MAX ||
                    weightRows <= 0 || weightRows > outputWidth,
                "Incompatible LoRA batch, weight or output size");

    if constexpr (Segmented) {
        const auto *lengthsShape = context->GetInputShape(3);
        LORA_CHECK_NOT_NULL(lengthsShape);
        const auto &lengths = lengthsShape->GetStorageShape();
        const int64_t sequences = indices.GetDim(0);
        LORA_FAIL_IF(sequences < 0 || sequences > UINT32_MAX ||
                        lengths.GetDimNum() != 1 || lengths.GetDim(0) != sequences,
                    "SGMV expects indices[S] and seq_len[S] with one entry per sequence");
        data.numSequences = static_cast<uint32_t>(sequences);
    } else {
        LORA_FAIL_IF(batch != indices.GetDim(0), "BGMV expects one index per token");
    }

    auto *platformInfo = context->GetPlatformInfo();
    LORA_CHECK_NOT_NULL(platformInfo);
    const auto cores = platform_ascendc::PlatformAscendC(platformInfo).GetCoreNumAiv();
    LORA_FAIL_IF(cores == 0, "No vector cores available");
    const int64_t tokensPerCore = batch == 0 ? 1 : (batch + cores - 1) / cores;
    context->SetBlockDim(batch == 0 ? 1 : (batch + tokensPerCore - 1) / tokensPerCore);
    context->SetTilingKey(0);
    auto *workspace = context->GetWorkspaceSizes(1);
    LORA_CHECK_NOT_NULL(workspace);
    workspace[0] = 0;

    data.batchSize = static_cast<uint32_t>(batch);
    data.tokensPerCore = static_cast<uint32_t>(tokensPerCore);
    data.numAdapters = static_cast<uint32_t>(adapters);
    data.inputWidth = static_cast<uint32_t>(inputWidth);
    data.outputWidth = static_cast<uint32_t>(outputWidth);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling::bgmv
