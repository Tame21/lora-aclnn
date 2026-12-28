// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_checks.h"

namespace optiling::lora_fused {

constexpr size_t WEIGHT_START = 1;
constexpr size_t INDICES = 5;
constexpr size_t Y = 6;
constexpr uint32_t MAX_SLICES = 4;
constexpr uint32_t ALIGN_ELEMENTS = 16;  // One DMA block of fp16/bf16 elements

enum class Stage { Shrink, Expand };

struct Projection {
    uint32_t slices;
    uint32_t batch;
    uint32_t rank;
    uint32_t slots;
    uint32_t widths[MAX_SLICES];
    uint32_t cores;
};

// Both stages index the same [slices, batch, rank] fp32 intermediate. A weight
// slice is [*slots, R, H1] or [*slots, H2, R], with all leading axes flattened.
inline ge::graphStatus ReadProjection(gert::TilingContext *context, const gert::Shape &z1, Stage stage,
                                      Projection &p)
{
    const auto *indices = context->GetInputShape(INDICES);
    LORA_CHECK_NOT_NULL(indices);
    if (z1.GetDimNum() != 3 || z1.GetDim(0) < 1 || z1.GetDim(0) > MAX_SLICES ||
        z1.GetDim(1) < 0 || z1.GetDim(1) > UINT32_MAX ||
        indices->GetStorageShape().GetDimNum() != 1 || indices->GetStorageShape().GetDim(0) != z1.GetDim(1)) {
        LORA_LOG_ERROR("Expected z1 [1..4, batch, rank] and one index per token");
        return ge::GRAPH_FAILED;
    }
    const int64_t rank = z1.GetDim(2);
    if (rank != 8 && rank != 16 && rank != 32 && rank != 64) {
        LORA_LOG_ERROR("LoRA rank must be 8, 16, 32 or 64");
        return ge::GRAPH_FAILED;
    }
    p.slices = z1.GetDim(0);
    p.batch = z1.GetDim(1);
    p.rank = rank;
    for (uint32_t i = 0; i < p.slices; ++i) {
        const auto *weight = context->GetInputShape(WEIGHT_START + i);
        LORA_CHECK_NOT_NULL(weight);
        const auto &shape = weight->GetStorageShape();
        const size_t dims = shape.GetDimNum();
        if (dims < 3 || dims > 5 || shape.GetShapeSize() <= 0) {
            LORA_LOG_ERROR("Weight %u must have 3 to 5 nonempty axes", i);
            return ge::GRAPH_FAILED;
        }
        const int64_t width = shape.GetDim(dims - (stage == Stage::Shrink ? 1 : 2));
        const int64_t weightRank = shape.GetDim(dims - (stage == Stage::Shrink ? 2 : 1));
        if (weightRank != rank || width < 1 || width > UINT32_MAX || width % ALIGN_ELEMENTS != 0) {
            LORA_LOG_ERROR("Invalid rank or unaligned width of weight %u", i);
            return ge::GRAPH_FAILED;
        }
        const int64_t slots = shape.GetShapeSize() / rank / width;
        if (slots < 1 || slots > UINT32_MAX || (i != 0 && slots != p.slots)) {
            LORA_LOG_ERROR("LoRA slot counts must match across slices");
            return ge::GRAPH_FAILED;
        }
        p.widths[i] = width;
        p.slots = slots;
    }
    auto *platform = context->GetPlatformInfo();
    LORA_CHECK_NOT_NULL(platform);
    p.cores = platform_ascendc::PlatformAscendC(platform).GetCoreNumAiv();
    if (p.cores == 0) {
        LORA_LOG_ERROR("Could not determine the number of vector cores");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

template <typename T>
ge::graphStatus PlanGrid(gert::TilingContext *context, const Projection &p, uint64_t units, T &data)
{
    if (units > UINT32_MAX) {
        LORA_LOG_ERROR("Invalid number of LoRA work units");
        return ge::GRAPH_FAILED;
    }
    data.batch = p.batch;
    data.slots = p.slots;
    data.rank = p.rank;
    data.units = units;
    // For a direct ACLNN invocation with no tokens, launch one idle block.
    data.unitsPerCore = units == 0 ? 1 : lora::CeilDiv<uint64_t>(units, p.cores);
    context->SetBlockDim(units == 0 ? 1 : lora::CeilDiv<uint64_t>(units, data.unitsPerCore));
    context->SetTilingKey(0);
    size_t *workspace = context->GetWorkspaceSizes(1);
    LORA_CHECK_NOT_NULL(workspace);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling::lora_fused
