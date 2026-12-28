// SPDX-License-Identifier: Apache-2.0
#ifndef LORA_ACLNN_COMBINED_LORA_IDX_FINALIZE_TILING_H
#define LORA_ACLNN_COMBINED_LORA_IDX_FINALIZE_TILING_H

#include <cstdint>

constexpr uint32_t COMBINED_LORA_ROWS_PER_UNIT = 256;

struct CombinedLoraIdxFinalizeTilingData {
    int64_t firstExpertIdx;
    uint32_t units;
    uint32_t unitsPerCore;
    uint32_t numPairs;
    uint32_t topK;
    uint32_t numValidTokens;
    uint32_t numExperts;
    uint32_t numSlots;
};

#endif
