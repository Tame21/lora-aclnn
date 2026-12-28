// SPDX-License-Identifier: Apache-2.0
#ifndef LORA_ACLNN_ADD_LORA_SWIGLU_QUANT_TILING_H
#define LORA_ACLNN_ADD_LORA_SWIGLU_QUANT_TILING_H

#include <cstdint>

constexpr uint32_t SWIGLU_FP32_PER_REPEAT = 64;
constexpr uint32_t SWIGLU_MAX_ROWS_PER_TILE = 16;

struct AddLoraSwigluQuantTilingData {
    uint32_t batchSize;
    uint32_t numTokensPerCore;
    uint32_t width;
    uint32_t numRowsPerTile;
    uint32_t hasDelta;
    float swigluLimit;
};

#endif
