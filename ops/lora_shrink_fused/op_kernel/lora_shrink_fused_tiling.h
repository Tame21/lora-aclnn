// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

struct LoraShrinkFusedTilingData {
    uint32_t batch;
    uint32_t slots;
    uint32_t units;
    uint32_t unitsPerCore;
    uint32_t rank;
    uint32_t inputWidth;
    uint32_t rankBlock;
    float scale;
};
