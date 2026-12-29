// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

struct SgmvShrinkTilingData {
    uint32_t batchSize;
    uint32_t tokensPerCore;
    uint32_t numAdapters;
    uint32_t inputWidth;
    uint32_t outputWidth;
    float scale;
    uint32_t numSequences;
};
