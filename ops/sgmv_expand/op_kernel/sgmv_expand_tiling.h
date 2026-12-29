// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

struct SgmvExpandTilingData {
    uint32_t batchSize;
    uint32_t tokensPerCore;
    uint32_t numAdapters;
    uint32_t inputWidth;
    uint32_t outputWidth;
    uint32_t sliceOffset;
    uint32_t sliceSize;
    uint32_t numSequences;
};
