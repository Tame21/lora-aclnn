// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

constexpr uint32_t W_IN_TILE = 8192;   // Weight elements per compute tile
constexpr uint32_t Y_OUT_TILE = 4096;  // Output elements fitting in tmpY_

struct LoraExpandFusedTilingData {
    uint32_t batch;
    uint32_t slots;
    uint32_t units;
    uint32_t unitsPerCore;
    uint32_t rank;
    uint32_t widths[4];
    uint32_t chunk;
    uint32_t chunksPerToken;
    uint32_t yWidth;
    uint32_t addInputs;
};
