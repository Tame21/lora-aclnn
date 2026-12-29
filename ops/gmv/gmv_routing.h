// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace lora_gmv {
class TokenRouting {
public:
    __aicore__ inline TokenRouting(GM_ADDR indices, uint32_t rows)
    {
        indices_.SetGlobalBuffer((__gm__ int64_t *)indices, rows);
    }

    __aicore__ inline int64_t Slot(int64_t row)
    {
        return indices_.GetValue(row);
    }

private:
    AscendC::GlobalTensor<int64_t> indices_;
};

// As in vLLM-Ascend sgmv_shrink/sgmv_expand, lengths are counts, not
// prefix sums. Each AIV visits a contiguous row range in ascending order.
// Advance once per segment on this core, even when its first row is in
// the middle of a sequence. No expanded token-index tensor is needed.
class SegmentRouting {
public:
    __aicore__ inline SegmentRouting(GM_ADDR indices, GM_ADDR seqLen, uint32_t segments, uint32_t rows)
        : segments_(segments), rows_(rows)
    {
        if (segments != 0) {
            indices_.SetGlobalBuffer((__gm__ int64_t *)indices, segments);
            lengths_.SetGlobalBuffer((__gm__ int64_t *)seqLen, segments);
        }
    }

    __aicore__ inline int64_t Slot(int64_t row)
    {
        while (row >= end_) {
            if (next_ == segments_) {
                return -1;  // The rest of the batch is padding.
            }
            const uint32_t segment = next_++;
            const int64_t length = lengths_.GetValue(segment);
            if (length <= 0) {
                continue;
            }
            // Clamp before adding, even for an INT64_MAX length.
            end_ += length < rows_ - end_ ? length : rows_ - end_;
            if (row < end_) {
                slot_ = indices_.GetValue(segment);
            }
        }
        return slot_;
    }

private:
    AscendC::GlobalTensor<int64_t> indices_;
    AscendC::GlobalTensor<int64_t> lengths_;
    uint32_t segments_;
    int64_t rows_;
    uint32_t next_ = 0;
    int64_t end_ = 0;
    int64_t slot_ = -1;
};
}  // namespace lora_gmv
