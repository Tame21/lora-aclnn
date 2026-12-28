/*
 * Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * y[t, off+j] (+)= sum_r z1[s,t,r] * B_s[slot,j,r]
 * Each block processes a chunk of the concatenated output range. Chunks can
 * straddle slice boundaries, so each intersection reads its own z1 row.
 */

// Adapted from vLLM-Ascend csrc/kernels/add_lora_fused.cpp for standalone ACLNN dispatch and host tiling.
#include "kernel_operator.h"
#include "lora_expand_fused_tiling.h"

namespace {
constexpr uint32_t NUM_BYTES_PER_REPEAT = 256;  // vector unit read granularity
constexpr uint32_t NUM_BLOCKS_PER_REPEAT = 8;
constexpr uint32_t NUM_ELEMENTS_PER_REPEAT = NUM_BYTES_PER_REPEAT / sizeof(float);
constexpr uint32_t BLOCK_REDUCE_NUM_REPEATS = W_IN_TILE / NUM_ELEMENTS_PER_REPEAT;
constexpr uint32_t PAIR_REDUCE_NUM_REPEATS_16 =
    (BLOCK_REDUCE_NUM_REPEATS * NUM_BLOCKS_PER_REPEAT + NUM_ELEMENTS_PER_REPEAT - 1)
    / NUM_ELEMENTS_PER_REPEAT;
constexpr uint32_t PAIR_REDUCE_NUM_REPEATS_32 = (PAIR_REDUCE_NUM_REPEATS_16 + 1) / 2;
constexpr uint32_t R_MAX = 64;
// reduce-tree strides (values mirror bgmv_expand's reduceSumParams):
// dst advances one 32B block per repeat; src advances 8 blocks (= 256B repeat)
constexpr uint16_t REDUCE_DST_REP_STRIDE = 1;
constexpr uint16_t REDUCE_SRC_BLK_STRIDE = 1;
constexpr uint16_t REDUCE_SRC_REP_STRIDE = 8;
}  // namespace

template <typename scalar_t>
class AddLoraZ2 {
public:
    using T = scalar_t;

    __aicore__ inline AddLoraZ2(AscendC::TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR z1in, GM_ADDR wb0, GM_ADDR wb1, GM_ADDR wb2, GM_ADDR wb3,
                               GM_ADDR indices, GM_ADDR y, GM_ADDR yOut, const LoraExpandFusedTilingData &data)
    {
        batch_ = data.batch;
        slots_ = data.slots;
        units_ = data.units;
        unitsPerCore_ = data.unitsPerCore;
        R_ = data.rank;
        chunk_ = data.chunk;
        chunksPerToken_ = data.chunksPerToken;
        yWidth_ = data.yWidth;
        addInputs_ = data.addInputs;
        totalH2_ = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            h2_[i] = data.widths[i];
            offs_[i] = totalH2_;
            totalH2_ += h2_[i];
        }
        wb_[0].SetGlobalBuffer((__gm__ T *)wb0);
        wb_[1].SetGlobalBuffer((__gm__ T *)wb1);
        wb_[2].SetGlobalBuffer((__gm__ T *)wb2);
        wb_[3].SetGlobalBuffer((__gm__ T *)wb3);

        z1Gm_.SetGlobalBuffer((__gm__ float *)z1in);
        indicesGm_.SetGlobalBuffer((__gm__ int64_t *)indices, batch_);
        yGm_.SetGlobalBuffer((__gm__ T *)y);
        yOutGm_.SetGlobalBuffer((__gm__ T *)yOut);

        pipe_->InitBuffer(z1Buf_, R_MAX * sizeof(float));
        pipe_->InitBuffer(dupBuf_, NUM_ELEMENTS_PER_REPEAT * sizeof(float));
        pipe_->InitBuffer(inQueueW_, 1, W_IN_TILE * sizeof(T));
        pipe_->InitBuffer(tmpW_, W_IN_TILE * sizeof(float));
        pipe_->InitBuffer(inQueueY_, 1, Y_OUT_TILE * sizeof(T));
        pipe_->InitBuffer(outQueueY_, 1, Y_OUT_TILE * sizeof(T));
        pipe_->InitBuffer(tmpY_, Y_OUT_TILE * sizeof(float));
        pipe_->InitBuffer(yInF_, Y_OUT_TILE * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = AscendC::GetBlockIdx();
        int64_t end = (int64_t)(blockIdx + 1) * unitsPerCore_;
        if (end > (int64_t)units_) {
            end = units_;
        }
        for (int64_t u = (int64_t)blockIdx * unitsPerCore_; u < end; ++u) {
            int64_t t = u / chunksPerToken_;
            uint32_t c = (uint32_t)(u % chunksPerToken_);
            int64_t slot = indicesGm_.GetValue(t);
            uint32_t gs = c * chunk_;
            uint32_t ge = (totalH2_ - gs < chunk_) ? totalH2_ : gs + chunk_;
            const uint64_t yRow = (uint64_t)t * yWidth_;
            if (slot < 0 || slot >= slots_) {
                // The ACLNN output aliases y. Only overwrite mode changes inactive rows.
                if (!addInputs_) {
                    ZeroRange(yRow + gs, ge - gs);
                }
                continue;
            }
            // process the chunk's intersection with each slice (z1 is
            // per-slice: A_s differs, so each intersection loads its own
            // z1 row from the [S][B][R] workspace)
            for (uint32_t s = 0; s < 4; ++s) {
                uint32_t a, b;
                if (IntersectSlice(s, gs, ge, a, b)) {
                    RangeSlice(t, s, slot, a - offs_[s], b - offs_[s], yRow + a);
                }
            }
        }
    }

private:
    // intersect the chunk [gs, ge) with slice s's range; empty for padding
    // slices (h2 == 0 gives b == offs_[s] <= a) — no separate skip needed
    __aicore__ inline bool IntersectSlice(uint32_t s, uint32_t gs, uint32_t ge, uint32_t &a,
                                           uint32_t &b)
    {
        a = gs > offs_[s] ? gs : offs_[s];
        b = ge < (offs_[s] + h2_[s]) ? ge : (offs_[s] + h2_[s]);
        return a < b;
    }

    // z1 workspace is [S][B][R]: each slice intersection reads its own row,
    // then replicates it into one 256B repeat for the repeat-mask dot
    __aicore__ inline void PrepareZ1(int64_t t, uint32_t s)
    {
        AscendC::LocalTensor<float> z1 = z1Buf_.Get<float>();
        AscendC::LocalTensor<float> dup = dupBuf_.Get<float>();
        DataCopy(z1, z1Gm_[((int64_t)s * batch_ + t) * R_], R_);
        AscendC::PipeBarrier<PIPE_MTE2>();
        for (uint32_t i = 0; i < NUM_ELEMENTS_PER_REPEAT; i += R_) {
            for (uint32_t j = 0; j < R_; ++j) {
                dup.SetValue(i + j, z1.GetValue(j));
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInW(int64_t slot, uint32_t slice, uint64_t wElemOff,
                                   int32_t numElements)
    {
        AscendC::LocalTensor<T> wLocal = inQueueW_.AllocTensor<T>();
        const uint64_t slotOff = (uint64_t)slot * h2_[slice] * R_;
        DataCopy(wLocal, wb_[slice][slotOff + wElemOff], numElements);
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void CopyInY(uint64_t yAddr, int32_t numElements)
    {
        AscendC::LocalTensor<T> yLocal = inQueueY_.AllocTensor<T>();
        DataCopy(yLocal, yGm_[yAddr], numElements);
        inQueueY_.EnQue(yLocal);
    }

    // dot(dup vs one B tile) -> yTile[progress...]; bgmv_expand Compute
    __aicore__ inline void ComputeTile(int32_t progress,
                                       int32_t blockReduceRepeatCount = BLOCK_REDUCE_NUM_REPEATS,
                                       int32_t pairReduceRepeat16 = PAIR_REDUCE_NUM_REPEATS_16,
                                       int32_t pairReduceRepeat32 = PAIR_REDUCE_NUM_REPEATS_32)
    {
        AscendC::LocalTensor<float> yLocal = tmpY_.Get<float>();
        AscendC::LocalTensor<float> dup = dupBuf_.Get<float>();
        AscendC::LocalTensor<T> wLocal = inQueueW_.DeQue<T>();
        AscendC::LocalTensor<float> wTmp = tmpW_.Get<float>();

        Cast(wTmp, wLocal, AscendC::RoundMode::CAST_NONE, NUM_ELEMENTS_PER_REPEAT, blockReduceRepeatCount,
             castParams_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueW_.FreeTensor(wLocal);

        Mul(wTmp, dup, wTmp, NUM_ELEMENTS_PER_REPEAT, blockReduceRepeatCount, dotProductParams_);
        AscendC::PipeBarrier<PIPE_V>();

        if (R_ == 8) {
            // one output per 32B block: the intra-block reduction IS the
            // full dot (bgmv_expand's rank-8 shape)
            BlockReduceSum(yLocal[progress], wTmp, blockReduceRepeatCount,
                           NUM_ELEMENTS_PER_REPEAT, REDUCE_DST_REP_STRIDE,
                           REDUCE_SRC_BLK_STRIDE, REDUCE_SRC_REP_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (R_ == 16) {
            BlockReduceSum(wTmp, wTmp, blockReduceRepeatCount, NUM_ELEMENTS_PER_REPEAT,
                           REDUCE_DST_REP_STRIDE, REDUCE_SRC_BLK_STRIDE, REDUCE_SRC_REP_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(yLocal[progress], wTmp, pairReduceRepeat16, NUM_ELEMENTS_PER_REPEAT,
                          REDUCE_DST_REP_STRIDE, REDUCE_SRC_BLK_STRIDE,
                          REDUCE_SRC_REP_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (R_ == 32) {
            BlockReduceSum(wTmp, wTmp, blockReduceRepeatCount, NUM_ELEMENTS_PER_REPEAT,
                           REDUCE_DST_REP_STRIDE, REDUCE_SRC_BLK_STRIDE, REDUCE_SRC_REP_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(wTmp, wTmp, pairReduceRepeat16, NUM_ELEMENTS_PER_REPEAT,
                          REDUCE_DST_REP_STRIDE, REDUCE_SRC_BLK_STRIDE,
                          REDUCE_SRC_REP_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(yLocal[progress], wTmp, pairReduceRepeat32, NUM_ELEMENTS_PER_REPEAT,
                          REDUCE_DST_REP_STRIDE, REDUCE_SRC_BLK_STRIDE,
                          REDUCE_SRC_REP_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
        } else {  // R_ == 64
            BlockReduceSum(wTmp, wTmp, blockReduceRepeatCount, NUM_ELEMENTS_PER_REPEAT,
                           REDUCE_DST_REP_STRIDE, REDUCE_SRC_BLK_STRIDE, REDUCE_SRC_REP_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
            BlockReduceSum(yLocal[progress], wTmp, pairReduceRepeat16, NUM_ELEMENTS_PER_REPEAT,
                           REDUCE_DST_REP_STRIDE, REDUCE_SRC_BLK_STRIDE, REDUCE_SRC_REP_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    // y[t, yAddr..yAddr+len) (+)= tmpY (cast fp32 -> T)
    __aicore__ inline void ScaleOutput(int32_t numElements)
    {
        AscendC::LocalTensor<float> yLocal = tmpY_.Get<float>();
        if (addInputs_) {
            AscendC::LocalTensor<T> yInLocal = inQueueY_.DeQue<T>();
            AscendC::LocalTensor<float> yInF = yInF_.Get<float>();
            Cast(yInF, yInLocal, AscendC::RoundMode::CAST_NONE, numElements);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueY_.FreeTensor(yInLocal);
            Add(yLocal, yLocal, yInF, numElements);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::LocalTensor<T> yOutLocal = outQueueY_.AllocTensor<T>();
        Cast(yOutLocal, yLocal, AscendC::RoundMode::CAST_RINT, numElements);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY_.EnQue(yOutLocal);
    }

    __aicore__ inline void CopyOut(uint64_t yAddr, int32_t numElements)
    {
        AscendC::LocalTensor<T> yOutLocal = outQueueY_.DeQue<T>();
        DataCopy(yOutGm_[yAddr], yOutLocal, numElements);
        outQueueY_.FreeTensor(yOutLocal);
    }

    __aicore__ inline void ZeroRange(uint64_t yAddr, uint32_t len)
    {
        AscendC::LocalTensor<T> yOut = outQueueY_.AllocTensor<T>();
        // Both output dtypes represent +0 with the same 16 zero bits.
        Duplicate(yOut.template ReinterpretCast<half>(), static_cast<half>(0), len);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY_.EnQue(yOut);
        yOut = outQueueY_.DeQue<T>();
        DataCopy(yOutGm_[yAddr], yOut, len);
        outQueueY_.FreeTensor(yOut);
        AscendC::PipeBarrier<PIPE_MTE3>();
    }

    // Process outputs [la, lb) of slice `s`, writing y at yAddr (= row + la).
    // Unified full-tile + remainder path (merges v1's main loop and
    // ComputeLastIteration); start offsets are multiples of 16 (chunk and
    // slice boundaries), W reads at la*R elements are 32B-aligned, and the
    // remainder W count rem*R is a multiple of 64 (rem % 16, R % 8).
    __aicore__ inline void RangeSlice(int64_t t, uint32_t s, int64_t slot, uint32_t la,
                                      uint32_t lb, uint64_t yAddr)
    {
        PrepareZ1(t, s);
        const uint32_t len = lb - la;
        const uint32_t outPerTile = W_IN_TILE / R_;
        if (addInputs_) {
            CopyInY(yAddr, len);
        }
        uint32_t nFull = len / outPerTile;
        uint32_t rem = len - nFull * outPerTile;
        for (uint32_t i = 0; i < nFull; ++i) {
            CopyInW(slot, s, (uint64_t)(la + i * outPerTile) * R_, W_IN_TILE);
            ComputeTile(i * outPerTile);
        }
        if (rem != 0) {
            uint32_t remW = rem * R_;
            CopyInW(slot, s, (uint64_t)(la + nFull * outPerTile) * R_, remW);
            int32_t lastRepeatCount = remW / NUM_ELEMENTS_PER_REPEAT;
            int32_t pair16 = (lastRepeatCount * NUM_BLOCKS_PER_REPEAT + NUM_ELEMENTS_PER_REPEAT - 1)
                             / NUM_ELEMENTS_PER_REPEAT;
            int32_t pair32 = (pair16 + 1) / 2;
            ComputeTile(nFull * outPerTile, lastRepeatCount, pair16, pair32);
        }
        ScaleOutput(len);
        CopyOut(yAddr, len);
    }

    AscendC::TPipe *pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueW_, inQueueY_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueueY_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> z1Buf_, dupBuf_, tmpW_, tmpY_, yInF_;
    AscendC::GlobalTensor<T> wb_[4];
    AscendC::GlobalTensor<T> yGm_, yOutGm_;
    AscendC::GlobalTensor<int64_t> indicesGm_;
    AscendC::GlobalTensor<float> z1Gm_;
    uint32_t batch_, slots_, units_, unitsPerCore_, R_, chunk_, chunksPerToken_, yWidth_, addInputs_;
    uint32_t h2_[4];
    uint32_t offs_[4];
    uint32_t totalH2_;

    // repeat layouts copied from bgmv_expand (block=32B, 8 blocks per
    // repeat); reduce strides live in the named constants above
    AscendC::UnaryRepeatParams castParams_ = {1, 1, 8, 4};
    AscendC::BinaryRepeatParams dotProductParams_ = {1, 1, 1, 8, 0, 8};
};

extern "C" __global__ __aicore__ void lora_expand_fused(
    GM_ADDR z1, GM_ADDR wb0, GM_ADDR wb1, GM_ADDR wb2, GM_ADDR wb3, GM_ADDR indices,
    GM_ADDR y, GM_ADDR y_ref, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LoraExpandFusedTilingData);
    GET_TILING_DATA_WITH_STRUCT(LoraExpandFusedTilingData, data, tiling);
    (void)workspace;
    AscendC::TPipe pipe;
    AddLoraZ2<DTYPE_WB0> op(&pipe);
    op.Init(z1, wb0, wb1, wb2, wb3, indices, y, y_ref, data);
    op.Process();
}
