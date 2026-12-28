/*
 * Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * z1[s,t,r] = scale * sum_h x[t,h] * A_s[slot,r,h]
 * A block streams a rank group over input tiles. Consecutive tokens using
 * the same adapter share A loads. The fp32 intermediate is [slices, batch, rank].
 */

// Adapted from vLLM-Ascend csrc/kernels/add_lora_fused.cpp for standalone ACLNN dispatch and host tiling.
#include "kernel_operator.h"
#include "lora_shrink_fused_tiling.h"

namespace {
constexpr uint32_t TILE_H = 4096;               // x / A-row tile (z1 phase)
constexpr uint32_t Z1_RANK_SUB = 4;             // batch size for MTE2 load
constexpr uint32_t Z1_TOK_SUB = 4;              // tokens per z1 unit-run
constexpr uint32_t R_MAX = 64;
}  // namespace

template <typename scalar_t>
class AddLoraZ1 {
public:
    using T = scalar_t;

    __aicore__ inline AddLoraZ1(AscendC::TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR wa0, GM_ADDR wa1, GM_ADDR wa2, GM_ADDR wa3,
                               GM_ADDR indices, GM_ADDR z1out, const LoraShrinkFusedTilingData &data)
    {
        batch_ = data.batch;
        slots_ = data.slots;
        units_ = data.units;
        unitsPerCore_ = data.unitsPerCore;
        H1_ = data.inputWidth;
        R_ = data.rank;
        rankBlock_ = data.rankBlock;
        scale_ = data.scale;
        wa_[0].SetGlobalBuffer((__gm__ T *)wa0);
        wa_[1].SetGlobalBuffer((__gm__ T *)wa1);
        wa_[2].SetGlobalBuffer((__gm__ T *)wa2);
        wa_[3].SetGlobalBuffer((__gm__ T *)wa3);
        groups_ = (R_ + rankBlock_ - 1) / rankBlock_;

        xGm_.SetGlobalBuffer((__gm__ T *)x);
        indicesGm_.SetGlobalBuffer((__gm__ int64_t *)indices, batch_);
        z1Gm_.SetGlobalBuffer((__gm__ float *)z1out);

        pipe_->InitBuffer(inQueueX_, 1, Z1_TOK_SUB * TILE_H * sizeof(T));
        pipe_->InitBuffer(inQueueWA_, 1, Z1_RANK_SUB * TILE_H * sizeof(T));
        pipe_->InitBuffer(tmpX_, TILE_H * sizeof(float));
        pipe_->InitBuffer(tmpWA_, Z1_RANK_SUB * TILE_H * sizeof(float));
        pipe_->InitBuffer(z1Prod_, TILE_H * sizeof(float));
        pipe_->InitBuffer(z1Stage_, Z1_TOK_SUB * R_MAX * sizeof(float));
        pipe_->InitBuffer(zeroRow_, R_MAX * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = AscendC::GetBlockIdx();
        int64_t end = (int64_t)(blockIdx + 1) * unitsPerCore_;
        if (end > (int64_t)units_) {
            end = units_;
        }
        bool zeroReady = false;
        uint32_t L = 1;
        for (int64_t u = (int64_t)blockIdx * unitsPerCore_; u < end; u += L) {
            // unit -> (slice, token, rank group)
            const int64_t perSlice = (int64_t)batch_ * groups_;
            uint32_t s = (uint32_t)(u / perSlice);
            int64_t rem = u % perSlice;
            int64_t t = rem / groups_;
            uint32_t g = (uint32_t)(rem % groups_);
            L = 1;
            const uint32_t r0 = g * rankBlock_;
            const uint32_t r1 = (r0 + rankBlock_ > R_) ? R_ : (r0 + rankBlock_);
            int64_t slot = indicesGm_.GetValue(t);
            if (slot < 0 || slot >= slots_) {
                // A vector clear of stage could overtake the previous active row's
                // MTE3 store. Initialize a separate, read-only row once per core.
                AscendC::LocalTensor<float> zeros = zeroRow_.Get<float>();
                if (!zeroReady) {
                    Duplicate(zeros, 0.0f, R_);
                    Sync<AscendC::HardEvent::V_MTE3>();
                    zeroReady = true;
                }
                DataCopy(z1Gm_[((int64_t)s * batch_ + t) * R_ + r0], zeros, r1 - r0);
                continue;
            }
            AscendC::LocalTensor<float> stage = z1Stage_.Get<float>();
            // run of following units sharing this slice, rank group and slot, so
            // one A load serves all of them; L == 1 is the old behaviour
            int64_t tok[Z1_TOK_SUB];
            tok[0] = t;
            while (L < Z1_TOK_SUB && u + (int64_t)L < end) {
                int64_t uu = u + (int64_t)L;
                if ((uint32_t)(uu / perSlice) != s) {
                    break;
                }
                int64_t rem2 = uu % perSlice;
                if ((uint32_t)(rem2 % groups_) != g) {
                    break;
                }
                int64_t t2 = rem2 / groups_;
                if (indicesGm_.GetValue(t2) != slot) {
                    break;
                }
                tok[L] = t2;
                ++L;
            }
            for (uint32_t j = 0; j < L; ++j) {
                AscendC::LocalTensor<float> stageJ = stage[(int32_t)(j * R_MAX)];
                for (uint32_t r = 0; r < (r1 - r0); ++r) {
                    stageJ.SetValue(r, 0.0f);
                }
            }
            const int64_t aBase = slot * (int64_t)R_ * H1_;
            for (int64_t h0 = 0; h0 < H1_; h0 += TILE_H) {
                uint32_t n = (H1_ - h0 < TILE_H) ? (H1_ - h0) : TILE_H;
                AscendC::LocalTensor<T> xAll = inQueueX_.AllocTensor<T>();
                for (uint32_t j = 0; j < L; ++j) {
                    DataCopy(xAll[j * n], xGm_[tok[j] * H1_ + h0], n);
                }
                inQueueX_.EnQue(xAll);
                xAll = inQueueX_.DeQue<T>();
                AscendC::LocalTensor<float> xF = tmpX_.Get<float>();
                AscendC::LocalTensor<float> wF = tmpWA_.Get<float>();
                AscendC::LocalTensor<float> prod = z1Prod_.Get<float>();
                for (uint32_t rb = r0; rb < r1; rb += Z1_RANK_SUB) {
                    uint32_t sub = (r1 - rb < Z1_RANK_SUB) ? (r1 - rb) : Z1_RANK_SUB;
                    AscendC::LocalTensor<T> wLocal = inQueueWA_.AllocTensor<T>();
                    if (H1_ <= TILE_H) {
                        DataCopy(wLocal, wa_[s][aBase + (int64_t)rb * H1_], sub * n);
                    } else {
                        for (uint32_t i = 0; i < sub; ++i) {
                            DataCopy(wLocal[i * n], wa_[s][aBase + (int64_t)(rb + i) * H1_ + h0], n);
                        }
                    }
                    inQueueWA_.EnQue(wLocal);
                    wLocal = inQueueWA_.DeQue<T>();
                    Cast(wF, wLocal, AscendC::RoundMode::CAST_NONE, sub * n);
                    AscendC::PipeBarrier<PIPE_V>();
                    inQueueWA_.FreeTensor(wLocal);
                    for (uint32_t j = 0; j < L; ++j) {
                        AscendC::LocalTensor<float> stageJ = stage[(int32_t)(j * R_MAX)];
                        Cast(xF, xAll[j * n], AscendC::RoundMode::CAST_NONE, n);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t i = 0; i < sub; ++i) {
                            Mul(prod, xF, wF[i * n], n);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::ReduceSum<float>(prod, prod, prod, n);
                            AscendC::PipeBarrier<PIPE_V>();
                            stageJ.SetValue(rb + i - r0,
                                            stageJ.GetValue(rb + i - r0) + prod.GetValue(0));
                        }
                    }
                }
                inQueueX_.FreeTensor(xAll);
            }
            // fold scale (fp32, same rounding as the v1 vector Muls) and
            // write this group's segment to the GM workspace (32B-aligned:
            // rankBlock is a multiple of 8 and R % 8 == 0)
            for (uint32_t j = 0; j < L; ++j) {
                AscendC::LocalTensor<float> stageJ = stage[(int32_t)(j * R_MAX)];
                for (uint32_t r = 0; r < (r1 - r0); ++r) {
                    stageJ.SetValue(r, stageJ.GetValue(r) * scale_);
                }
            }
            // SetValue writes on the scalar pipe. Hand the whole run to MTE3
            // and wait for its reads before reusing stage on this core.
            Sync<AscendC::HardEvent::S_MTE3>();
            for (uint32_t j = 0; j < L; ++j) {
                AscendC::LocalTensor<float> stageJ = stage[(int32_t)(j * R_MAX)];
                DataCopy(z1Gm_[((int64_t)s * batch_ + tok[j]) * R_ + r0], stageJ, r1 - r0);
            }
            if (u + L < end) {
                Sync<AscendC::HardEvent::MTE3_S>();
            }
        }
    }

private:
    template <AscendC::HardEvent event>
    __aicore__ inline void Sync()
    {
        const auto id = static_cast<int32_t>(pipe_->FetchEventID(event));
        AscendC::SetFlag<event>(id);
        AscendC::WaitFlag<event>(id);
    }

    AscendC::TPipe *pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX_, inQueueWA_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpX_, tmpWA_, z1Stage_, z1Prod_, zeroRow_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<T> wa_[4];
    AscendC::GlobalTensor<int64_t> indicesGm_;
    AscendC::GlobalTensor<float> z1Gm_;
    uint32_t batch_, slots_, units_, unitsPerCore_, H1_, R_, rankBlock_, groups_;
    float scale_;
};

extern "C" __global__ __aicore__ void lora_shrink_fused(
    GM_ADDR x, GM_ADDR wa0, GM_ADDR wa1, GM_ADDR wa2, GM_ADDR wa3, GM_ADDR indices,
    GM_ADDR z1, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LoraShrinkFusedTilingData);
    GET_TILING_DATA_WITH_STRUCT(LoraShrinkFusedTilingData, data, tiling);
    (void)workspace;
    AscendC::TPipe pipe;
    AddLoraZ1<DTYPE_X> op(&pipe);
    op.Init(x, wa0, wa1, wa2, wa3, indices, z1, data);
    op.Process();
}
