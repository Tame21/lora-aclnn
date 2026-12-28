/*
 * Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Combined LoRA gather index for expert routing after sorting:
 *
 *   keys = dest.to(fp32) with inactive (-1) masked to n (aten, caller)
 *   inv  = at::argsort(keys)                                (aten, caller)
 *   THIS KERNEL: per row r, p = inv[r]:
 *                    token  = p / top_k
 *                    slot   = token < num_valid_tokens ? lora_indices[token] : -1
 *                    expert = topk_ids[p] - first_expert_idx   (0 without EP)
 *                    enabled = dest[p] >= 0 && slot >= 0
 *                              && adapter_enabled[slot] != 0
 *                              && 0 <= expert < num_experts
 *                    out[r] = enabled ? slot * num_experts + expert : -1
 *
 * Active dests are unique (npu_moe_init_routing_v2), so rows [0, available)
 * gather their exact pair; inactive pairs share the trailing key tie and
 * each yields -1 (enabled requires dest >= 0), so the tie order does not
 * affect the output.
 *
 * Use vectorized UB->GM DataCopy/DataCopyPad writes for both full tiles
 * and the final partial tile.
 */

// Adapted from vLLM-Ascend csrc/kernels/combined_lora_idx.cpp for standalone ACLNN dispatch and host tiling.
#include "kernel_operator.h"
#include "combined_lora_idx_finalize_tiling.h"

namespace {

constexpr uint32_t CLI_BLOCK = COMBINED_LORA_ROWS_PER_UNIT;

template <typename DEST_T, typename TOPK_T>
class CombinedLoraIdxFinalize {
public:
    __aicore__ inline CombinedLoraIdxFinalize(AscendC::TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR dest, GM_ADDR topk, GM_ADDR lora_indices, GM_ADDR adapter_enabled,
                                GM_ADDR inv, GM_ADDR out, const CombinedLoraIdxFinalizeTilingData &data)
    {
        units_ = data.units;
        unitsPerCore_ = data.unitsPerCore;
        numPairs_ = data.numPairs;
        topK_ = data.topK;
        numValidTokens_ = data.numValidTokens;
        firstExpertIdx_ = data.firstExpertIdx;
        numExperts_ = data.numExperts;
        numSlots_ = data.numSlots;
        destGm_.SetGlobalBuffer((__gm__ DEST_T *)dest, numPairs_);
        topkGm_.SetGlobalBuffer((__gm__ TOPK_T *)topk, numPairs_);
        loraGm_.SetGlobalBuffer((__gm__ int64_t *)lora_indices, numValidTokens_);
        adapterGm_.SetGlobalBuffer((__gm__ int32_t *)adapter_enabled, numSlots_);
        invGm_.SetGlobalBuffer((__gm__ int64_t *)inv, numPairs_);
        outGm_.SetGlobalBuffer((__gm__ int64_t *)out, numPairs_);
        pipe_->InitBuffer(invBuf_, CLI_BLOCK * sizeof(int64_t));
        pipe_->InitBuffer(outBuf_, CLI_BLOCK * sizeof(int64_t));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = AscendC::GetBlockIdx();
        int64_t end = (int64_t)(blockIdx + 1) * unitsPerCore_;
        if (end > (int64_t)units_) {
            end = units_;
        }
        for (int64_t u = (int64_t)blockIdx * unitsPerCore_; u < end; ++u) {
            const uint32_t r0 = (uint32_t)u * CLI_BLOCK;
            const uint32_t len = numPairs_ - r0 < CLI_BLOCK ? numPairs_ - r0 : CLI_BLOCK;
            AscendC::LocalTensor<int64_t> inv = invBuf_.Get<int64_t>();
            AscendC::LocalTensor<int64_t> out = outBuf_.Get<int64_t>();
            if (len == CLI_BLOCK) {
                DataCopy(inv, invGm_[r0], CLI_BLOCK);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            for (uint32_t i = 0; i < len; ++i) {
                const int64_t pair = len == CLI_BLOCK ? inv.GetValue(i) : invGm_.GetValue(r0 + i);
                if (pair < 0 || pair >= numPairs_) {
                    out.SetValue(i, -1);
                    continue;
                }
                const uint32_t p = static_cast<uint32_t>(pair);
                const int64_t d = (int64_t)destGm_.GetValue(p);
                const int64_t t = (int64_t)topkGm_.GetValue(p);
                const uint32_t token = p / topK_;
                const int64_t slot = token < numValidTokens_ ? loraGm_.GetValue(token) : -1;
                const uint64_t expert = static_cast<uint64_t>(t) - static_cast<uint64_t>(firstExpertIdx_);
                const bool enabled = d >= 0 && slot >= 0 && slot < (int64_t)numSlots_
                                     && t >= firstExpertIdx_ && expert < numExperts_
                                     && adapterGm_.GetValue((uint32_t)slot) != 0;
                out.SetValue(i, enabled ? slot * numExperts_ + static_cast<int64_t>(expert) : -1);
            }
            AscendC::PipeBarrier<PIPE_V>();
            if (len == CLI_BLOCK) {
                DataCopy(outGm_[r0], out, CLI_BLOCK);
            } else {
                DataCopyPad(outGm_[r0], out, {1, (uint16_t)(len * sizeof(int64_t)), 0, 0});
            }
        }
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> invBuf_, outBuf_;
    AscendC::GlobalTensor<DEST_T> destGm_;
    AscendC::GlobalTensor<TOPK_T> topkGm_;
    AscendC::GlobalTensor<int64_t> loraGm_;
    AscendC::GlobalTensor<int32_t> adapterGm_;
    AscendC::GlobalTensor<int64_t> invGm_;
    AscendC::GlobalTensor<int64_t> outGm_;
    uint32_t units_, unitsPerCore_, numPairs_, topK_, numValidTokens_, numExperts_, numSlots_;
    int64_t firstExpertIdx_;
};

}  // namespace

extern "C" __global__ __aicore__ void combined_lora_idx_finalize(
    GM_ADDR dest, GM_ADDR topk_ids, GM_ADDR lora_indices, GM_ADDR adapter_enabled, GM_ADDR inv, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(CombinedLoraIdxFinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(CombinedLoraIdxFinalizeTilingData, data, tiling);
    (void)workspace;
    AscendC::TPipe pipe;
    CombinedLoraIdxFinalize<DTYPE_DEST, DTYPE_TOPK_IDS> op(&pipe);
    op.Init(dest, topk_ids, lora_indices, adapter_enabled, inv, out, data);
    op.Process();
}
