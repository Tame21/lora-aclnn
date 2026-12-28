/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Adapted from vLLM-Ascend csrc/kernels/bgmv_expand.cpp for standalone ACLNN dispatch and host tiling.
#include "kernel_operator.h"
#include "bgmv_expand_tiling.h"

template <typename scalar_t>
class BGMVExpand {
public:
    using X_T = float;
    using W_T = scalar_t;
    using Y_T = scalar_t;

    static constexpr uint32_t COPY_BLOCK_BYTES = 32;
    static constexpr uint64_t LORA_RANK_1 = 1;
    static constexpr uint64_t LORA_RANK_2 = 2;
    static constexpr uint64_t LORA_RANK_4 = 4;
    static constexpr uint64_t LORA_RANK_8 = 8;
    static constexpr uint64_t LORA_RANK_16 = 16;
    static constexpr uint64_t LORA_RANK_32 = 32;
    static constexpr uint64_t LORA_RANK_64 = 64;
    static constexpr int32_t BUFFER_NUM = 2;

    // The vector unit reads 8 blocks (32 bytes each and 256 bytes in total) of contiguous data each time.
    static constexpr int32_t NUM_BYTES_PER_REPEAT = 256;
    static constexpr int32_t NUM_BLOCKS_PER_REPEAT = 8;
    // The maximum number of elements in a single iteration is 256 / sizeof(intermediate data type).
    static constexpr int32_t NUM_ELEMENTS_PER_REPEAT = NUM_BYTES_PER_REPEAT / sizeof(float);
    // Mask is used to control the elements that participate in computation in each iteration.
    static constexpr int32_t MASK_COUNT = NUM_BYTES_PER_REPEAT / sizeof(float);
    // Refer to numOutputElementsPerInputTile_ initialization for the constraints on the following constants.
    static constexpr int32_t W_IN_TILE_NUM_ELEMENTS = 8192;
    static constexpr int32_t Y_OUT_TILE_NUM_ELEMENTS = 4096;

public:
    __aicore__ inline BGMVExpand(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR indices, GM_ADDR y, GM_ADDR yRef,
                                const BgmvExpandTilingData &data)
    {
        batchSize_ = data.batchSize;
        numTokensPerCore_ = data.tokensPerCore;
        numAdapters_ = data.numAdapters;
        maxLoRARank_ = data.inputWidth;
        outputHiddenDim_ = data.sliceSize;
        sliceOffset_ = data.sliceOffset;
        outputFullDim_ = data.outputWidth;
        singleLoRAWeightLen_ = static_cast<uint64_t>(maxLoRARank_) * outputHiddenDim_;

        xGm_.SetGlobalBuffer((__gm__ X_T *)x);
        wGm_.SetGlobalBuffer((__gm__ W_T *)weight);
        yInGm_.SetGlobalBuffer((__gm__ Y_T *)y);
        yOutGm_.SetGlobalBuffer((__gm__ Y_T *)yRef);
        indicesGm_.SetGlobalBuffer((__gm__ int64_t *)indices, batchSize_);

        pipe_->InitBuffer(inQueueX_, 1, NUM_ELEMENTS_PER_REPEAT * sizeof(X_T));
        pipe_->InitBuffer(inQueueW_, BUFFER_NUM, W_IN_TILE_NUM_ELEMENTS * sizeof(W_T));
        pipe_->InitBuffer(inQueueY_, BUFFER_NUM, Y_OUT_TILE_NUM_ELEMENTS * sizeof(Y_T));
        pipe_->InitBuffer(outQueueY_, BUFFER_NUM, Y_OUT_TILE_NUM_ELEMENTS * sizeof(Y_T));

        pipe_->InitBuffer(dupBufferX_, NUM_ELEMENTS_PER_REPEAT * sizeof(float));
        pipe_->InitBuffer(tmpBufferW_, W_IN_TILE_NUM_ELEMENTS * sizeof(float));
        pipe_->InitBuffer(inBufferY_, Y_OUT_TILE_NUM_ELEMENTS * sizeof(float));
        pipe_->InitBuffer(tmpBufferY_, Y_OUT_TILE_NUM_ELEMENTS * sizeof(float));

        // At rank 1 a weight tile would overrun the 4096-element Y buffer.
        numOutputElementsPerInputTile_ = maxLoRARank_ == LORA_RANK_1
                                              ? Y_OUT_TILE_NUM_ELEMENTS
                                              : W_IN_TILE_NUM_ELEMENTS / maxLoRARank_;
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = AscendC::GetBlockIdx();
        int64_t startIdx = blockIdx * numTokensPerCore_;
        int64_t endIdx = startIdx + numTokensPerCore_;
        if (endIdx > batchSize_) {
            endIdx = batchSize_;
        }
        for (int64_t idx = startIdx; idx < endIdx; idx++) {
            yOffset_ = outputFullDim_ * idx + sliceOffset_;

            // Set up LoRA index
            reqLoRAIndex_ = indicesGm_.GetValue(idx);
            if (reqLoRAIndex_ < 0 || reqLoRAIndex_ >= numAdapters_) {
                continue;
            }
            reqLoRAWeightOffset_ = reqLoRAIndex_ * singleLoRAWeightLen_;

            CopyInX(idx);
            for (uint32_t start = 0; start < outputHiddenDim_; start += Y_OUT_TILE_NUM_ELEMENTS) {
                const uint32_t remaining = outputHiddenDim_ - start;
                const uint32_t width = remaining < Y_OUT_TILE_NUM_ELEMENTS ? remaining : Y_OUT_TILE_NUM_ELEMENTS;
                CopyInY(start, width);
                for (uint32_t row = 0; row < width; row += numOutputElementsPerInputTile_) {
                    const uint32_t rows = width - row < numOutputElementsPerInputTile_
                                              ? width - row
                                              : numOutputElementsPerInputTile_;
                    const uint32_t count = rows * maxLoRARank_;
                    CopyInW(start + row, count);
                    // Rank divides a repeat. Extra lanes only produce unused tail outputs.
                    Compute(row, (count + NUM_ELEMENTS_PER_REPEAT - 1) / NUM_ELEMENTS_PER_REPEAT);
                }
                ScaleOutput(width);
                CopyOut(start, width);
            }
        }
    }

private:
    template <typename T>
    __aicore__ inline void CopyInput(const AscendC::LocalTensor<T> &local, const AscendC::GlobalTensor<T> &gm,
                                     uint32_t count)
    {
        if (count * sizeof(T) % COPY_BLOCK_BYTES == 0) {
            DataCopy(local, gm, count);
        } else {
            const auto bytes = static_cast<uint16_t>(count * sizeof(T));
            DataCopyPad(local, gm, AscendC::DataCopyParams{1, bytes, 0, 0}, {});
        }
    }

    __aicore__ inline void CopyInX(const int64_t idx)
    {
        AscendC::LocalTensor<X_T> xLocal = inQueueX_.AllocTensor<X_T>();
        CopyInput(xLocal, xGm_[maxLoRARank_ * idx], maxLoRARank_);
        inQueueX_.EnQue(xLocal);
        xLocal = inQueueX_.DeQue<X_T>();
        AscendC::LocalTensor<float> xDup = dupBufferX_.Get<float>();

        // Repeat one input vector across all 64 fp32 lanes.
        for (uint32_t i = 0; i < NUM_ELEMENTS_PER_REPEAT; i += maxLoRARank_) {
            for (uint32_t j = 0; j < maxLoRARank_; j++) {
                xDup.SetValue(i + j, xLocal.GetValue(j));
            }
        }
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyInY(uint32_t start, uint32_t width)
    {
        AscendC::LocalTensor<Y_T> yInLocal = inQueueY_.AllocTensor<Y_T>();
        CopyInput(yInLocal, yInGm_[yOffset_ + start], width);
        inQueueY_.EnQue(yInLocal);
    }

    __aicore__ inline void CopyInW(uint32_t row, uint32_t count)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.AllocTensor<W_T>();
        const uint64_t offset = reqLoRAWeightOffset_ + static_cast<uint64_t>(row) * maxLoRARank_;
        CopyInput(wLocal, wGm_[offset], count);
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void ScaleOutput(int32_t numElements)
    {
        AscendC::LocalTensor<float> yLocal = tmpBufferY_.Get<float>();
        AscendC::LocalTensor<Y_T> yInLocal = inQueueY_.DeQue<Y_T>();
        AscendC::LocalTensor<float> yInLocalFP32 = inBufferY_.Get<float>();
        Cast(yInLocalFP32, yInLocal, AscendC::RoundMode::CAST_NONE, numElements);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueY_.FreeTensor(yInLocal);

        Add(yLocal, yLocal, yInLocalFP32, numElements);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.AllocTensor<Y_T>();
        Cast(yOutLocal, yLocal, AscendC::RoundMode::CAST_RINT, numElements);
        AscendC::PipeBarrier<PIPE_V>();

        outQueueY_.EnQue<Y_T>(yOutLocal);
    }

    __aicore__ inline void Compute(uint32_t progress, uint32_t blockReduceRepeatCount)
    {
        const uint32_t pairReduceRepeat16 =
            (blockReduceRepeatCount * NUM_BLOCKS_PER_REPEAT + NUM_ELEMENTS_PER_REPEAT - 1) / NUM_ELEMENTS_PER_REPEAT;
        const uint32_t pairReduceRepeat32 = (pairReduceRepeat16 + 1) / 2;
        AscendC::LocalTensor<float> yLocal = tmpBufferY_.Get<float>();
        AscendC::LocalTensor<float> xDup = dupBufferX_.Get<float>();
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.DeQue<W_T>();
        AscendC::LocalTensor<float> wTmpTensor = tmpBufferW_.Get<float>();

        Cast(wTmpTensor, wLocal, AscendC::RoundMode::CAST_NONE, MASK_COUNT, blockReduceRepeatCount, castParams_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueW_.FreeTensor(wLocal);

        if (maxLoRARank_ == LORA_RANK_1) {
            Mul(yLocal[progress], xDup, wTmpTensor, MASK_COUNT, blockReduceRepeatCount, dotProductParams_);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        Mul(wTmpTensor, xDup, wTmpTensor, MASK_COUNT, blockReduceRepeatCount, dotProductParams_);
        AscendC::PipeBarrier<PIPE_V>();

        if (maxLoRARank_ == LORA_RANK_2) {
            PairReduceSum(yLocal[progress], wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                          reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (maxLoRARank_ == LORA_RANK_4) {
            // The fp32 Y input buffer is unused until ScaleOutput. Reuse its
            // 4096 lanes for the 8192 -> 4096 -> 2048 reduction.
            auto pairs = inBufferY_.Get<float>();
            PairReduceSum(pairs, wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                          reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(yLocal[progress], pairs, (blockReduceRepeatCount + 1) / 2, MASK_COUNT,
                          reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (maxLoRARank_ == LORA_RANK_8) {
            BlockReduceSum(yLocal[progress], wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (maxLoRARank_ == LORA_RANK_16) {
            BlockReduceSum(wTmpTensor, wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(yLocal[progress], wTmpTensor, pairReduceRepeat16, MASK_COUNT,
                          reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (maxLoRARank_ == LORA_RANK_32) {
            BlockReduceSum(wTmpTensor, wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(wTmpTensor, wTmpTensor, pairReduceRepeat16, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(yLocal[progress], wTmpTensor, pairReduceRepeat32, MASK_COUNT,
                          reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (maxLoRARank_ == LORA_RANK_64) {
            BlockReduceSum(wTmpTensor, wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
            BlockReduceSum(yLocal[progress], wTmpTensor, pairReduceRepeat16, MASK_COUNT,
                          reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride, reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyOut(uint32_t start, uint32_t width)
    {
        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.DeQue<Y_T>();
        if (width * sizeof(Y_T) % COPY_BLOCK_BYTES == 0) {
            DataCopy(yOutGm_[yOffset_ + start], yOutLocal, width);
        } else {
            const auto bytes = static_cast<uint16_t>(width * sizeof(Y_T));
            DataCopyPad(yOutGm_[yOffset_ + start], yOutLocal, AscendC::DataCopyParams{1, bytes, 0, 0});
        }
        outQueueY_.FreeTensor(yOutLocal);
    }

private:
    AscendC::TPipe* pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY_, inQueueW_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBufferW_, dupBufferX_, inBufferY_, tmpBufferY_;
    AscendC::GlobalTensor<X_T> xGm_;
    AscendC::GlobalTensor<W_T> wGm_;
    AscendC::GlobalTensor<Y_T> yInGm_;
    AscendC::GlobalTensor<Y_T> yOutGm_;
    AscendC::GlobalTensor<int64_t> indicesGm_;
    uint32_t batchSize_;
    uint32_t numTokensPerCore_;
    uint32_t maxLoRARank_;
    uint32_t outputHiddenDim_;
    uint32_t sliceOffset_;
    uint32_t outputFullDim_;
    uint32_t numAdapters_;
    uint64_t singleLoRAWeightLen_;
    int64_t reqLoRAIndex_;
    uint64_t reqLoRAWeightOffset_;
    uint32_t numOutputElementsPerInputTile_;
    uint64_t yOffset_;

    // The block stride is set to 1, and 8 blocks in the same repeat are processed continuously.
    // The repeat stride is 8, so the vector unit reads 8 consecutive blocks in the first repeat,
    // reads next 8 consecutive blocks in the second repeat.
    AscendC::UnaryRepeatParams castParams_ = {1, 1, 8, 4};

    // For each repeat in BlockReduceSum and PairReduceSum we should move forward only one block,
    // so we set dstRepStride = 1
    AscendC::UnaryRepeatParams reduceSumParams_ = {1, 1, 1, 8};

    // When the repeat stride is 0, the vector unit repeatedly reads and computes the first 8 consecutive blocks.
    // For xDup we repeatedly use it, so we set src0RepStride = 0
    AscendC::BinaryRepeatParams dotProductParams_ = {1, 1, 1, 8, 0, 8};

};

extern "C" __global__ __aicore__ void bgmv_expand(GM_ADDR x, GM_ADDR weight, GM_ADDR indices,
                                                  GM_ADDR y, GM_ADDR yRef, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(BgmvExpandTilingData);
    GET_TILING_DATA_WITH_STRUCT(BgmvExpandTilingData, data, tiling);
    (void)workspace;
    AscendC::TPipe pipe;
    BGMVExpand<DTYPE_WEIGHT> op(&pipe);
    op.Init(x, weight, indices, y, yRef, data);
    op.Process();
}
