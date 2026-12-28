/*
 * Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Adapted from vLLM-Ascend csrc/kernels/add_lora_swiglu_quant.cpp for standalone ACLNN dispatch and host tiling.
#include "kernel_operator.h"
#include "lib/activation/swiglu.h"
#include "add_lora_swiglu_quant_tiling.h"

namespace {
constexpr int32_t BUFFER_NUM = 1;
constexpr uint32_t UB_BLOCK_FLOATS = 8;
constexpr float SWIGLU_BETA = 1.0f;
constexpr float INT8_MAX_VALUE = 127.0f;

template <typename scalar_t>
class AddLoraSwigluQuant {
public:
    __aicore__ inline AddLoraSwigluQuant(AscendC::TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR gateUp, GM_ADDR delta, GM_ADDR act, GM_ADDR y, GM_ADDR scale,
                                const AddLoraSwigluQuantTilingData &data)
    {
        batchSize_ = data.batchSize;
        numTokensPerCore_ = data.numTokensPerCore;
        width_ = data.width;
        hasDelta_ = data.hasDelta;
        swigluLimit_ = data.swigluLimit;
        numRowsPerTile_ = data.numRowsPerTile;
        const uint32_t tileElements = numRowsPerTile_ * width_;

        gateUpGm_.SetGlobalBuffer((__gm__ scalar_t *)gateUp);
        actGm_.SetGlobalBuffer((__gm__ scalar_t *)act);
        yGm_.SetGlobalBuffer((__gm__ int8_t *)y);
        scaleGm_.SetGlobalBuffer((__gm__ float *)scale, batchSize_);

        pipe_->InitBuffer(inQueueGateUp_, BUFFER_NUM, tileElements * 2 * sizeof(scalar_t));
        if (hasDelta_ != 0) {
            deltaGm_.SetGlobalBuffer((__gm__ scalar_t *)delta);
            pipe_->InitBuffer(inQueueDelta_, BUFFER_NUM, tileElements * 2 * sizeof(scalar_t));
        }
        pipe_->InitBuffer(outQueueAct_, BUFFER_NUM, tileElements * sizeof(scalar_t));
        pipe_->InitBuffer(outQueueY_, BUFFER_NUM, tileElements * sizeof(int8_t));
        pipe_->InitBuffer(outQueueScale_, BUFFER_NUM, SWIGLU_MAX_ROWS_PER_TILE * sizeof(float));
        pipe_->InitBuffer(gateBuffer_, tileElements * sizeof(float));
        pipe_->InitBuffer(upBuffer_, tileElements * sizeof(float));
        pipe_->InitBuffer(actBuffer_, tileElements * sizeof(float));
        reducePartials_ = width_ / SWIGLU_FP32_PER_REPEAT;
        reducePitch_ = (reducePartials_ + UB_BLOCK_FLOATS - 1) / UB_BLOCK_FLOATS * UB_BLOCK_FLOATS;

        pipe_->InitBuffer(maxBuffer_, 2 * SWIGLU_MAX_ROWS_PER_TILE * UB_BLOCK_FLOATS * sizeof(float));
        pipe_->InitBuffer(rowMaxBuffer_, SWIGLU_MAX_ROWS_PER_TILE * sizeof(float));
        pipe_->InitBuffer(recipBuffer_, SWIGLU_MAX_ROWS_PER_TILE * sizeof(float));
        pipe_->InitBuffer(constBuffer_, SWIGLU_MAX_ROWS_PER_TILE * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t startIdx = AscendC::GetBlockIdx() * (int64_t)numTokensPerCore_;
        int64_t endIdx = startIdx + numTokensPerCore_;
        endIdx = endIdx > (int64_t)batchSize_ ? batchSize_ : endIdx;

        for (int64_t idx = startIdx; idx < endIdx; idx += numRowsPerTile_) {
            uint32_t numRows = (uint32_t)(endIdx - idx);
            numRows = numRows > numRowsPerTile_ ? numRowsPerTile_ : numRows;

            CopyIn(idx, numRows);
            Compute(numRows);
            CopyOut(idx, numRows);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t idx, uint32_t numRows)
    {
        int64_t offset = idx * (int64_t)width_ * 2;
        uint32_t numElements = numRows * width_ * 2;

        AscendC::LocalTensor<scalar_t> gateUpLocal = inQueueGateUp_.AllocTensor<scalar_t>();
        DataCopy(gateUpLocal, gateUpGm_[offset], numElements);
        inQueueGateUp_.EnQue(gateUpLocal);

        if (hasDelta_ != 0) {
            AscendC::LocalTensor<scalar_t> deltaLocal = inQueueDelta_.AllocTensor<scalar_t>();
            DataCopy(deltaLocal, deltaGm_[offset], numElements);
            inQueueDelta_.EnQue(deltaLocal);
        }
    }

    __aicore__ inline void Compute(uint32_t numRows)
    {
        uint32_t numElements = numRows * width_;
        AscendC::LocalTensor<float> gate = gateBuffer_.Get<float>();
        AscendC::LocalTensor<float> up = upBuffer_.Get<float>();
        AscendC::LocalTensor<float> activated = actBuffer_.Get<float>();
        AscendC::LocalTensor<float> maxs = maxBuffer_.Get<float>();

        AscendC::LocalTensor<scalar_t> gateUpLocal = inQueueGateUp_.DeQue<scalar_t>();

        // unstack (gate,up) into two distinct buffers, widen to fp32
        for (uint32_t i = 0; i < numRows; i++) {
            Cast(gate[i * width_], gateUpLocal[i * 2 * width_], AscendC::RoundMode::CAST_NONE, width_);
            Cast(up[i * width_], gateUpLocal[i * 2 * width_ + width_], AscendC::RoundMode::CAST_NONE, width_);
        }
        AscendC::PipeBarrier<PIPE_V>();
        inQueueGateUp_.FreeTensor(gateUpLocal);

        if (hasDelta_ != 0) {
            // same for lora_delta, then add
            AscendC::LocalTensor<scalar_t> deltaLocal = inQueueDelta_.DeQue<scalar_t>();
            for (uint32_t i = 0; i < numRows; i++) {
                Cast(activated[i * width_], deltaLocal[i * 2 * width_], AscendC::RoundMode::CAST_NONE, width_);
            }
            AscendC::PipeBarrier<PIPE_V>();
            Add(gate, gate, activated, numElements);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < numRows; i++) {
                Cast(activated[i * width_], deltaLocal[i * 2 * width_ + width_], AscendC::RoundMode::CAST_NONE,
                     width_);
            }
            AscendC::PipeBarrier<PIPE_V>();
            Add(up, up, activated, numElements);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueDelta_.FreeTensor(deltaLocal);
        }

        if (swigluLimit_ > 0.0f) {
            Mins(gate, gate, swigluLimit_, (int32_t)numElements);
            Maxs(up, up, -swigluLimit_, (int32_t)numElements);
            Mins(up, up, swigluLimit_, (int32_t)numElements);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // swiglu
        AscendC::SwiGLU<float, false>(activated, up, gate, SWIGLU_BETA, numElements);
        AscendC::PipeBarrier<PIPE_V>();

        // Preserve high-precision activations for the W2 LoRA projection.
        AscendC::LocalTensor<scalar_t> actLocal = outQueueAct_.AllocTensor<scalar_t>();
        Cast(actLocal, activated, AscendC::RoundMode::CAST_RINT, numElements);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueAct_.EnQue(actLocal);

        // reuse gate buffer as tmp for abs values
        Abs(gate, activated, numElements);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<float> rowMax = rowMaxBuffer_.Get<float>();
        // Pass 1: W/64 maxima per row, with each row starting at a 32-byte boundary.
        for (uint32_t i = 0; i < numRows; i++) {
            AscendC::WholeReduceMax<float>(
                maxs[i * reducePitch_], gate[i * width_], (int32_t)SWIGLU_FP32_PER_REPEAT,
                (int32_t)reducePartials_, 1, 1, (int32_t)UB_BLOCK_FLOATS, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Pass 2: combine up to 64 partial maxima into one contiguous maximum per row.
        AscendC::WholeReduceMax<float>(
            rowMax, maxs, (int32_t)reducePartials_,
            (int32_t)numRows,
            1,
            1,
            (int32_t)(reducePitch_ / UB_BLOCK_FLOATS),
            AscendC::ReduceOrder::ORDER_ONLY_VALUE
        );
        AscendC::PipeBarrier<PIPE_V>();

        // maxs -> scales
        AscendC::LocalTensor<float> scaleLocal = outQueueScale_.AllocTensor<float>();
        Muls(scaleLocal, rowMax, 1.0f / INT8_MAX_VALUE, numRows);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueScale_.EnQue(scaleLocal);

        // precompute 127.0f / max per-row
        AscendC::LocalTensor<float> recip = recipBuffer_.Get<float>();
        AscendC::LocalTensor<float> ones = constBuffer_.Get<float>();
        Duplicate(ones, INT8_MAX_VALUE, (int32_t)numRows);
        AscendC::PipeBarrier<PIPE_V>();
        Div(recip, ones, rowMax, numRows);
        AscendC::PipeBarrier<PIPE_V>();

        // repeats values into blocks (1, 2, 3) -> [1] * 8 + [2] * 8 + [3] * 8
        // Reuse the maxs buffer for the zero-stride broadcast below.
        AscendC::Brcb(
            maxs, // dst
            recip, // src
            (uint8_t)((numRows + UB_BLOCK_FLOATS - 1) / UB_BLOCK_FLOATS),  // repeatTime: ceil(numRows, 8 floats per block)
            AscendC::BrcbRepeatParams(
                1,                // dstBlkStride: stride between blocks in repeat
                UB_BLOCK_FLOATS   // dstRepStride: stride inside each blocks
            )
        );
        AscendC::PipeBarrier<PIPE_V>();

        // scaling activations

        // set 0-strides to broadcast scales to row elements
        AscendC::BinaryRepeatParams bcast(
            1,                // dstBlkStride:  blocks contiguous within a repeat
            1,                // src0BlkStride: ditto, activations stream normally
            0,                // src1BlkStride: pin to one block, do not walk the scales
            UB_BLOCK_FLOATS,  // dstRepStride:  8 BLOCKS = the 64 fp32 per repeat
            UB_BLOCK_FLOATS,  // src0RepStride: 8 BLOCKS = the 64 fp32 per repeat
            0                 // src1RepStride: pin across repeats too, one scale per row
        );
        for (uint32_t i = 0; i < numRows; i++) {
            Mul(activated[i * width_], activated[i * width_], maxs[i * UB_BLOCK_FLOATS],
                (int32_t)SWIGLU_FP32_PER_REPEAT, (uint8_t)reducePartials_, bcast);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // there is no fp32 -> int8 cast, so we do fp32->half->int8 in quant path
        AscendC::LocalTensor<half> halfLocal = up.ReinterpretCast<half>();
        Cast(halfLocal, activated, AscendC::RoundMode::CAST_RINT, numElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();
        Cast(yLocal, halfLocal, AscendC::RoundMode::CAST_RINT, numElements);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void CopyOut(int64_t idx, uint32_t numRows)
    {
        int64_t offset = idx * (int64_t)width_;
        uint32_t numElements = numRows * width_;

        AscendC::LocalTensor<scalar_t> actLocal = outQueueAct_.DeQue<scalar_t>();
        DataCopy(actGm_[offset], actLocal, numElements);
        outQueueAct_.FreeTensor(actLocal);

        AscendC::LocalTensor<int8_t> yLocal = outQueueY_.DeQue<int8_t>();
        DataCopy(yGm_[offset], yLocal, numElements);
        outQueueY_.FreeTensor(yLocal);

        AscendC::LocalTensor<float> scaleLocal = outQueueScale_.DeQue<float>();
        AscendC::DataCopyExtParams scaleParams{1, numRows * (uint32_t)sizeof(float), 0, 0, 0};
        AscendC::DataCopyPad(scaleGm_[idx], scaleLocal, scaleParams);
        outQueueScale_.FreeTensor(scaleLocal);
    }

    AscendC::TPipe *pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueGateUp_, inQueueDelta_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueAct_, outQueueY_, outQueueScale_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> gateBuffer_, upBuffer_, actBuffer_, maxBuffer_,
        rowMaxBuffer_, recipBuffer_, constBuffer_;
    AscendC::GlobalTensor<scalar_t> gateUpGm_;
    AscendC::GlobalTensor<scalar_t> deltaGm_;
    AscendC::GlobalTensor<scalar_t> actGm_;
    AscendC::GlobalTensor<int8_t> yGm_;
    AscendC::GlobalTensor<float> scaleGm_;
    uint32_t batchSize_;
    uint32_t numTokensPerCore_;
    uint32_t width_;
    uint32_t hasDelta_;
    float swigluLimit_;
    uint32_t numRowsPerTile_;
    uint32_t reducePartials_;
    uint32_t reducePitch_;
};
}  // namespace

extern "C" __global__ __aicore__ void add_lora_swiglu_quant(
    GM_ADDR gate_up, GM_ADDR delta, GM_ADDR act, GM_ADDR y, GM_ADDR scale, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AddLoraSwigluQuantTilingData);
    GET_TILING_DATA_WITH_STRUCT(AddLoraSwigluQuantTilingData, data, tiling);
    (void)workspace;
    AscendC::TPipe pipe;
    AddLoraSwigluQuant<DTYPE_GATE_UP> op(&pipe);
    op.Init(gate_up, delta, act, y, scale, data);
    op.Process();
}
