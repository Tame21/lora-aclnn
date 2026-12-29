// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "sgmv_shrink_tiling.h"
#include "gmv_routing.h"
#include "gmv_shrink.h"

extern "C" __global__ __aicore__ void sgmv_shrink(GM_ADDR x, GM_ADDR weight, GM_ADDR indices,
                                                  GM_ADDR seqLen, GM_ADDR y, GM_ADDR yRef,
                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SgmvShrinkTilingData);
    GET_TILING_DATA_WITH_STRUCT(SgmvShrinkTilingData, data, tiling);
    (void)y;
    (void)workspace;
    AscendC::TPipe pipe;
    lora_gmv::SegmentRouting routing(indices, seqLen, data.numSequences, data.batchSize);
    GmvShrink<DTYPE_WEIGHT> op(&pipe);
    op.Init(x, weight, yRef, data);
    op.Process(routing);
}
