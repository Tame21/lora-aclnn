// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "sgmv_expand_tiling.h"
#include "gmv_routing.h"
#include "gmv_expand.h"

extern "C" __global__ __aicore__ void sgmv_expand(GM_ADDR x, GM_ADDR weight, GM_ADDR indices,
                                                  GM_ADDR seqLen, GM_ADDR y, GM_ADDR yRef,
                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SgmvExpandTilingData);
    GET_TILING_DATA_WITH_STRUCT(SgmvExpandTilingData, data, tiling);
    (void)workspace;
    AscendC::TPipe pipe;
    lora_gmv::SegmentRouting routing(indices, seqLen, data.numSequences, data.batchSize);
    GmvExpand<DTYPE_WEIGHT> op(&pipe);
    op.Init(x, weight, y, yRef, data);
    op.Process(routing);
}
