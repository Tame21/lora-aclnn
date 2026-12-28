// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShapeLoraShrinkFused(gert::InferShapeContext *context)
{
    const auto *x = context->GetInputShape(0);
    const auto *wa = context->GetInputShape(1);
    const auto *attrs = context->GetAttrs();
    auto *z1 = context->GetOutputShape(0);
    if (!x || !wa || !attrs || !z1 || x->GetDimNum() != 2 || wa->GetDimNum() < 3) {
        return ge::GRAPH_FAILED;
    }
    const auto *slices = attrs->GetAttrPointer<int64_t>(0);
    if (!slices || *slices < 1 || *slices > 4) {
        return ge::GRAPH_FAILED;
    }
    z1->SetDimNum(3);
    z1->SetDim(0, *slices);
    z1->SetDim(1, x->GetDim(0));
    z1->SetDim(2, wa->GetDim(wa->GetDimNum() - 2));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLoraShrinkFused(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LoraShrinkFused)
    .InferShape(InferShapeLoraShrinkFused)
    .InferDataType(InferDataTypeLoraShrinkFused);
}  // namespace ops
