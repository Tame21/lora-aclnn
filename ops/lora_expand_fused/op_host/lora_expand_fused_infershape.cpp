// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"

namespace ops {
static constexpr size_t Y_INPUT = 6;

static ge::graphStatus InferShapeLoraExpandFused(gert::InferShapeContext *context)
{
    const auto *y = context->GetInputShape(Y_INPUT);
    auto *output = context->GetOutputShape(0);
    if (!y || !output || y->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    *output = *y;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLoraExpandFused(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(Y_INPUT));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LoraExpandFused)
    .InferShape(InferShapeLoraExpandFused)
    .InferDataType(InferDataTypeLoraExpandFused);
}  // namespace ops
