// SPDX-License-Identifier: Apache-2.0

#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t Y_INDEX = 4;

ge::graphStatus InferSgmvShrinkShape(gert::InferShapeContext *context)
{
    const auto *y = context->GetInputShape(Y_INDEX);
    auto *out = context->GetOutputShape(0);
    if (y == nullptr || out == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *out = *y;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferSgmvShrinkType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(Y_INDEX));
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(SgmvShrink).InferShape(InferSgmvShrinkShape).InferDataType(InferSgmvShrinkType);
}  // namespace ops
