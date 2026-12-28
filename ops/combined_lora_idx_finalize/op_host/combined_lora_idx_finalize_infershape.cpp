// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"
#include "../../tiling_checks.h"

namespace ops {
static ge::graphStatus InferShapeCombinedLoraIdxFinalize(gert::InferShapeContext *context)
{
    const auto *dest = context->GetInputShape(0);
    auto *out = context->GetOutputShape(0);
    LORA_CHECK_NOT_NULL(dest);
    LORA_CHECK_NOT_NULL(out);
    LORA_FAIL_IF(dest->GetDimNum() != 1, "dest must be one-dimensional");
    *out = *dest;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeCombinedLoraIdxFinalize(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT64);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CombinedLoraIdxFinalize)
    .InferShape(InferShapeCombinedLoraIdxFinalize)
    .InferDataType(InferDataTypeCombinedLoraIdxFinalize);
}  // namespace ops
