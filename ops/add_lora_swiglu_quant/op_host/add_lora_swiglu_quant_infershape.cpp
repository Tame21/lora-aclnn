// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"
#include "../../tiling_checks.h"

namespace ops {
static ge::graphStatus InferShapeAddLoraSwigluQuant(gert::InferShapeContext *context)
{
    const auto *gateUp = context->GetInputShape(0);
    auto *act = context->GetOutputShape(0);
    auto *y = context->GetOutputShape(1);
    auto *scale = context->GetOutputShape(2);
    LORA_CHECK_NOT_NULL(gateUp);
    LORA_CHECK_NOT_NULL(act);
    LORA_CHECK_NOT_NULL(y);
    LORA_CHECK_NOT_NULL(scale);
    LORA_FAIL_IF(gateUp->GetDimNum() != 2, "gate_up must be [T, 2W]");

    const int64_t twoWidth = gateUp->GetDim(1);
    LORA_FAIL_IF(twoWidth >= 0 && twoWidth % 2 != 0, "gate_up width must be even");
    *act = *gateUp;
    act->SetDim(1, twoWidth < 0 ? twoWidth : twoWidth / 2);
    *y = *act;
    scale->SetDimNum(1);
    scale->SetDim(0, gateUp->GetDim(0));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeAddLoraSwigluQuant(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, ge::DT_INT8);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddLoraSwigluQuant)
    .InferShape(InferShapeAddLoraSwigluQuant)
    .InferDataType(InferDataTypeAddLoraSwigluQuant);
}  // namespace ops
