# SPDX-License-Identifier: Apache-2.0
"""TorchAir Ascend IR converters for the 910B LoRA operators."""

from functools import cache

import torch

_LORA_OPS = (
    "bgmv_shrink",
    "bgmv_expand_",
    "lora_shrink_fused",
    "lora_expand_fused",
    "combined_lora_idx_finalize",
    "add_lora_swiglu_quant",
)


def register_lora_ge_converters() -> bool:
    """Call before compiling a TorchAir GE graph.

    Return False when the extension or TorchAir is unavailable. A later call
    can retry after the dependencies are loaded. ACL Graph needs no converters.
    """
    if not all(hasattr(torch.ops.lora_aclnn, op) for op in _LORA_OPS):
        return False
    try:
        _register_converters()
    except ModuleNotFoundError as exc:
        if exc.name != "torchair":
            raise
        return False
    return True


@cache
def _register_converters() -> None:
    # TorchAir is optional on eager and npugraph_ex workers.
    from torchair import ge, register_fx_node_ge_converter

    ops = torch.ops.lora_aclnn

    # TorchAir calls mutable converters with schema keyword arguments and
    # resolves the updated tensor by matching the last GE node's input/output
    # names. The three ref-only Torch ops themselves return None.
    @register_fx_node_ge_converter(ops.bgmv_shrink.default)
    def bgmv_shrink(x, weight, indices, y, scale):
        ge.custom_op(
            "BgmvShrink",
            inputs={"x": x, "weight": weight, "indices": indices, "y": y},
            attrs={"scale": ge.attr.Float(scale)},
            outputs=["y"],
        )

    @register_fx_node_ge_converter(ops.bgmv_expand_.default)
    def bgmv_expand_(x, weight, indices, y, slice_offset, slice_size):
        ge.custom_op(
            "BgmvExpand",
            inputs={"x": x, "weight": weight, "indices": indices, "y": y},
            attrs={"slice_offset": ge.attr.Int(slice_offset), "slice_size": ge.attr.Int(slice_size)},
            outputs=["y"],
        )

    @register_fx_node_ge_converter(ops.lora_shrink_fused.default)
    def lora_shrink_fused(x, wa0, wa1, wa2, wa3, indices, num_slices, scale):
        return ge.custom_op(
            "LoraShrinkFused",
            inputs={"x": x, "wa0": wa0, "wa1": wa1, "wa2": wa2, "wa3": wa3, "indices": indices},
            attrs={"num_slices": ge.attr.Int(num_slices), "scale": ge.attr.Float(scale)},
            outputs=["z1"],
        )

    @register_fx_node_ge_converter(ops.lora_expand_fused.default)
    def lora_expand_fused(z1, wb0, wb1, wb2, wb3, indices, y, add_inputs):
        ge.custom_op(
            "LoraExpandFused",
            inputs={"z1": z1, "wb0": wb0, "wb1": wb1, "wb2": wb2, "wb3": wb3, "indices": indices, "y": y},
            attrs={"add_inputs": ge.attr.Bool(add_inputs)},
            outputs=["y"],
        )

    @register_fx_node_ge_converter(ops.combined_lora_idx_finalize.default)
    def combined_lora_idx_finalize(
        dest, topk_ids, lora_indices, adapter_enabled, inv, first_expert_idx, num_experts, top_k
    ):
        return ge.custom_op(
            "CombinedLoraIdxFinalize",
            inputs={
                "dest": dest,
                "topk_ids": topk_ids,
                "lora_indices": lora_indices,
                "adapter_enabled": adapter_enabled,
                "inv": inv,
            },
            attrs={
                "first_expert_idx": ge.attr.Int(first_expert_idx),
                "num_experts": ge.attr.Int(num_experts),
                "top_k": ge.attr.Int(top_k),
            },
            outputs=["out"],
        )

    @register_fx_node_ge_converter(ops.add_lora_swiglu_quant.default)
    def add_lora_swiglu_quant(gate_up, delta=None, swiglu_limit=0.0):
        return ge.custom_op(
            "AddLoraSwigluQuant",
            inputs={"gate_up": gate_up, "delta": delta},
            attrs={"swiglu_limit": ge.attr.Float(swiglu_limit)},
            outputs=["act", "y", "scale"],
        )
