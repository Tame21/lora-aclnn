# SPDX-License-Identifier: Apache-2.0
"""Test the TorchAir GE contracts without installing TorchAir or loading an NPU extension."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lora_aclnn import ge_converters


class TestLoraGeConverters(unittest.TestCase):
    def setUp(self):
        self.converters = {}
        self.ops = SimpleNamespace(**{name: SimpleNamespace(default=name) for name in ge_converters._LORA_OPS})
        self.custom_op = Mock()
        self.torchair = SimpleNamespace(
            register_fx_node_ge_converter=self._register,
            ge=SimpleNamespace(
                custom_op=self.custom_op,
                attr=SimpleNamespace(
                    Int=lambda value: ("Int", value),
                    Float=lambda value: ("Float", value),
                    Bool=lambda value: ("Bool", value),
                ),
            ),
        )
        torch = SimpleNamespace(ops=SimpleNamespace(lora_aclnn=self.ops))
        torch_patch = patch.object(ge_converters, "torch", torch)
        torch_patch.start()
        self.addCleanup(torch_patch.stop)
        modules_patch = patch.dict(sys.modules, {"torchair": self.torchair})
        modules_patch.start()
        self.addCleanup(modules_patch.stop)
        ge_converters._register_converters.cache_clear()
        self.addCleanup(ge_converters._register_converters.cache_clear)

    def _register(self, target):
        def decorate(converter):
            self.assertNotIn(target, self.converters)
            self.converters[target] = converter
            return converter

        return decorate

    def test_lazy_registration_and_retry(self):
        del self.ops.lora_expand_fused
        self.assertFalse(ge_converters.register_lora_ge_converters())
        self.assertFalse(self.converters)
        self.ops.lora_expand_fused = SimpleNamespace(default="lora_expand_fused")
        with patch.dict(sys.modules, {"torchair": None}):
            self.assertFalse(ge_converters.register_lora_ge_converters())
        self.assertTrue(ge_converters.register_lora_ge_converters())
        self.assertTrue(ge_converters.register_lora_ge_converters())
        self.assertEqual(len(self.converters), 8)

    def test_converter_signatures_and_ports(self):
        self.assertTrue(ge_converters.register_lora_ge_converters())
        for name, op_type, ports, attrs, outputs in (
            ("bgmv_shrink", "BgmvShrink", "x weight indices y", {"scale": ("Float", 0.25)}, ["y"]),
            ("sgmv_shrink", "SgmvShrink", "x weight indices seq_len y", {"scale": ("Float", -0.5)}, ["y"]),
            (
                "sgmv_expand",
                "SgmvExpand",
                "x weight indices seq_len y",
                {"slice_offset": ("Int", 3), "slice_size": ("Int", 80)},
                ["y"],
            ),
            (
                "bgmv_expand_",
                "BgmvExpand",
                "x weight indices y",
                {"slice_offset": ("Int", 32), "slice_size": ("Int", 256)},
                ["y"],
            ),
            (
                "lora_shrink_fused",
                "LoraShrinkFused",
                "x wa0 wa1 wa2 wa3 indices",
                {"num_slices": ("Int", 2), "scale": ("Float", 0.375)},
                ["z1"],
            ),
            (
                "lora_expand_fused",
                "LoraExpandFused",
                "z1 wb0 wb1 wb2 wb3 indices y",
                {"add_inputs": ("Bool", False)},
                ["y"],
            ),
            (
                "combined_lora_idx_finalize",
                "CombinedLoraIdxFinalize",
                "dest topk_ids lora_indices adapter_enabled inv",
                {"first_expert_idx": ("Int", 4), "num_experts": ("Int", 8), "top_k": ("Int", 2)},
                ["out"],
            ),
            (
                "add_lora_swiglu_quant",
                "AddLoraSwigluQuant",
                "gate_up delta",
                {"swiglu_limit": ("Float", 7.0)},
                ["act", "y", "scale"],
            ),
        ):
            with self.subTest(name=name):
                self.custom_op.reset_mock()
                self.custom_op.return_value = object() if len(outputs) == 1 else (object(), object(), object())
                inputs = {port: object() for port in ports.split()}
                kwargs = {key: value for key, (_, value) in attrs.items()}
                result = self.converters[name](**inputs, **kwargs)
                self.custom_op.assert_called_once_with(op_type, inputs=inputs, outputs=outputs, attrs=attrs)
                self.assertEqual(list(self.custom_op.call_args.kwargs["inputs"]), ports.split())
                self.assertIs(result, None if outputs == ["y"] else self.custom_op.return_value)

    def test_swiglu_missing_delta_preserves_port(self):
        self.assertTrue(ge_converters.register_lora_ge_converters())
        gate_up = object()
        self.converters["add_lora_swiglu_quant"](gate_up)
        self.custom_op.assert_called_once_with(
            "AddLoraSwigluQuant",
            inputs={"gate_up": gate_up, "delta": None},
            attrs={"swiglu_limit": ("Float", 0.0)},
            outputs=["act", "y", "scale"],
        )
