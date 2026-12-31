# SPDX-License-Identifier: Apache-2.0
"""Validate device task attribution for the Python LoRA path without an NPU."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.compare_launch import read_profile


class AdnProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.details = self.root / "worker_ascend_pt" / "ASCEND_PROFILER_OUTPUT" / "kernel_details.csv"
        self.details.parent.mkdir(parents=True)

    def write_tasks(self, *rows):
        self.details.write_text(
            "Name,Type,Accelerator Core,Duration(us)\n" + "\n".join(rows) + "\n",
            encoding="utf-8-sig",
        )

    def test_fused_separates_projection_helpers_and_copies(self):
        self.write_tasks(
            "cast,Cast,AI_VECTOR_CORE,1",
            "shrink,LoraShrinkFused,AI_VECTOR_CORE,2",
            "expand,LoraExpandFused,AI_VECTOR_CORE,3",
            "copy,MemcpyAsync,MEMCPY_ASYNC,7",
            "wait,NotifyWait,NOTIFY_WAIT,100",
            "cast,Cast,AI_VECTOR_CORE,2",
            "shrink,LoraShrinkFused,AI_VECTOR_CORE,4",
            "expand,LoraExpandFused,AI_VECTOR_CORE,6",
            "fill,MaskedFill,AI_CORE,0.5",
            "copy,Memcpy,MEMCPY,9",
        )
        result = read_profile(self.root, calls=2, kernels_per_call=2, op="fused", allow_extra=True)
        self.assertAlmostEqual(result["lora_kernel_us"], 7.5)
        self.assertAlmostEqual(result["extra_compute_us"], 1.75)
        self.assertAlmostEqual(result["device_us"], 9.25)
        self.assertAlmostEqual(result["memcpy_us"], 8.0)
        self.assertEqual(result["kernels_per_call"], 3.5)

    def test_bgmv_with_auxiliary_compute_and_copy(self):
        for op in ("bgmv_shrink", "bgmv_expand"):
            with self.subTest(op=op):
                self.write_tasks(
                    f"{op}_half,AscendC,AI_VECTOR_CORE,5",
                    "cast,Cast,AI_CORE,1",
                    "copy,MemcpyAsync,MEMCPY_ASYNC,3",
                    f"{op}_half,AscendC,AI_VECTOR_CORE,7",
                    "cast,Cast,AI_CORE,2",
                    "record,EventRecord,EVENT_RECORD,100",
                )
                result = read_profile(self.root, 2, 1, op, allow_extra=True)
                self.assertAlmostEqual(result["lora_kernel_us"], 6.0)
                self.assertAlmostEqual(result["extra_compute_us"], 1.5)
                self.assertAlmostEqual(result["device_us"], 7.5)
                self.assertAlmostEqual(result["memcpy_us"], 1.5)
                self.assertEqual(result["kernels_per_call"], 2)

    def test_extra_tasks_cannot_substitute_for_required_stages(self):
        shrink = "shrink,LoraShrinkFused,AI_VECTOR_CORE,2"
        expand = "expand,LoraExpandFused,AI_VECTOR_CORE,4"
        bgmv = "bgmv_shrink_half,AscendC,AI_VECTOR_CORE,3"
        helper = "cast,Cast,AI_CORE,1"
        cases = (
            ("missing expand", "fused", 2, [shrink, helper]),
            ("duplicate shrink", "fused", 2, [shrink, expand, shrink]),
            ("all unknown", "fused", 2, [helper, helper]),
            ("BGMV fallback", "fused", 2, [bgmv, "bgmv_expand_half,AscendC,AI_VECTOR_CORE,4"]),
            ("unexpected LoRA stage", "fused", 2, [shrink, expand, bgmv]),
            ("wrong direction", "bgmv_expand", 1, [bgmv, helper]),
            ("missing BGMV", "bgmv_shrink", 1, [helper]),
            ("duplicate BGMV", "bgmv_shrink", 1, [bgmv, bgmv]),
        )
        for label, op, expected, rows in cases:
            with self.subTest(case=label):
                self.write_tasks(*rows)
                with self.assertRaises(ValueError):
                    read_profile(self.root, 1, expected, op, allow_extra=True)

    def test_each_projection_stage_is_required_for_every_call(self):
        self.write_tasks(
            "shrink,LoraShrinkFused,AI_VECTOR_CORE,2",
            "expand,LoraExpandFused,AI_VECTOR_CORE,4",
            "shrink,LoraShrinkFused,AI_VECTOR_CORE,2",
            "cast,Cast,AI_CORE,1",
        )
        with self.assertRaises(ValueError):
            read_profile(self.root, 2, 2, "fused", allow_extra=True)

    def test_default_still_rejects_extra_compute(self):
        self.write_tasks(
            "shrink,LoraShrinkFused,AI_VECTOR_CORE,2",
            "expand,LoraExpandFused,AI_VECTOR_CORE,4",
            "cast,Cast,AI_VECTOR_CORE,1",
        )
        with self.assertRaises(ValueError):
            read_profile(self.root, 1, 2, "fused")

    def test_allow_extra_requires_an_expected_operator(self):
        self.write_tasks("bgmv_expand_half,AscendC,AI_VECTOR_CORE,4")
        with self.assertRaises(ValueError):
            read_profile(self.root, 1, 1, allow_extra=True)


if __name__ == "__main__":
    unittest.main()
