# SPDX-License-Identifier: Apache-2.0
"""Check timing boundaries and reject incomplete profiler exports without an NPU."""

import csv
import json
import sys
import unittest
from contextlib import nullcontext
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.compare_launch import (
    SETTINGS,
    comparisons,
    load_ops,
    main,
    measure,
    observe_adn,
    options,
    prepare,
    read_profile,
    run_case,
    verify,
)


class TimingTests(unittest.TestCase):
    def test_capture_once_and_use_replay_for_both_measurements(self):
        opts = options(["--warmup", "3", "--backend", "direct"])
        graph = Mock()
        npu = Mock()
        npu.NPUGraph.return_value = graph
        npu.graph.return_value = nullcontext()
        eager = Mock()
        eager._schema = "dummy"
        bound = partial(eager)
        bound.activation = Mock()
        row = dict(op="bgmv_shrink", tokens=1, mode="graph")
        with (
            patch("tools.compare_launch.prepare", return_value=(bound, Mock(), 1.0)),
            patch("tools.compare_launch.verify", return_value=0.0) as check,
            patch("tools.compare_launch.measure", return_value={}) as timed,
            patch("tools.compare_launch.profile", return_value={}) as profiled,
        ):
            run_case(SimpleNamespace(npu=npu), Mock(), Mock(), opts, row)
        self.assertEqual(eager.call_count, opts.warmup + 1)
        self.assertEqual(bound.activation.neg_.call_count, 2)
        self.assertEqual([call.args[3] for call in check.call_args_list], [-1.0, 1.0])
        npu.graph.assert_called_once_with(graph, stream=npu.current_stream())
        self.assertIs(check.call_args.args[1], graph.replay)
        self.assertIs(timed.call_args.args[2], graph.replay)
        self.assertIs(profiled.call_args.args[2], graph.replay)

    def run_measurement(self, event_us):
        opts = SimpleNamespace(warmup=3, iters=2, repeats=3)
        clock = SimpleNamespace(ns=0, calls=0, resets=0)

        def run():
            clock.ns += 2_000
            clock.calls += 1

        def reset():
            clock.ns += 100_000
            clock.resets += 1

        def synchronize():
            clock.ns += 12_000

        stream = SimpleNamespace(synchronize=synchronize)

        class Event:
            def __init__(self, enable_timing):
                self.synchronize = synchronize

            def record(self, current):
                clock.ns += 50_000
                self.calls = clock.calls

            def elapsed_time(self, end):
                return (end.calls - self.calls) * event_us / 1000

        with patch("tools.compare_launch.perf_counter_ns", lambda: clock.ns):
            result = measure(SimpleNamespace(Event=Event), stream, run, reset, opts)
        self.assertEqual(clock.calls, opts.warmup + 2 * opts.iters * opts.repeats)
        self.assertEqual(clock.resets, 2 * opts.repeats)
        return result

    def test_host_wall_and_stream_use_separate_intervals(self):
        result = self.run_measurement(5)
        # Host excludes all waits, resets and Event records. Wall includes one
        # final 12 us wait shared by two enqueues. Events report milliseconds.
        for key, expected in (("host_us", 2), ("wall_us", 8), ("stream_us", 5)):
            self.assertEqual(result[key], expected)
            self.assertEqual(result["samples"][key], [expected] * 3)
        self.assertNotIn("device_us", result)

    def test_invalid_event_duration(self):
        for event_us in (0, -1, float("nan"), float("inf")):
            with self.subTest(event_us=event_us), self.assertRaises(ValueError):
                self.run_measurement(event_us)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.details = self.root / "worker_ascend_pt" / "ASCEND_PROFILER_OUTPUT" / "kernel_details.csv"
        self.details.parent.mkdir(parents=True)

    def test_pytorch_accelerator_core_header(self):
        self.details.write_text(
            "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),Wait Time(us),Block Num\n"
            "0,bgmv_expand_half,AscendC,AI_VECTOR_CORE,100,4.5,87,8\n"
            "0,other,AICPU,AI_CPU,101,2.3,0,1\n",
            encoding="utf-8",
        )
        result = read_profile(self.root, 1, 1)
        self.assertEqual(result["device_us"], 4.5)
        self.assertEqual(result["kernels"][0]["block_dim"], "8")

    def test_reject_fused_fallback_or_missing_stage(self):
        self.details.write_text(
            "Name,Type,Accelerator Core,Duration(us)\n"
            "add_lora_z1_half,AscendC,AI_VECTOR_CORE,2\n"
            "custom,LoraShrinkFused,AI_VECTOR_CORE,5\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            read_profile(self.root, 1, 2, "fused")

    def test_device_time_per_fused_call(self):
        self.details.write_text(
            "Name,Type,Task Type,Duration(us)\n"
            "shrink,LoraShrinkFused,AI_VECTOR_CORE,2\n"
            "expand,LoraExpandFused,MIX_AIC,4\n"
            "record,EventRecord,EVENT_RECORD,20\n"
            "wait,NotifyWait,NOTIFY_WAIT,30\n"
            "copy,MemcpyAsync,MEMCPY_ASYNC,40\n"
            "shrink,LoraShrinkFused,AI_VECTOR_CORE,3\n"
            "expand,LoraExpandFused,MIX_AIC,5\n",
            encoding="utf-8-sig",
        )
        # The CANN export can duplicate the very same device tasks.
        (self.root / "op_summary_0.csv").write_text(
            "Op Name,Task Type,Task Duration(us)\nstale,AI_CORE,100\n", encoding="utf-8"
        )
        result = read_profile(self.root, calls=2, kernels_per_call=2)
        self.assertAlmostEqual(result["device_us"], 7.0)
        self.assertEqual(result["kernels_per_call"], 2)
        self.assertTrue(result["kernels"])

    def test_cann_summary_fallback(self):
        (self.root / "op_summary_0_123.csv").write_text(
            "Op Name,Op Type,Task Type,Task Duration(μs)\n"
            "shrink,BgmvShrink,AI_CORE,1.5\n"
            "shrink,BgmvShrink,AI_CORE,2.5\n",
            encoding="utf-8",
        )
        self.assertAlmostEqual(read_profile(self.root, 2, 1)["device_us"], 2.0)

    def test_incomplete_export(self):
        with self.assertRaises(ValueError):
            read_profile(self.root, 1, 1)
        self.details.write_text("Name,Task Type\nshrink,AI_CORE\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_profile(self.root, 1, 1)
        self.details.write_text("Name,Task Type,Duration(us)\nshrink,AI_CORE,3\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_profile(self.root, 2, 1)

    def test_invalid_device_duration(self):
        for duration in ("0", "-1", "NaN", "inf", "N/A"):
            with self.subTest(duration=duration):
                self.details.write_text(f"Name,Task Type,Duration(us)\nshrink,AI_CORE,{duration}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_profile(self.root, 1, 1)


class ReportTests(unittest.TestCase):
    def report(self, backend, us):
        opts = options(["--op", "bgmv_shrink", "--tokens", "1"])
        config = {k: getattr(opts, k) for k in SETTINGS}
        rows = [
            dict(mode=m, op="bgmv_shrink", tokens=1, host_us=us, stream_us=3, wall_us=4, device_us=2)
            for m in ("graph", "eager")
        ]
        return dict(
            backend=backend, config=config, chip="mock", torch="test", torch_npu="test", env={}, device=0, results=rows
        )

    def test_offline_compare(self):
        with TemporaryDirectory() as root:
            paths = [Path(root) / name for name in ("direct.json", "aclnn.json")]
            for path, us in zip(paths, [1, 2]):
                path.write_text(json.dumps(self.report(path.stem, us)), encoding="utf-8")
            self.assertEqual(main(["--compare", *map(str, paths), "--output", root]), 0)
            with (Path(root) / "comparison.csv").open(encoding="utf-8") as f:
                eager, graph = csv.DictReader(f)
            self.assertEqual(eager["mode"], "eager")
            self.assertEqual(float(eager["host_ratio"]), 2)
            self.assertEqual(float(graph["delta_device_us"]), 0)

    def test_all_backends_are_isolated_and_merged(self):
        with TemporaryDirectory() as root:

            def worker(cmd, check):
                opts = options(cmd[2:])
                self.assertIn(opts.backend, ("direct", "aclnn", "adn"))
                self.assertEqual(opts.adn_load, "my.adn_lora_ops")
                us = {"direct": 2, "aclnn": 3, "adn": 5}[opts.backend]
                report = self.report(opts.backend, us)
                for row in report["results"]:
                    row["entry"] = "my.adn_lora_ops._k_add_lora_shrink"
                (opts.output / f"{opts.backend}.json").write_text(json.dumps(report), encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with patch("tools.compare_launch.subprocess.run", side_effect=worker) as launch:
                self.assertEqual(main(["--adn-load", "my.adn_lora_ops", "--output", root]), 0)
                self.assertEqual(launch.call_count, 3)
            csv_path = Path(root) / "comparison.csv"
            with csv_path.open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(float(rows[0]["delta_host_us"]), 1)
            self.assertEqual(float(rows[0]["adn_vs_aclnn_delta_host_us"]), 2)
            self.assertAlmostEqual(float(rows[0]["adn_vs_aclnn_host_ratio"]), 5 / 3)
            self.assertEqual(float(rows[0]["adn_vs_direct_host_ratio"]), 2.5)
            self.assertEqual(rows[1]["adn_entry"], "my.adn_lora_ops._k_add_lora_shrink")
            paths = [str(Path(root) / (name + ".json")) for name in ("direct", "aclnn", "adn")]
            self.assertEqual(main(["--compare", *paths, "--output", root]), 0)

    def test_omit_invalid_adn_values_and_check_config(self):
        a, b, c = (self.report(k, 1) for k in ("direct", "aclnn", "adn"))
        c["results"][0] = dict(op="bgmv_shrink", tokens=1, mode="graph", error="capture failed")
        row = comparisons(a, b, c)[1]
        self.assertEqual(row["adn_error"], "capture failed")
        self.assertIsNone(row["adn_vs_aclnn_host_ratio"])
        self.assertEqual(row["host_ratio"], 1)
        c["config"]["rank"] = 32
        with self.assertRaises(ValueError):
            comparisons(a, b, c)

    def test_dispatcher_evidence_for_matching_bgmv(self):
        a, b, c = (self.report(k, 1) for k in ("direct", "aclnn", "adn"))
        b["results"][1]["schema"] = "myops::bgmv_shrink(Tensor x) -> ()"
        c["results"][1]["dispatcher_calls"] = {"myops::bgmv_shrink": 1, "aten::copy_": 2}
        eager, graph = comparisons(a, b, c)
        self.assertTrue(eager["adn_same_bgmv_op"])
        self.assertIn("aten::copy_ x2", eager["adn_dispatcher_calls"])
        self.assertIsNone(graph["adn_same_bgmv_op"])
        c["results"][1]["dispatcher_calls"]["myops::bgmv_shrink"] = 2
        self.assertFalse(comparisons(a, b, c)[0]["adn_same_bgmv_op"])

    def test_reject_mismatched_runs(self):
        a, b = self.report("direct", 1), self.report("aclnn", 2)
        b["config"]["seed"] += 1
        with self.assertRaises(ValueError):
            comparisons(a, b)
        b["config"]["seed"] -= 1
        b["results"].pop()
        with self.assertRaises(ValueError):
            comparisons(a, b)

    def test_profile_failure_keeps_host_only(self):
        a, b = self.report("direct", 1), self.report("aclnn", 2)
        b["results"][0].pop("device_us")
        b["results"][0]["error"] = "bad profile"
        graph = comparisons(a, b)[1]
        self.assertIsNone(graph["device_ratio"])
        self.assertEqual(graph["host_ratio"], 2)
        self.assertEqual(graph["aclnn_error"], "bad profile")


class AdnImportTests(unittest.TestCase):
    def test_real_file_preload_and_override(self):
        with TemporaryDirectory() as tmp, patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
            path = Path(tmp) / "adn_lora_ops.py"
            path.write_text("def entry(y, x): return y\n", encoding="utf-8")
            opts = options(
                [
                    "--backend",
                    "adn",
                    "--adn-load",
                    str(path),
                    "--adn-entry",
                    "fused=entry",
                    "--adn-preload",
                    "netops",
                    "--op",
                    "fused",
                ]
            )
            with patch("tools.compare_launch.load_extension", return_value="netops.so") as preload:
                ops, meta = load_ops(None, opts)
            preload.assert_called_once_with(None, "netops")
            self.assertEqual(ops["fused"](4, 2), 4)
            self.assertEqual(meta["preload"], "netops.so")
            self.assertEqual(meta["source"], str(path.resolve()))
            self.assertIn("entry(y, x)", meta["entries"]["fused"])

    def test_no_fallback_to_native_alias(self):
        opts = options(["--backend", "adn", "--inspect", "--op", "fused"])
        with patch.dict(sys.modules, {"adn_lora_ops": SimpleNamespace(add_lora=Mock())}):
            with self.assertRaisesRegex(ValueError, "Missing ADN"):
                load_ops(None, opts)


@unittest.skipUnless(find_spec("torch"), "CPU torch required for dispatcher test")
class BindingTests(unittest.TestCase):
    def test_python_calls_registered_bgmv(self):
        import torch

        ns = "test_compare_adn"
        lib = torch.library.Library(ns, "DEF")
        lib.define("bgmv_shrink(Tensor x, Tensor w, Tensor idx, Tensor(a!) y, float scale) -> ()")

        def shrink(x, w, idx, y, scale):
            y.copy_(x.float() @ w[0, 0].float().T * scale)

        lib.impl("bgmv_shrink", shrink, "CPU")
        opts = options(["--backend", "adn", "--hidden", "64", "--op", "bgmv_shrink"])
        with TemporaryDirectory() as tmp, patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
            path = Path(tmp) / "adn_lora_ops.py"
            path.write_text(
                "import torch\n"
                "def add_lora_shrink(y, x, a, ids, lens, idx, scale, use_gmm, no_lora):\n"
                "    torch.ops.test_compare_adn.bgmv_shrink(x, a[0], idx, y[0], scale)\n",
                encoding="utf-8",
            )
            opts.adn_load = str(path)
            ops, _ = load_ops(torch, opts)
            run, out, ref = prepare(torch, ops, "cpu", opts, "bgmv_shrink", 2)
            verify(torch, run, out, ref)
            row = {}
            observe_adn(run, Mock(), row)
            self.assertEqual(row["dispatcher_calls"], {"test_compare_adn::bgmv_shrink": 1})

    def test_adn_staged_and_fused(self):
        import torch

        calls = []

        def project(x, w, idx):
            return torch.bmm(w[idx, 0].float(), x.float().unsqueeze(2)).squeeze(2)

        def _k_add_lora_shrink(y, x, a, slots, lengths, idx, scale, gmm, skip, *, is_moe, group_list_type):
            calls.append("shrink")
            self.assertFalse(gmm.item() or skip.item() or is_moe)
            self.assertEqual(group_list_type, 1)
            y[0].copy_(project(x, a[0], idx) * scale)

        def _k_add_lora_expand(y, xs, b, slots, lengths, idx, widths, offset, add, gmm, skip):
            calls.append("expand")
            self.assertTrue(add)
            y.add_(project(xs[0], b[0], idx))

        def _k_add_lora(y, x, a, b, slots, lengths, idx, widths, offset, scale, add, gmm, skip, enabled):
            calls.append("fused")
            self.assertFalse(gmm.item() or skip.item() or add)
            self.assertTrue(enabled.item())
            y.copy_(torch.cat([project(project(x, wa, idx), wb, idx) for wa, wb in zip(a, b)], dim=1))

        module = SimpleNamespace(
            _k_add_lora_shrink=_k_add_lora_shrink, _k_add_lora_expand=_k_add_lora_expand, _k_add_lora=_k_add_lora
        )
        opts = options(["--backend", "adn", "--hidden", "64", "--width", "48", "--routing", "round-robin"])
        with patch.dict(sys.modules, {"adn_lora_ops": module}):
            entries, _ = load_ops(torch, opts)
        for op in opts.op:
            run, out, ref = prepare(torch, entries, "cpu", opts, op, 6)
            self.assertIs(run.func, entries[op])
            verify(torch, run, out, ref, Mock(), check_op=op)
        self.assertEqual(calls, ["shrink", "shrink", "expand", "expand", "fused", "fused"])

    def test_adn_primitive_order_and_keyword_only(self):
        import torch

        def bgmv_shrink(inputs, w, output_tensor, lora_indices_tensor, scaling=1.0):
            output_tensor.copy_(inputs.float() @ w[0, 0].float().T * scaling)

        def bgmv_expand(x, w, idx, y, *, slice_offset, slice_size):
            self.assertEqual(idx.dtype, torch.int64)
            self.assertEqual((slice_offset, slice_size), (0, 64))
            y.add_(x.float() @ w[0, 0].float().T)

        opts = options(["--backend", "adn", "--hidden", "64"])
        for fn in (bgmv_shrink, bgmv_expand):
            run, out, ref = prepare(torch, {fn.__name__: fn}, "cpu", opts, fn.__name__, 2)
            verify(torch, run, out, ref)

    def test_old_and_new_signatures(self):
        import torch

        def project(x, w, idx):
            return torch.bmm(w[idx, 0].float(), x.float().unsqueeze(2)).squeeze(2)

        def shrink(x, a, idx, y, scale):
            y.copy_(project(x, a, idx) * scale)

        def expand(x, b, idx, y, offset, size):
            y[:, offset : offset + size].add_(project(x, b, idx))

        def fused(y, x, a, b, idx, widths, offset, scale, add, use_fused):
            self.assertEqual((offset, scale, add, use_fused), (0, 1.0, False, True))
            self.assertEqual(widths, [48, 48])
            y.copy_(torch.cat([project(project(x, wa, idx), wb, idx) for wa, wb in zip(a, b)], dim=1))

        def old_fused(y, x, a, b, unused, lens, idx, widths, offset, scale, add, gmm, skip, enabled):
            self.assertFalse(gmm.item() or skip.item())
            fused(y, x, a, b, idx, widths, offset, scale, add, enabled.item())

        for old in (True, False):
            fn = old_fused if old else fused
            fn._schema = SimpleNamespace(arguments=[SimpleNamespace(name="use_fused")] * (14 if old else 11))
            ops = SimpleNamespace(bgmv_shrink=SimpleNamespace(default=shrink), add_lora=SimpleNamespace(default=fn))
            setattr(ops, "bgmv_expand" if old else "bgmv_expand_", SimpleNamespace(default=expand))
            opts = options(["--hidden", "64", "--width", "48", "--routing", "round-robin"])
            for op in opts.op:
                with self.subTest(old=old, op=op):
                    run, out, ref = prepare(torch, ops, "cpu", opts, op, 6)
                    verify(torch, run, out, ref)
                    with self.assertRaises(AssertionError):
                        verify(torch, lambda: None, out, ref)


if __name__ == "__main__":
    unittest.main()
