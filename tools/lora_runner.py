# SPDX-License-Identifier: Apache-2.0
"""A2 operator dispatch, capture and per-case reports shared by both CLIs."""

import csv
import json
import platform
import statistics
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import torch

from .lora_cases import (
    ADD_EXPAND,
    ADD_LORA,
    ADD_SHRINK,
    ADD_SHRINK_OUT,
    BUILD_INDEX,
    COMPOSITE_OPS,
    EXPAND,
    FUSED_A,
    FUSED_B,
    INDEX,
    MUTABLE,
    OPS,
    QUANT,
    SGMV_EXPAND,
    SGMV_OPS,
    SINGLE_OPS,
    SLOT_INPUT,
    make_inputs,
)
from .lora_compile import compile_call
from .lora_reference import reference
from .lora_timing import measure
from .lora_validation import compare

OUTPUTS = {FUSED_A: ("z1",), QUANT: ("act", "y", "scale"), INDEX: ("out",), BUILD_INDEX: ("out",)}
GRAPH_INPUT = {**SLOT_INPUT, QUANT: 0, INDEX: 3, BUILD_INDEX: 0}
COMPILED_MODES = ("npugraph_ex", "ge")


def common_args(parser, dtype, mode, *, allow_compile=False):
    parser.add_argument("--device", type=int, default=0, help="Logical NPU device index")
    parser.add_argument("--dtype", choices=("fp16", "bf16", "both"), default=dtype)
    parser.add_argument("--op", nargs="+", choices=OPS, help="Operator(s) to run (default: individual ACLNN ops)")
    modes = ("eager", "graph", "both") + (COMPILED_MODES if allow_compile else ())
    parser.add_argument("--mode", choices=modes, default=mode, help="graph = ACL Graph, both = eager + ACL Graph")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--list", action="store_true", help="List case names without loading torch-npu")
    parser.add_argument("--output", type=Path, help="JSON file (default: output/<suite>-<timestamp>.json)")
    parser.add_argument("--fail-fast", action="store_true")
    opts = parser.parse_args()
    if opts.op is None:
        opts.op = list(OPS if getattr(opts, "case", None) else SINGLE_OPS)
    if opts.device < 0:
        parser.error("--device must be nonnegative")
    if opts.output and opts.output.suffix.lower() != ".json":
        parser.error("--output must be a .json path")
    return opts, ("fp16", "bf16") if opts.dtype == "both" else (opts.dtype,)


def _operator(name):
    packet, _, overload = name.partition(".")
    op = getattr(torch.ops.lora_aclnn, "bgmv_expand_" if name == EXPAND else packet)
    return getattr(op, overload or "default")


def setup_device(index, selected):
    try:
        import torch_npu

        import lora_aclnn  # noqa: F401 -- register dispatcher kernels
    except (ImportError, OSError) as exc:
        raise SystemExit(
            f"Cannot load NPU dependencies: {exc}\nSource the CANN and vendor environment scripts, "
            "then run python -m pip install --no-build-isolation ./torch_extension"
        ) from exc
    if not torch.npu.is_available() or index >= torch.npu.device_count():
        raise SystemExit(f"NPU {index} unavailable. Check the driver and ASCEND_RT_VISIBLE_DEVICES.")
    device = f"npu:{index}"
    torch.npu.set_device(device)
    for op in sorted(selected):
        try:
            kernel = _operator(op)
        except AttributeError as exc:
            raise SystemExit(
                f"{op}: installed lora-aclnn extension is missing this operator. Run "
                "python -m pip install --no-build-isolation --no-deps --force-reinstall ./torch_extension"
            ) from exc
        if not kernel.has_kernel_for_dispatch_key("PrivateUse1"):
            raise SystemExit(
                f"{op}: NPU implementation missing. Install ./torch_extension with --no-build-isolation "
                "and remove the source tree from PYTHONPATH."
            )
    name = torch.npu.get_device_name(index)
    if "910B" not in name.upper().replace(" ", ""):
        print(f"Warning: device reports {name}. The operator package targets Ascend 910B only.")
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {
        "revision": revision,
        "device": device,
        "chip": name,
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "python": platform.python_version(),
    }


class Invocation:
    """Keep all graph inputs, output storage and the captured graph alive for replay."""

    def __init__(self, case, args, device):
        def to_device(value):
            if isinstance(value, list):
                return [to_device(item) for item in value]
            return value.to(device, copy=True) if isinstance(value, torch.Tensor) else value

        self.op = case.op
        self.fn = _operator(case.op)
        self.args = tuple(to_device(v) for v in args)
        self.graph = None
        self.reset = None
        if case.op in (EXPAND, SGMV_EXPAND) or (case.op in (FUSED_B, ADD_LORA, ADD_EXPAND) and case.add):
            dst = self.args[MUTABLE[case.op]]
            base = dst.clone()
            self.reset = lambda: dst.copy_(base)

    def capture(self):
        # Warm up allocation and op loading. Use different routing at capture
        # time so a stale, never-updated result fails the first verification.
        changing = self.args[GRAPH_INPUT[self.op]]
        original = changing.clone()
        changing.fill_({QUANT: 0.125, INDEX: 0}.get(self.op, -1))
        self.fn(*self.args)
        if self.reset:
            self.reset()
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=torch.npu.current_stream()):
            self.captured = self.fn(*self.args)
        changing.copy_(original)

    def compile(self, mode):
        op = self.fn
        dst = MUTABLE.get(self.op)

        def invoke(*args):
            result = op(*args)
            return args[dst] if dst is not None else result

        self.fn = compile_call(invoke, mode)

    def update(self, cpu_args, positions):
        # Keep captured addresses, including each member of a Tensor[] argument.
        for pos in positions:
            dst, src = self.args[pos], cpu_args[pos]
            if isinstance(dst, list):
                for target, value in zip(dst, src, strict=True):
                    target.copy_(value)
            else:
                dst.copy_(src)

    def run(self):
        if self.graph is None:
            return self.fn(*self.args)
        self.graph.replay()
        return self.captured

    def outputs(self):
        if self.reset:
            self.reset()
        result = self.run()
        if self.op in (ADD_SHRINK, ADD_SHRINK_OUT):
            values = self.args[0] if self.op == ADD_SHRINK_OUT else result
            return {f"y{i}": value for i, value in enumerate(values)}
        if self.op in MUTABLE:
            return {"y": self.args[MUTABLE[self.op]]}
        values = result if isinstance(result, tuple) else (result,)
        return dict(zip(OUTPUTS[self.op], values, strict=True))


def _benchmark(case, call, opts):
    samples = measure(call.run, call.reset, warmup=opts.warmup, iterations=opts.iters, repeats=opts.repeats)
    median = statistics.median(samples)
    routing = case.op in (INDEX, BUILD_INDEX)
    count = case.tokens * (case.top_k if routing else 1)
    return {
        "mean_us": statistics.fmean(samples),
        "median_us": median,
        "min_us": min(samples),
        "max_us": max(samples),
        "p95_us": statistics.quantiles(samples, n=100, method="inclusive")[94] if len(samples) > 1 else median,
        "unit": "pairs/s" if routing else "tokens/s",
        "throughput": count * 1e6 / median,
        "samples_us": samples,
    }


def _replay_inputs(case, args):
    """Change tensor contents, keeping all shapes, strides and host attributes fixed."""
    if case.op == BUILD_INDEX:
        dest, _, slots, enabled = args[:4]
        changed = {
            0: dest.flatten().roll(1).view_as(dest),
            2: (slots + 1) % case.slots,
            3: torch.ones_like(enabled),
        }
        disabled = {3: torch.zeros_like(enabled)}
    else:
        pos = SLOT_INPUT[case.op]
        slots = args[pos]
        activation = 0 if case.op == ADD_SHRINK or case.op in SGMV_OPS else 1
        x = args[activation]
        changed = {
            pos: (slots + 1) % case.slots,
            activation: [-v for v in x] if isinstance(x, list) else -x,
        }
        if case.seq_len_input is not None:
            lengths = args[case.seq_len_input]
            changed[case.seq_len_input] = lengths.roll(1) if lengths.numel() > 1 else lengths + 1
        disabled = {pos: torch.full_like(slots, -1)}
    positions = set(changed)
    if case.op in MUTABLE:
        # In particular, shrink.out must preserve the original inactive rows,
        # not the results left by the preceding replay.
        positions.add(MUTABLE[case.op])
    for name, updates in (("initial", {}), ("changed", changed), ("disabled", disabled), ("restored", {})):
        current = list(args)
        for i, value in updates.items():
            current[i] = value
        yield name, tuple(current), positions


def _check_replays(case, args, device, call):
    eager = Invocation(case, args, device)
    replays = {}
    for name, current, positions in _replay_inputs(case, args):
        call.update(current, positions)
        eager.update(current, positions)
        expected = reference(case.op, current)
        baseline = {k: t.cpu() for k, t in eager.outputs().items()}
        actual = {k: t.cpu() for k, t in call.outputs().items()}
        checks = {
            "eager_vs_cpu": compare(case, current, expected, baseline),
            "graph_vs_cpu": compare(case, current, expected, actual),
            "graph_vs_eager": compare(case, current, baseline, actual),
        }
        replays[name] = checks
    failures = [
        f"{state}.{comparison}.{key}"
        for state, groups in replays.items()
        for comparison, outputs in groups.items()
        for key, metrics in outputs.items()
        if not metrics["passed"]
    ]
    # Keep the original per-output checks for consumers of accuracy.json.
    result = {"passed": not failures, "checks": replays["initial"]["graph_vs_cpu"], "replays": replays}
    if failures:
        result["error"] = "Failed comparisons: " + ", ".join(failures)
    return result


def _run_case(case, mode, opts, device, benchmark):
    args = make_inputs(case, opts.seed)
    call = Invocation(case, args, device)
    if mode == "graph":
        call.capture()
    elif mode in COMPILED_MODES:
        call.compile(mode)
    if not benchmark and mode != "eager" and (case.op in COMPOSITE_OPS or case.op in SGMV_OPS):
        result = _check_replays(case, args, device, call)
    else:
        expected = reference(case.op, args)
        checks = compare(case, args, expected, call.outputs())
        result = {"passed": all(check["passed"] for check in checks.values()), "checks": checks}
    if mode in COMPILED_MODES:
        result.update(backend=call.fn.backend_name, compilations=call.fn.compilations)
    if benchmark and result["passed"]:
        result["timing"] = _benchmark(case, call, opts)
    return result


def _save(report, path, benchmark):
    # Preserve completed cases if a later kernel fails or the job is interrupted.
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    if benchmark:
        columns = [
            "case",
            "op",
            "mode",
            "dtype",
            "tokens",
            "passed",
            "median_us",
            "mean_us",
            "p95_us",
            "min_us",
            "max_us",
            "throughput",
            "unit",
            "eager_over_graph",
        ]
        eager = {}
        with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in report["results"]:
                metrics = row.get("timing", {})
                speedup = ""
                if metrics and row["mode"] == "eager":
                    eager[row["case"]] = metrics["median_us"]
                if metrics and row["mode"] == "graph" and row["case"] in eager:
                    speedup = eager[row["case"]] / metrics["median_us"]
                writer.writerow({**row, **row["inputs"], **metrics, "eager_over_graph": speedup})


@torch.inference_mode()
def run_suite(opts, cases, *, benchmark=False):
    cases = [c for c in cases if c.op in opts.op]
    if not cases:
        raise SystemExit("No matching cases. Use --list to inspect case names.")
    if opts.list:
        for case in cases:
            print(case.name)
        return 0

    modes = ("eager", "graph") if opts.mode == "both" else (opts.mode,)
    environment = setup_device(opts.device, {c.op for c in cases})
    suite = "benchmark" if benchmark else "accuracy"
    start = datetime.now(timezone.utc)
    path = opts.output or Path("output") / f"{suite}-{start:%Y%m%d-%H%M%S-%f}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "suite": suite,
        "start_utc": start.isoformat(),
        "environment": environment,
        "settings": {k: v for k, v in vars(opts).items() if k != "output"},
        "planned": len(cases) * len(modes),
        "results": [],
    }
    print(f"{environment} | {report['planned']} runs | {path}", flush=True)
    failed = 0
    with torch.npu.stream(torch.npu.Stream()):
        for case, mode in product(cases, modes):
            row = {"case": case.name, "inputs": asdict(case), "mode": mode}
            print(f"[{len(report['results']) + 1}/{report['planned']}] {mode} {case.name}", end=" ", flush=True)
            try:
                row.update(_run_case(case, mode, opts, environment["device"], benchmark))
            except Exception as exc:
                row.update(passed=False, error=f"{type(exc).__name__}: {exc}")
            report["results"].append(row)
            _save(report, path, benchmark)
            if not row["passed"]:
                failed += 1
                print(
                    "FAIL", row.get("error") or {k: v for k, v in row["checks"].items() if not v["passed"]}, flush=True
                )
                if opts.fail_fast:
                    break
            elif benchmark:
                t = row["timing"]
                print(
                    f"PASS median={t['median_us']:.3f} us p95={t['p95_us']:.3f} us {t['throughput']:.0f} {t['unit']}",
                    flush=True,
                )
            elif "replays" in row:
                replays = row["replays"]
                maxima = {
                    group: max(m["max_abs"] for checks in replays.values() for m in checks[group].values())
                    for group in ("graph_vs_cpu", "graph_vs_eager")
                }
                details = f" {row['backend']} compilations={row['compilations']}" if mode in COMPILED_MODES else ""
                print(f"PASS states={len(replays)}{details} max_abs={maxima}", flush=True)
            else:
                print("PASS max_abs", {k: v["max_abs"] for k, v in row["checks"].items()}, flush=True)
    print(f"Completed {len(report['results'])}/{report['planned']}, failed {failed}. Report: {path}")
    if benchmark:
        print(f"CSV: {path.with_suffix('.csv')}")
    return int(failed > 0)
