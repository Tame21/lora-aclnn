# SPDX-License-Identifier: Apache-2.0
"""Standalone LoRA benchmark. Run each extension in a fresh process.

python3 compare_launch.py --output ab --tokens 1 16
python3 compare_launch.py --backend all --adn-load pkg.adn_lora_ops --output abc
python3 compare_launch.py --backend direct --output old
python3 compare_launch.py --backend aclnn --output new
python3 compare_launch.py --backend adn --adn-load /path/to/adn_lora_ops.py --output python_ops
python3 compare_launch.py --compare old/direct.json new/aclnn.json python_ops/adn.json --output abc

Host timing ends when Python regains control. Only the separate profiler
pass supplies device_us. NPU Events include possible idle time on the stream.
"""

import argparse
import csv
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from functools import partial
from pathlib import Path
from time import perf_counter_ns

OPS = ("bgmv_shrink", "bgmv_expand", "fused")
BACKENDS = ("direct", "aclnn", "adn")
ADN_ENTRIES = {
    "bgmv_shrink": ("add_lora_shrink", "_k_add_lora_shrink", "bgmv_shrink", "_k_bgmv_shrink"),
    "bgmv_expand": ("add_lora_expand", "_k_add_lora_expand", "bgmv_expand", "_k_bgmv_expand", "bgmv_expand_slice"),
    "fused": ("add_lora", "_k_add_lora"),
}
METRICS = ("host_us", "device_us", "stream_us", "wall_us")
SETTINGS = (
    "dtype",
    "hidden",
    "width",
    "rank",
    "slots",
    "slices",
    "routing",
    "seed",
    "warmup",
    "iters",
    "repeats",
    "profile_iters",
    "tokens",
    "op",
    "mode",
)


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--backend", choices=("all", "both", *BACKENDS), help="all = direct + ACLNN + ADN, both = legacy direct + ACLNN"
    )
    p.add_argument(
        "--compare",
        nargs="+",
        type=Path,
        metavar="JSON",
        help="Merge direct.json aclnn.json [adn.json] offline, without PyTorch",
    )
    p.add_argument("--output", type=Path, default=Path("launch-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")))
    p.add_argument("--device", type=int, default=0, help="Logical NPU index")
    p.add_argument("--mode", choices=("both", "eager", "graph"), default="both")
    p.add_argument("--op", choices=OPS, nargs="+", default=list(OPS), help="fused = complete add_lora, two kernels")
    p.add_argument("--tokens", type=positive, nargs="+", default=[1, 16])
    p.add_argument("--hidden", type=positive, default=4096)
    p.add_argument("--width", type=positive, help="Output columns per slice (default: hidden)")
    p.add_argument("--rank", type=int, choices=(8, 16, 32, 64), default=16)
    p.add_argument("--slices", type=int, choices=range(1, 5), default=2, help="fused only")
    p.add_argument("--slots", type=positive, default=4)
    p.add_argument("--routing", choices=("single", "round-robin"), default="single")
    p.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--warmup", type=positive, default=10)
    p.add_argument("--iters", type=positive, default=30, help="Enqueues per timed batch, 1 for idle-queue dispatch")
    p.add_argument("--repeats", type=positive, default=9)
    p.add_argument("--profile-iters", type=int, default=10, help="Separate NPU profiler calls per case, 0 disables")
    p.add_argument("--inspect", action="store_true", help="Load extensions and print registered LoRA schemas only")
    p.add_argument("--adn-load", help="Importable Python module or path to adn_lora_ops.py (implies --backend all)")
    p.add_argument("--adn-preload", help="Load this NetOps module or .so before importing the ADN module")
    p.add_argument(
        "--adn-entry",
        action="append",
        default=[],
        metavar="OP=FUNCTION",
        help="Override one Python entry, e.g. fused=_k_add_lora. Repeat for multiple ops.",
    )
    for side, module, namespace in (
        ("direct", "vllm_ascend.vllm_ascend_C", "_C_ascend"),
        ("aclnn", "lora_aclnn", "lora_aclnn"),
    ):
        p.add_argument(f"--{side}-load", default=module, help=f"Python module or .so path (default: {module})")
        p.add_argument(f"--{side}-ns", default=namespace, help=f"torch.ops namespace (default: {namespace})")
    a = p.parse_args(argv)
    a.width = a.width or a.hidden
    if a.compare:
        if len(a.compare) not in (2, 3):
            p.error("expected --compare direct.json aclnn.json [adn.json]")
        return a
    a.backend = a.backend or ("all" if a.adn_load or a.adn_entry or a.adn_preload else "both")
    a.adn_load = a.adn_load or "adn_lora_ops"
    a.entries = {}
    for spec in a.adn_entry:
        op, _, name = spec.partition("=")
        if op not in OPS or not name.isidentifier() or op in a.entries:
            p.error(f"invalid --adn-entry {spec!r}: expected OP=FUNCTION once per op")
        a.entries[op] = name
    if a.device < 0 or a.profile_iters < 0:
        p.error("device and profile-iters must be nonnegative")
    if len(set(a.tokens)) != len(a.tokens) or len(set(a.op)) != len(a.op):
        p.error("duplicate token sizes or operators")
    if a.hidden <= a.rank or a.width < a.rank or a.hidden % 16 or a.width % 16:
        p.error("use aligned widths: hidden > rank, width >= rank, both multiples of 16")
    limit = 256 if a.slices == 1 else 1024
    if "fused" in a.op and max(a.tokens) > limit:
        p.error(f"direct add_lora can fall back above {limit} tokens. Select --op bgmv_shrink bgmv_expand instead")
    return a


def read_profile(root, calls, kernels_per_call, op=None, *, allow_extra=False):
    """One fresh directory per case. Never combine duplicate CANN and torch exports."""
    paths = sorted(root.rglob("kernel_details.csv")) or sorted(root.rglob("op_summary*.csv"))
    if len(paths) != 1:
        raise ValueError(f"Expected one kernel_details.csv or op_summary*.csv in {root}, found {len(paths)}")
    path = paths[0]
    groups = defaultdict(list)
    skipped = defaultdict(int)
    copies = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = {re.sub(r"\s", "", s.lower().replace("μ", "u").replace("µ", "u")): s for s in reader.fieldnames or []}
        duration = columns.get("taskduration(us)") or columns.get("duration(us)")
        name = columns.get("name") or columns.get("opname") or columns.get("kernelname")
        kind = columns.get("acceleratorcore") or columns.get("tasktype")
        block = columns.get("blocknum") or columns.get("blockdim")
        op_type = columns.get("type") or columns.get("optype")
        if not duration or not name or not kind:
            raise ValueError(f"Missing kernel name, task type or microsecond duration in {path}: {reader.fieldnames}")
        for row in reader:
            task = (row[kind] or "").strip().upper()
            normalized = re.sub("[^A-Z0-9]", "", task)
            is_copy = "MEMCPY" in normalized
            if (
                not is_copy
                and normalized not in {"AIC", "AIV"}
                and not normalized.startswith(("AICORE", "AIVECTORCORE", "VECTORCORE", "MIXAIC", "MIXAIV"))
            ):
                skipped[task] += 1
                continue
            value = float(row[duration] or "nan")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid device time in {path}, line {reader.line_num}")
            if is_copy:
                copies.append(value)
                continue
            key = (
                (row[name] or "").strip(),
                row.get(op_type, ""),
                task,
                row.get(block),
                row.get(columns.get("streamid")),
            )
            groups[key].append(value)
    count = sum(map(len, groups.values()))
    if not allow_extra and count != calls * kernels_per_call:
        raise ValueError(
            f"{path}: expected {calls} x {kernels_per_call} compute tasks, got {count}, "
            f"groups={[(k, len(v)) for k, v in groups.items()]}, skipped={dict(skipped)}"
        )
    details = []
    stages = defaultdict(int)
    for (n, typ, t, b, s), values in groups.items():
        label = re.sub("[^a-z0-9]", "", f"{n} {typ}".lower())
        stage = "unknown"
        for pattern, alias in (
            ("bgmvshrink", "bgmv_shrink"),
            ("bgmvexpand", "bgmv_expand"),
            ("addloraz1", "z1"),
            ("addloraz2", "z2"),
            ("lorashrinkfused", "z1"),
            ("loraexpandfused", "z2"),
        ):
            if pattern in label:
                stage = alias
                break
        stages[stage] += len(values)
        details.append(
            dict(
                name=n,
                op_type=typ,
                task_type=t,
                stage=stage,
                block_dim=b,
                stream_id=s,
                count=len(values),
                mean_us=statistics.mean(values),
                median_us=statistics.median(values),
                total_us=math.fsum(values),
            )
        )
    if allow_extra and not op:
        raise ValueError("Specify the expected LoRA op when allowing extra kernels")
    if op:
        expected = {"z1": calls, "z2": calls} if op == "fused" else {op: calls}
        recognized = {k: n for k, n in stages.items() if k != "unknown"}
        if (allow_extra and recognized != expected) or any(n > expected.get(k, 0) for k, n in recognized.items()):
            raise ValueError(f"{path}: expected {expected}, got {dict(stages)}. Check routing and fallback.")
        if not allow_extra and "unknown" in stages:
            print(f"WARNING: {path}: unrecognized kernel names, checked task count only", file=sys.stderr)
    # Extra device work from Python (e.g. Cast or Fill) is distinct from the target kernels.
    identified = allow_extra or "unknown" not in stages
    primary = math.fsum(d["total_us"] for d in details if d["stage"] != "unknown")
    other = math.fsum(d["total_us"] for d in details if d["stage"] == "unknown")
    return dict(
        device_us=(primary + other) / calls,
        lora_kernel_us=primary / calls if identified else None,
        extra_compute_us=other / calls if identified else None,
        memcpy_us=math.fsum(copies) / calls,
        memcpys_per_call=len(copies) / calls,
        kernels_per_call=count / calls,
        kernels=details,
        skipped_tasks=dict(skipped),
        profile_csv=str(path),
    )


def profile(torch_npu, stream, run, root, calls, op, *, allow_extra=False):
    p = torch_npu.profiler
    root.mkdir(parents=True, exist_ok=False)
    cfg = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1, export_type=p.ExportType.Text)
    stream.synchronize()
    with p.profile(
        activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
        on_trace_ready=p.tensorboard_trace_handler(str(root.resolve())),
        experimental_config=cfg,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ):
        for _ in range(calls):
            run()
        stream.synchronize()
    return read_profile(root, calls, 2 if op == "fused" else 1, op, allow_extra=allow_extra)


def measure(npu, stream, run, reset, opts):
    """No reset, Event, profiler or explicit wait inside the Host dispatch interval."""
    start, end = (npu.Event(enable_timing=True) for _ in range(2))
    for _ in range(opts.warmup):
        run()
    start.record(stream)
    end.record(stream)
    end.synchronize()
    host, wall, span = [], [], []
    iters = opts.iters
    for _ in range(opts.repeats):
        reset()
        stream.synchronize()
        t0 = perf_counter_ns()
        for _ in range(iters):
            run()
        t1 = perf_counter_ns()
        stream.synchronize()
        t2 = perf_counter_ns()
        host.append((t1 - t0) / (1000 * iters))
        wall.append((t2 - t0) / (1000 * iters))

        # A second pass isolates Event overhead from both CPU measurements.
        reset()
        stream.synchronize()
        start.record(stream)
        for _ in range(iters):
            run()
        end.record(stream)
        end.synchronize()
        span.append(start.elapsed_time(end) * 1000 / iters)
    samples = dict(host_us=host, wall_us=wall, stream_us=span)
    if any(not math.isfinite(v) or v <= 0 for values in samples.values() for v in values):
        raise ValueError(f"Invalid timing {samples}. Increase --iters and check NPU event support.")
    return dict(samples=samples, **{k: statistics.median(v) for k, v in samples.items()})


def load_extension(torch, loader):
    if loader.endswith(".so"):
        source = str(Path(loader).resolve(strict=True))
        torch.ops.load_library(source)
        return source
    return getattr(importlib.import_module(loader), "__file__", None)


def load_adn(torch, opts):
    """Resolve the real service module once, before warming up or capturing."""
    preload = load_extension(torch, opts.adn_preload) if opts.adn_preload else None
    loader = opts.adn_load
    if loader.endswith(".py"):
        path = Path(loader).resolve(strict=True)
        # Support sibling imports. For package-relative imports use the dotted module name.
        sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(loader)
    source = getattr(module, "__file__", loader)
    print(f"adn: {source}, preload={preload}", flush=True)
    entries = {}
    names = {}
    for op in opts.op:
        candidates = (opts.entries[op],) if op in opts.entries else ADN_ENTRIES[op]
        for name in candidates:
            fn = getattr(module, name, None)
            # An alias to a raw torch.ops overload bypasses the entire layer under test.
            if not (inspect.isfunction(fn) or inspect.ismethod(fn)):
                continue
            entries[op] = fn
            names[op] = f"{name}{inspect.signature(fn)}"
            print(f"  {op} -> {names[op]}")
            break
        if op not in entries:
            print(f"  {op}: missing Python function, tried {candidates}", file=sys.stderr)
    if opts.inspect or not entries:
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if fn.__module__ == module.__name__ and fn not in entries.values():
                print(f"  available: {name}{inspect.signature(fn)}")
    if opts.inspect and len(entries) != len(opts.op):
        raise ValueError("Missing ADN entry. Select available --op or specify --adn-entry OP=FUNCTION.")
    return entries, dict(loader=loader, source=source, preload=preload, entries=names)


def load_ops(torch, opts):
    if opts.backend == "adn":
        return load_adn(torch, opts)
    loader = getattr(opts, opts.backend + "_load")
    ns = getattr(opts, opts.backend + "_ns")
    source = load_extension(torch, loader)
    ops = getattr(torch.ops, ns)
    schemas = {}
    for name in ("bgmv_shrink", "bgmv_expand", "bgmv_expand_", "add_lora", "lora_shrink_fused", "lora_expand_fused"):
        if hasattr(ops, name):
            schemas[name] = str(getattr(ops, name).default._schema)
    print(f"{opts.backend}: {source}, torch.ops.{ns}", flush=True)
    for schema in schemas.values():
        print(" ", schema)
    if not schemas:
        raise ValueError(f"No matching ops in torch.ops.{ns}. Check --{opts.backend}-load and --{opts.backend}-ns")
    if ns == "lora_aclnn" and "bgmv_shrink" in schemas:
        if not ops.bgmv_shrink.default.has_kernel_for_dispatch_key("PrivateUse1"):
            raise ValueError("Only lora_aclnn schemas loaded. Install the compiled wheel and check PYTHONPATH.")
    if not opts.inspect:
        if ns == "_C_ascend" and ("lora_shrink_fused" in schemas) != (opts.backend == "aclnn"):
            raise ValueError(
                "Wrong _C_ascend build: the migrated version registers lora_shrink_fused, "
                "the old direct version does not. Use separate environments if necessary."
            )
        if opts.backend == "direct" and ns == "lora_aclnn":
            raise ValueError("lora_aclnn is not a direct-launch backend")
    return ops, dict(loader=loader, source=source, namespace=ns, schemas=schemas)


def decode_args(torch, op, x, a, b, idx, out):
    """Dense decode signature shared by the old extension and the Python wrapper."""
    no = torch.tensor(False, device="cpu", dtype=torch.bool)
    unused = torch.empty(0, device="cpu", dtype=torch.long)
    if op == "bgmv_shrink":
        return ([out], x, a, unused, unused, idx, 1.0, no, no)
    widths = [out.size(1) // len(a)] * len(a)
    if op == "bgmv_expand":
        return (out, [x], b, unused, unused, idx, widths, 0, True, no, no)
    yes = torch.tensor(True, device="cpu", dtype=torch.bool)
    return (out, x, a, b, unused, unused, idx, widths, 0, 1.0, False, no, no, yes)


def bind_adn(torch, entries, op, x, a, b, idx, out):
    """Bind arguments once. The timed callable is the actual Python function."""
    if op not in entries:
        raise ValueError(f"No Python entry for {op}. Run --inspect or supply --adn-entry {op}=FUNCTION")
    fn = entries[op]
    sig = inspect.signature(fn)
    names = list(sig.parameters)
    if op == "fused" and "use_fused" in names and "use_gmm" not in names:
        values = (out, x, a, b, idx, [out.size(1) // len(a)] * len(a), 0, 1.0, False, True)
    elif op != "fused" and ("bgmv" in fn.__name__.lower() or 4 <= len(names) <= 7) and "use_gmm" not in names:
        # Raw Python wrappers differ in whether outputs or indices come first.
        weight = a[0] if op == "bgmv_shrink" else b[0]
        if len(names) < 4:
            raise ValueError(f"Cannot determine BGMV tensor order for {fn.__name__}{sig}")

        def is_index(name):
            return any(s in name.lower() for s in ("idx", "indices", "index", "ids"))

        if is_index(names[2]) == is_index(names[3]):
            raise ValueError(f"Ambiguous BGMV tensor order for {fn.__name__}{sig}")
        tail = (idx, out) if is_index(names[2]) else (out, idx)
        values = (x, weight, *tail)
        if op == "bgmv_shrink" and len(names) > 4:
            values += (1.0,)
        elif op == "bgmv_expand":
            if len(names) >= 6:
                values += (0, out.size(1))
            if len(names) in (5, 7):
                values += (True,)
    else:
        values = decode_args(torch, op, x, a, b, idx, out)
        if op != "fused":
            for name, value in (("is_moe", False), ("group_list_type", 1)):
                if name in names and names.index(name) == len(values):
                    values += (value,)
    # Support keyword-only switches without wrapping the hot loop in argument conversion.
    positional = []
    keywords = {}
    for index, value in enumerate(values):
        if index < len(names) and sig.parameters[names[index]].kind == inspect.Parameter.KEYWORD_ONLY:
            keywords[names[index]] = value
        else:
            positional.append(value)
    try:
        sig.bind(*positional, **keywords)
    except TypeError as exc:
        raise ValueError(f"{op}: incompatible {fn.__name__}{sig}: {exc}") from exc
    return partial(fn, *positional, **keywords)


def bind(torch, ops, op, x, a, b, idx, out):
    """Prebind dispatcher overloads. Both callers pay for one torch.ops invocation."""
    width = out.size(1) // len(a)
    if op == "bgmv_shrink":
        return partial(ops.bgmv_shrink.default, x, a[0], idx, out, 1.0)
    if op == "bgmv_expand":
        expand = ops.bgmv_expand if hasattr(ops, "bgmv_expand") else ops.bgmv_expand_
        return partial(expand.default, x, b[0], idx, out, 0, width)
    fn = ops.add_lora.default
    widths = [width] * len(a)
    args = fn._schema.arguments
    if len(args) == 14:  # vLLM-Ascend / turbo_ops decode, GMM disabled
        return partial(fn, *decode_args(torch, op, x, a, b, idx, out))
    if len(args) in (10, 11) and args[9].name == "use_fused":
        return partial(fn, out, x, a, b, idx, widths, 0, 1.0, False, True)
    raise ValueError(f"Unsupported add_lora schema: {fn._schema}")


def prepare(torch, ops, device, opts, op, tokens):
    """Generate identical CPU inputs across processes and a per-slot FP32 reference."""
    gen = torch.Generator(device="cpu").manual_seed(opts.seed)
    dtype = torch.bfloat16 if opts.dtype == "bf16" else torch.float16
    h, r, w, slots = opts.hidden, opts.rank, opts.width, opts.slots
    slices = opts.slices if op == "fused" else 1

    def rand(*shape, scale=1.0, dt=dtype):
        return (torch.randn(shape, generator=gen, device="cpu", dtype=torch.float32) * scale).to(dt)

    idx = torch.arange(tokens, dtype=torch.long, device="cpu") % (slots if opts.routing == "round-robin" else 1)
    x = rand(tokens, r, dt=torch.float32) if op == "bgmv_expand" else rand(tokens, h)
    a = [rand(slots, 1, r, h, scale=h**-0.5) for _ in range(slices)]
    b = [rand(slots, 1, w, r, scale=r**-0.5) for _ in range(slices)]
    shrink = op == "bgmv_shrink"
    ref = torch.empty((tokens, r if shrink else w * slices), device="cpu", dtype=torch.float32 if shrink else dtype)
    for slot in idx.unique().tolist():
        rows = idx == slot
        xi = x[rows].float()
        for i in range(slices):
            z = xi if op == "bgmv_expand" else xi @ a[i][slot, 0].float().T
            if shrink:
                ref[rows] = z
            else:
                ref[rows, i * w : (i + 1) * w] = (z @ b[i][slot, 0].float().T).to(dtype)
    out = torch.zeros_like(ref, device=device)
    binder = bind_adn if opts.backend == "adn" else bind
    activation = x.to(device)
    run = binder(torch, ops, op, activation, [t.to(device) for t in a], [t.to(device) for t in b], idx.to(device), out)
    run.activation = activation
    return run, out, ref


def verify(torch, run, out, ref, stream=None, *, check_op=None):
    # A stale output from graph capture cannot pass a replay check after reset.
    out.zero_()
    if stream is not None:
        stream.synchronize()
    run()
    if stream is not None:
        stream.synchronize()
    got = out.cpu()
    tol = {torch.float32: 2e-4, torch.float16: 2e-3, torch.bfloat16: 1e-2}[ref.dtype]
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
    if check_op:
        # A zero seed alone cannot distinguish accumulating from overwriting.
        out.fill_(0.125)
        stream.synchronize()
        run()
        stream.synchronize()
        expected = ref + 0.125 if check_op == "bgmv_expand" else ref
        torch.testing.assert_close(out.cpu(), expected, rtol=tol, atol=tol)
    return (got.float() - ref.float()).abs().max().item()


def observe_adn(run, stream, row):
    """A separate eager call records which dispatcher ops the Python function invoked."""
    try:
        from torch.utils._python_dispatch import TorchDispatchMode

        calls = Counter()

        class RecordOps(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                calls[func._schema.name] += 1
                return func(*args, **(kwargs or {}))

        with RecordOps():
            run()
        stream.synchronize()
        row["dispatcher_calls"] = dict(calls)
    except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
        row["dispatch_note"] = f"Operator tracing unavailable: {exc}"
        print(f"WARNING: {row['dispatch_note']}", file=sys.stderr)


def run_case(torch, torch_npu, ops, opts, row):
    npu = torch.npu
    stream = npu.current_stream()
    op, tokens = row["op"], row["tokens"]
    eager, out, ref = prepare(torch, ops, f"npu:{opts.device}", opts, op, tokens)
    is_adn = opts.backend == "adn"
    if is_adn:
        row["entry"] = f"{eager.func.__module__}.{eager.func.__qualname__}"
        row["schema"] = str(inspect.signature(eager.func))
    else:
        row["schema"] = str(eager.func._schema)
    run = eager
    if row["mode"] == "graph":
        for _ in range(opts.warmup):
            eager()
        out.zero_()
        npu.synchronize()
        graph = npu.NPUGraph()
        with npu.graph(graph, stream=stream):
            eager()
        # Keep eager (and therefore all captured tensor storage) alive.
        run = graph.replay
        # A captured Python branch might have cached the result of the original input.
        eager.activation.neg_()
        verify(torch, run, out, -ref, stream)
        eager.activation.neg_()
    row["max_abs"] = verify(torch, run, out, ref, stream, check_op=op)
    row.update(measure(npu, stream, run, out.zero_, opts))
    if is_adn and row["mode"] == "eager":
        out.zero_()
        observe_adn(run, stream, row)
    if opts.profile_iters:
        out.zero_()
        folder = opts.output / "profiles" / opts.backend / f"{op}_{tokens}_{row['mode']}"
        row.update(profile(torch_npu, stream, run, folder, opts.profile_iters, op, allow_extra=is_adn))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def show(row):
    metrics = " ".join(f"{k}={row[k]:.3f}" for k in METRICS if k in row)
    print(f"  {row['op']:12} T={row['tokens']:<5} {row['mode']:5} {metrics}", flush=True)
    if "error" in row:
        print("  ERROR:", row["error"], file=sys.stderr, flush=True)


def collect(opts):
    import torch
    import torch_npu

    if not torch.npu.is_available() or opts.device >= torch.npu.device_count():
        raise ValueError(f"NPU {opts.device} unavailable. Check driver and ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(f"npu:{opts.device}")
    ops, extension = load_ops(torch, opts)
    if opts.inspect:
        return 0
    path = opts.output / f"{opts.backend}.json"
    if path.exists():
        raise ValueError(f"{path} already exists. Use a fresh --output directory.")
    env = {k: os.getenv(k) for k in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_LAUNCH_BLOCKING", "TASK_QUEUE_ENABLE")}
    if env["ASCEND_LAUNCH_BLOCKING"] == "1":
        raise ValueError("Unset ASCEND_LAUNCH_BLOCKING=1 before measuring asynchronous dispatch")
    settings = {k: getattr(opts, k) for k in SETTINGS}
    rows = []
    report = dict(
        backend=opts.backend,
        extension=extension,
        config=settings,
        device=opts.device,
        chip=torch.npu.get_device_name(opts.device),
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        env=env,
        results=rows,
    )
    modes = ["eager", "graph"] if opts.mode == "both" else [opts.mode]
    torch.set_num_threads(1)
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        for mode in modes:
            for op in opts.op:
                for tokens in opts.tokens:
                    row = dict(op=op, tokens=tokens, mode=mode)
                    rows.append(row)
                    try:
                        run_case(torch, torch_npu, ops, opts, row)
                    except Exception as exc:
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    show(row)
                    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {path}", flush=True)
    return int(any("error" in r for r in rows))


def comparisons(direct, aclnn, adn=None):
    reports = [direct, aclnn] if adn is None else [direct, aclnn, adn]
    sides = BACKENDS[: len(reports)]
    if tuple(r["backend"] for r in reports) != sides:
        raise ValueError("Expected direct.json followed by aclnn.json and optionally adn.json")
    for report in reports[1:]:
        if direct["config"] != report["config"] or direct["chip"] != report["chip"]:
            raise ValueError("Benchmark arguments or NPU models differ. Repeat with matching settings.")
        for key in ("torch", "torch_npu", "device", "env"):
            if direct[key] != report[key]:
                print(f"WARNING: {report['backend']} {key} differs: {direct[key]} vs {report[key]}", file=sys.stderr)
    config = direct["config"]
    modes = ("eager", "graph") if config["mode"] == "both" else (config["mode"],)
    cases = [(op, n, mode) for mode in modes for op in config["op"] for n in config["tokens"]]
    indexed = []
    for report in reports:
        rows = report["results"]
        mapping = {(r["op"], r["tokens"], r["mode"]): r for r in rows}
        if set(cases) != set(mapping) or len(rows) != len(mapping):
            raise ValueError(f"Incomplete or duplicated cases in {report['backend']}")
        indexed.append(mapping)
    result = []
    for key in cases:
        values = {side: m[key] for side, m in zip(sides, indexed)}
        row = dict(
            op=key[0],
            tokens=key[1],
            mode=key[2],
            dtype=config["dtype"],
            rank=config["rank"],
            hidden=config["hidden"],
            width=config["width"],
            slices=config["slices"] if key[0] == "fused" else 1,
        )
        pairs = [("direct", "aclnn", "")]
        if adn is not None:
            pairs.extend([("aclnn", "adn", "adn_vs_aclnn_"), ("direct", "adn", "adn_vs_direct_")])
            row["adn_entry"] = values["adn"].get("entry", "")
            calls = values["adn"].get("dispatcher_calls", {})
            row["adn_dispatcher_calls"] = ", ".join(f"{name} x{n}" for name, n in calls.items())
            # Matching the registered BGMV op is useful evidence, but cannot prove identical binaries.
            native_name = values["aclnn"].get("schema", "").partition("(")[0]
            row["adn_same_bgmv_op"] = None
            if key[0].startswith("bgmv") and native_name and calls:
                row["adn_same_bgmv_op"] = calls.get(native_name, 0) == 1
        for metric in (*METRICS, "lora_kernel_us"):
            for side, record in values.items():
                row[side + "_" + metric] = record.get(metric)
            for base, current, prefix in pairs:
                x, y = values[base].get(metric), values[current].get(metric)
                row[prefix + "delta_" + metric] = y - x if x is not None and y is not None else None
                row[prefix + metric[:-3] + "_ratio"] = y / x if x and y is not None else None
        for side, record in values.items():
            for field in ("extra_compute_us", "memcpy_us", "kernels_per_call", "memcpys_per_call"):
                row[side + "_" + field] = record.get(field)
            row[side + "_error"] = record.get("error", "")
        result.append(row)
    return result


def merge(paths, output):
    rows = comparisons(*(json.loads(p.read_text(encoding="utf-8")) for p in paths))
    write_csv(output / "comparison.csv", rows)
    sections = [("ACLNN / direct", "")]
    if len(paths) == 3:
        sections.extend([("ADN / ACLNN", "adn_vs_aclnn_"), ("ADN / direct", "adn_vs_direct_")])
    for title, prefix in sections:
        print(f"{title:14}  (>1 = slower)       host   device   stream     wall")
        for row in rows:
            ratios = [row[prefix + k + "_ratio"] for k in ("host", "device", "stream", "wall")]
            values = " ".join(f"{x:7.3f}x" if x is not None else "     n/a" for x in ratios)
            print(f"{row['op']:12} T={row['tokens']:<6} {row['mode']:6}    {values}")
    print(f"Saved {output / 'comparison.csv'}")
    return int(any(row.get(side + "_error") for row in rows for side in BACKENDS))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    opts = options(argv)
    if not opts.inspect or opts.compare:
        opts.output.mkdir(parents=True, exist_ok=True)
    if opts.compare:
        return merge(opts.compare, opts.output)
    if opts.backend in BACKENDS:
        return collect(opts)
    if (opts.direct_load, opts.direct_ns) == (opts.aclnn_load, opts.aclnn_ns):
        raise ValueError("Identical extensions. Use separate --backend runs from their respective environments.")
    sides = BACKENDS if opts.backend == "all" else BACKENDS[:2]
    paths = [opts.output / (side + ".json") for side in sides]
    if not opts.inspect and any(p.exists() for p in paths):
        raise ValueError("Output already contains a benchmark. Use a fresh --output directory or --compare.")
    failed = False
    for side in sides:
        cmd = [sys.executable, str(Path(__file__).resolve()), *argv, "--backend", side, "--output", str(opts.output)]
        failed |= subprocess.run(cmd, check=False).returncode != 0
    if opts.inspect:
        return int(failed)
    if not all(p.is_file() for p in paths):
        raise ValueError(
            "Missing measurements. Check extension imports with --inspect or run each --backend separately."
        )
    return merge(paths, opts.output) or int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"ERROR: {exc}")
