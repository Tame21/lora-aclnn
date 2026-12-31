# SPDX-License-Identifier: Apache-2.0
"""Run LoRA composite accuracy, NPU event timing and compiled graph checks on one A2."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.check_package import check_ge_headers
from tools.lora_cases import COMPOSITE_OPS, SGMV_OPS

ROOT = Path(__file__).resolve().parents[1]


def stages(opts):
    """Use separate processes so compiler state and graph pools cannot affect timing."""
    common = ["--device", str(opts.device), "--dtype", opts.dtype, "--seed", str(opts.seed), "--op", *opts.op]
    suite = "smoke" if opts.quick else "full"
    yield "accuracy", ["-m", "tools.accuracy", *common, "--mode", "both", "--suite", suite]
    short = ["--tokens", "16", "--warmup", "3", "--iters", "10", "--repeats", "3"] if opts.quick else []
    yield "benchmark", ["-m", "tools.benchmark", *common, "--mode", "both", *short]
    for mode in ("npugraph_ex", "ge"):
        if opts.compile in ("both", mode):
            yield mode, ["-m", "tools.accuracy", *common, "--mode", mode, "--suite", opts.compile_suite or suite]


def run_stage(name, args, directory):
    report = directory / f"{name}.json"
    cmd = [sys.executable, "-u", *args, "--output", str(report)]
    print(f"\n[{name}] {' '.join(cmd)}", flush=True)
    with (
        (directory / f"{name}.log").open("w", encoding="utf-8") as log,
        subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace"
        ) as process,
    ):
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
    result = {"passed": False, "returncode": process.returncode, "log": f"{name}.log"}
    try:
        data = json.loads(report.read_text(encoding="utf-8"))
        rows = data["results"]
        failures = [f"{row['mode']} {row['case']}" for row in rows if not row["passed"]]
        result.update(
            planned=data["planned"],
            completed=len(rows),
            modes=dict(Counter(row["mode"] for row in rows)),
            failures=failures,
            passed=process.returncode == 0 and not failures and len(rows) == data["planned"] > 0,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["error"] = f"Missing or invalid report: {exc}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Logical NPU device ID")
    parser.add_argument("--dtype", choices=("fp16", "bf16", "both"), default="both")
    parser.add_argument("--op", nargs="+", choices=(*COMPOSITE_OPS, *SGMV_OPS), default=COMPOSITE_OPS)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quick", action="store_true", help="Smoke accuracy and shortened timing at 16 tokens")
    parser.add_argument(
        "--compile",
        choices=("both", "npugraph_ex", "ge", "none"),
        default="both",
        help="Extra torch.compile checks. Eager and ACL Graph are always tested",
    )
    parser.add_argument(
        "--compile-suite", choices=("smoke", "full"), help="Override the accuracy suite for compilation"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output", help="Parent of a new run directory")
    parser.add_argument("--list", action="store_true", help="Show the planned commands without running them")
    opts = parser.parse_args()
    if opts.device < 0:
        parser.error("--device must be nonnegative")
    plan = dict(stages(opts))
    if opts.list:
        for name, args in plan.items():
            print(f"[{name}] python3 {' '.join(args)}")
        return 0

    vendor = os.environ.get("LORA_VENDOR")
    if "ge" in plan and vendor:
        check_ge_headers(Path(vendor))

    opts.output_dir.mkdir(parents=True, exist_ok=True)
    kind = "sgmv" if set(opts.op).issubset(SGMV_OPS) else "composite"
    prefix = f"{kind}-{datetime.now():%Y%m%d-%H%M%S}-"
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=opts.output_dir)).resolve()
    print(f"Reports: {directory}", flush=True)
    results = {}
    for name, args in plan.items():
        results[name] = run_stage(name, args, directory)
        passed = len(results) == len(plan) and all(stage["passed"] for stage in results.values())
        summary = {"passed": passed, "device": opts.device, "requested": list(plan), "stages": results}
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nReports: {directory}")
    for name, stage in results.items():
        status = "PASS" if stage["passed"] else "FAIL"
        print(f"{name:14} {status}  {stage.get('completed', 0)}/{stage.get('planned', '?')} completed  {stage['log']}")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
