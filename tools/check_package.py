#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the installed 910B package without importing PyTorch or opening an NPU."""

import argparse
import re
import subprocess
from pathlib import Path

OPS = (
    "bgmv_shrink",
    "bgmv_expand",
    "sgmv_shrink",
    "sgmv_expand",
    "lora_shrink_fused",
    "lora_expand_fused",
    "add_lora_swiglu_quant",
    "combined_lora_idx_finalize",
)


def check_ge_headers(vendor: Path, repair_from: Path | None = None) -> None:
    """Check GE's installed translation units, separately from ACLNN's public headers."""
    vendor = vendor.resolve()
    dynamic = vendor / "op_impl/ai_core/tbe/lora_aclnn_impl/dynamic"
    problems = []
    pending = []
    for op in OPS:
        directory = dynamic / op / "op_kernel"
        cpp = directory / f"{op}.cpp"
        if (
            not cpp.is_file()
            or not cpp.resolve().is_relative_to(vendor)
            or not directory.resolve().is_relative_to(vendor)
        ):
            problems.append(f"Missing or invalid kernel source: {cpp}")
            continue
        text = cpp.read_text(encoding="utf-8")
        if repair_from is not None:
            original = repair_from / op / "op_kernel" / cpp.name
            if not original.is_file() or original.read_text(encoding="utf-8") != text:
                problems.append(f"Kernel source mismatch: {cpp} vs {original}")
                continue
        # SDK headers (kernel_operator.h, lib/activation/swiglu.h) come from CANN.
        includes = re.findall(r'^\s*#\s*include\s*"([\w.]+\.h)"', text, re.MULTILINE)
        for name in dict.fromkeys(includes):
            if name == "kernel_operator.h":
                continue
            target = directory / name
            if target.is_symlink() or (target.exists() and not target.is_file()):
                problems.append(f"Invalid header path: {target}")
            elif repair_from is None:
                if not target.is_file():
                    problems.append(f"Missing header: {target}")
            else:
                source = repair_from / ("gmv" if name.startswith("gmv_") else f"{op}/op_kernel") / name
                if not source.is_file():
                    problems.append(f"Missing original header: {source}")
                elif not target.exists():
                    pending.append((source, target))
                elif target.read_text(encoding="utf-8") != source.read_text(encoding="utf-8"):
                    problems.append(f"Conflicting header: {target} vs {source}")
    if problems:
        hint = (
            "For a matching checkout, run tools/check_package.py with --repair-ge-headers ./ops."
            if repair_from is None
            else "Rebuild and install the matching CANN package in a clean directory."
        )
        raise SystemExit("GE kernel source check failed\n  " + "\n  ".join(problems) + "\n" + hint)
    # Validate the entire installation before changing it. Never replace an existing file.
    for source, target in pending:
        data = source.read_bytes()
        with target.open("xb") as output:
            output.write(data)
    if pending:
        print(f"Added {len(pending)} missing GE kernel headers under {dynamic}.")
    print(f"Checked GE source dependencies for {len(OPS)} kernels.")


def check(vendor: Path) -> None:
    api = vendor / "op_api"
    library = api / "lib" / "libcust_opapi.so"
    if not library.is_file():
        raise SystemExit(f"Missing {library}. Pass the path to vendors/lora_aclnn.")
    output = subprocess.check_output(["nm", "-D", "--defined-only", str(library)], text=True)
    symbols = {line.split()[-1].split("@")[0] for line in output.splitlines() if line.strip()}
    missing = []
    for name in OPS:
        header = f"aclnn_{name}.h"
        if not any((api / "include").rglob(header)):
            missing.append(header)
        function = "aclnn" + "".join(word.capitalize() for word in name.split("_"))
        for symbol in (function, function + "GetWorkspaceSize"):
            if symbol not in symbols:
                missing.append(symbol)
    for component in ("op_proto", "op_impl"):
        if not any((vendor / component).rglob("*.so")):
            missing.append(f"{component} shared library")
    if missing:
        raise SystemExit("Missing package components\n  " + "\n  ".join(missing))
    print(f"Found {len(OPS)} ACLNN headers, {2 * len(OPS)} API symbols and graph/implementation libraries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path, help="Installed vendors/lora_aclnn directory")
    parser.add_argument("--ge", action="store_true", help="Also check private headers used by TorchAir GE")
    parser.add_argument(
        "--repair-ge-headers",
        type=Path,
        metavar="OPS_DIR",
        help="Copy only missing GE headers from the matching checkout's ops/ directory",
    )
    args = parser.parse_args()
    check(args.vendor)
    if args.ge or args.repair_ge_headers is not None:
        check_ge_headers(args.vendor, args.repair_ge_headers)
