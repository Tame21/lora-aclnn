#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the installed 910B package without importing PyTorch or opening an NPU."""

import argparse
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
    check(parser.parse_args().vendor)
