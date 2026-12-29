# SPDX-License-Identifier: Apache-2.0
"""Validate individual and composite LoRA operators against CPU references on Ascend 910B."""

import argparse
import sys
from pathlib import Path

if not __package__:  # Also support python tools/accuracy.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.lora_cases import accuracy_cases
from tools.lora_runner import common_args, run_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--case", help="Exact name from --suite full --list, overrides suite selection")
    opts, dtypes = common_args(parser, dtype="both", mode="eager", allow_compile=True)
    cases = accuracy_cases(dtypes, opts.suite == "full" or opts.case is not None)
    return run_suite(opts, (case for case in cases if opts.case is None or case.name == opts.case))


if __name__ == "__main__":
    raise SystemExit(main())
