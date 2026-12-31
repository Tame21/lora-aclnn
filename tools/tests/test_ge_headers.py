# SPDX-License-Identifier: Apache-2.0
"""Check the installed GE sources without CANN or an NPU."""

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.check_package import OPS, check_ge_headers

SOURCE = Path(__file__).resolve().parents[2] / "ops"


class GEHeaderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.vendor = Path(tmp.name)
        dynamic = self.vendor / "op_impl/ai_core/tbe/lora_aclnn_impl/dynamic"
        self.entries = {}
        self.headers = {}
        for op in OPS:
            src = SOURCE / op / "op_kernel"
            dst = dynamic / op / "op_kernel"
            dst.mkdir(parents=True)
            self.entries[op] = shutil.copyfile(src / f"{op}.cpp", dst / f"{op}.cpp")
            tiling = f"{op}_tiling.h"
            self.headers[dst / tiling] = src / tiling
            if op.startswith(("bgmv_", "sgmv_")):
                for name in ("gmv_routing.h", f"gmv_{op.split('_')[-1]}.h"):
                    self.headers[dst / name] = SOURCE / "gmv" / name

    def snapshot(self):
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.vendor.rglob("*") if p.is_file()}

    def test_check_only_does_not_install_headers(self):
        before = self.snapshot()
        with self.assertRaisesRegex(SystemExit, "bgmv_shrink_tiling.h"):
            check_ge_headers(self.vendor)
        self.assertEqual(self.snapshot(), before)

    def test_repair_all_copies_and_repeat(self):
        check_ge_headers(self.vendor, SOURCE)
        self.assertEqual(set(self.vendor.rglob("*.h")), set(self.headers))
        self.assertEqual(len(self.headers), 16)
        for installed, original in self.headers.items():
            self.assertEqual(installed.read_bytes(), original.read_bytes())
        before = self.snapshot()
        check_ge_headers(self.vendor)
        check_ge_headers(self.vendor, SOURCE)
        self.assertEqual(self.snapshot(), before)

    def test_missing_shared_header_in_one_kernel(self):
        check_ge_headers(self.vendor, SOURCE)
        missing = self.entries["sgmv_expand"].with_name("gmv_routing.h")
        missing.unlink()
        with self.assertRaisesRegex(SystemExit, "gmv_routing.h"):
            check_ge_headers(self.vendor)
        check_ge_headers(self.vendor, SOURCE)
        self.assertEqual(missing.read_bytes(), self.headers[missing].read_bytes())

    def test_missing_entry(self):
        check_ge_headers(self.vendor, SOURCE)
        self.entries["bgmv_shrink"].unlink()
        with self.assertRaisesRegex(SystemExit, "bgmv_shrink.cpp"):
            check_ge_headers(self.vendor)

    def test_repair_rejects_different_source_before_writing(self):
        entry = self.entries[OPS[-1]]
        entry.write_bytes(entry.read_bytes() + b"\n// Another kernel revision\n")
        before = self.snapshot()
        with self.assertRaisesRegex(SystemExit, entry.name):
            check_ge_headers(self.vendor, SOURCE)
        self.assertEqual(self.snapshot(), before)

    def test_repair_does_not_overwrite_conflicting_header(self):
        header = self.entries["sgmv_shrink"].with_name("gmv_shrink.h")
        header.write_bytes(b"// Local modification\n")
        before = self.snapshot()
        with self.assertRaisesRegex(SystemExit, header.name):
            check_ge_headers(self.vendor, SOURCE)
        self.assertEqual(self.snapshot(), before)
