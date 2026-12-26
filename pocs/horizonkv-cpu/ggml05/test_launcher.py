# SPDX-License-Identifier: MIT
"""Offline launcher tests. No models or real snapshots required."""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

import launcher as l


def capture(base, stamp, case="A2000"):
    folder = base / "results" / stamp / "local_replay"
    folder.mkdir(parents=True)
    n = int(case[1:])
    data = {"status": "COMPLETE", "target_case": case, "target_tokens": n,
            "replay_capture": {"complete": True, "errors": []}}
    (folder.parent / "observation.json").write_text(json.dumps(data), encoding="utf-8")
    for level, path in zip(l.LAYERS, l.layers(folder)):
        d, dv = 32, 1
        with path.open("wb") as f:
            f.write(l.HEADER.pack(b"HKV030\0\0", level, n, d, dv, 32, 2, 1, 1 / math.sqrt(d)))
            f.truncate(l.HEADER.size + 4 * (32 * d + 2 * n * (d + dv) + 32 * (n + dv)))
    return folder


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hkv05 with spaces ")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.kit = self.base / "v0.5" / "v0.5"
        self.kit.mkdir(parents=True)
        self.old = self.base / l.OLD_KIT / l.OLD_KIT
        self.old.mkdir(parents=True)
        for mocked in [patch.object(l, "ROOT", self.kit), patch.object(Path, "home", return_value=self.base)]:
            mocked.start()
            self.addCleanup(mocked.stop)

    def test_auto_and_manual(self):
        a = capture(self.old, "20260101-010000-000000")
        b = capture(self.old, "20260101-020000-000000", "B4000")
        bad = capture(self.old, "20260101-030000-000000")
        l.layers(bad)[2].unlink()
        self.assertEqual(l.choose(l.discover()), a)
        for base in [b, b.parent, b.parent.parent, self.old, self.old.parent]:
            self.assertEqual(l.choose(l.candidates(base), False), b)
        self.assertEqual(l.choose(l.candidates(a.parent)), a)
        (a.parent / "observation.json").write_text('{"status":"INCOMPLETE"}', encoding="utf-8")
        self.assertIsNone(l.choose(l.discover()))

    def test_bad_header_and_changed_fingerprint(self):
        folder = capture(self.old, "20260101-010000-000000")
        before = l.fingerprint(folder)
        with l.layers(folder)[1].open("r+b") as f:
            f.write(b"WRONG")
        self.assertNotEqual(l.fingerprint(folder), before)
        with self.assertRaises(ValueError):
            l.inspect_capture(folder)

    def test_safety_stop_and_no_paths_in_status(self):
        with patch.object(l, "free_ram", return_value=l.FLOOR - 1), \
                patch.object(l.subprocess, "Popen") as popen, contextlib.redirect_stdout(io.StringIO()):
            out, status = l.measure("synthetic")
        popen.assert_not_called()
        self.assertEqual(status["status"], "STOP")
        with zipfile.ZipFile(out / "HKV_05_share.zip") as z:
            self.assertEqual(z.namelist(), ["status.json"])
            self.assertNotIn(str(self.base), z.read("status.json").decode())

    def test_summary_whitelist_and_no_shared_raw_data(self):
        out = self.kit
        for name in ["bench.csv", "summary.json", "summary.md", "local-stderr.txt", "layer-00.hkv"]:
            (out / name).write_bytes(b"fixture")
        with zipfile.ZipFile(l.archive(out, {"status": "COMPLETE", "mode": "replay"})) as z:
            self.assertEqual(set(z.namelist()), {"bench.csv", "summary.json", "summary.md", "status.json"})

    def test_reject_unexpected_output(self):
        path = self.kit / "bench.csv"
        path.write_text("mode,time_ms\nexact_qk,-1.023e-08\n", encoding="utf-8")
        l.validate_csv(path)
        for value in ("=1+1", "C:/Users/fixture", "one row,extra", "1e999"):
            path.write_text(f"mode,time_ms\nexact_qk,{value}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                l.validate_csv(path)

    def test_ggml_abort_is_local_only(self):
        fake = [sys.executable, "-c",
                "import sys; print('HKV05:CPU 3 3', file=sys.stderr); "
                "print('HKV05:MIN_KIB 2097152', file=sys.stderr); "
                "print('HKV05:BENCH_RC 134', file=sys.stderr); "
                "print('private ggml log', file=sys.stderr); sys.exit(29)"]
        with patch.object(l, "free_ram", return_value=l.FLOOR), \
                patch.object(l, "binary_digest", return_value="0"*64), \
                patch.object(l, "command", return_value=fake), \
                contextlib.redirect_stdout(io.StringIO()) as console:
            out, status = l.measure("selftest")
        self.assertIn("SIGABRT", console.getvalue())
        self.assertEqual(status["status"], "ERROR")
        self.assertEqual(status["benchmark_exit_code"], 134)
        self.assertEqual(status["wsl_available_cpus"], 3)
        self.assertEqual(status["thread_cap"], 3)
        self.assertEqual(status["minimum_wsl_available_gib"], 2)
        with zipfile.ZipFile(out / "HKV_05_share.zip") as z:
            self.assertEqual(z.namelist(), ["status.json"])
            self.assertNotIn("private ggml log",z.read("status.json").decode())

    def test_csv_thread_counts(self):
        path = self.kit / "bench.csv"
        path.write_text("threads,ms\n6,1.5\n1,2.5\n6,4.0\n", encoding="ascii")
        self.assertEqual(l.validate_csv(path), [1,6])
        for value in ("0","7","-1","NaN","8"):
            path.write_text(f"threads,ms\n{value},1.0\n", encoding="ascii")
            with self.assertRaises(ValueError):
                l.validate_csv(path)

    def test_abort_requested_during_measurement(self):
        marker = self.kit / "replay.stop"
        class Child:
            def poll(self):
                return None
            def wait(self,timeout):
                if not marker.exists():
                    raise ValueError("stop marker missing before wait")
                return 25
        l.stop_child(Child(),marker)
        self.assertTrue(marker.exists())

    def test_wsl_exit_without_done_is_not_complete(self):
        with patch.object(l, "free_ram", return_value=l.FLOOR), \
                patch.object(l, "binary_digest", return_value="0"*64), \
                patch.object(l, "command", return_value=[sys.executable, "-c", "print('unexpected')"]), \
                contextlib.redirect_stdout(io.StringIO()):
            out, status = l.measure("synthetic")
        self.assertEqual(status["status"], "ERROR")
        with zipfile.ZipFile(out / "HKV_05_share.zip") as z:
            self.assertEqual(z.namelist(), ["status.json"])

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash"), "requires Linux bash")
    def test_linux_wrapper_uses_quoted_args_and_stop_file(self):
        if not all(flag in Path("/proc/cpuinfo").read_text() for flag in ("avx2", "fma", "f16c")):
            self.skipTest("test CPU lacks AVX2/FMA/F16C")
        script = self.kit / "run_wsl.sh"
        shutil.copyfile(Path(__file__).with_name("run_wsl.sh"), script)
        binary = self.kit / "bench-linux-x64"
        binary.write_text('#!/bin/bash\n[[ "$#" == 6 && -f "$6" ]] || exit 9\n'
                          '[[ "$OMP_THREAD_LIMIT" -le 6 && "$HKV_MAX_THREADS" == "$OMP_THREAD_LIMIT" ]] || exit 10\n'
                          '[[ "$OPENBLAS_NUM_THREADS" == "1" ]] || exit 11\n'
                          'printf "mode,ms,threads\\nexact,0.5,1\\n"\n'
                          'if (( HKV_MAX_THREADS > 4 )); then echo "exact,0.5,4"; fi\n'
                          'if (( HKV_MAX_THREADS > 1 )); then echo "exact,0.5,$HKV_MAX_THREADS"; fi\n', encoding="utf-8")
        digest = l.sha256(binary)
        (self.kit / "bench-linux-x64.sha256").write_text(digest + "  bench-linux-x64\n", encoding="ascii")
        folder = capture(self.old / "literal $(ignored) $shell", "20260101-010000-000000")
        before = l.fingerprint(folder)
        def mock_command(mode, out, source, verified):
            return ["bash", str(script), mode, str(out), str(source), verified]
        def fake_report(out, synthetic):
            self.assertFalse(synthetic)
            self.assertIn("exact,0.5", (out / "bench.csv").read_text())
            for filename in ("summary.json", "summary.md"):
                (out / filename).write_text("{}", encoding="utf-8")
        with patch.object(l, "free_ram", return_value=l.FLOOR + 100), \
                patch.object(l, "command", side_effect=mock_command), \
                patch.dict(os.environ, {"OMP_NUM_THREADS":"100","OMP_THREAD_LIMIT":"100"}), \
                patch.dict(sys.modules, {"report": types.SimpleNamespace(create=fake_report)}), \
                contextlib.redirect_stdout(io.StringIO()):
            out, status = l.measure("replay", folder)
        if status.get("exit_code") == 26:
            self.skipTest("Linux host has less than 1 GiB available")
        self.assertEqual(status["status"], "COMPLETE", (out / "local-stderr.txt").read_text())
        self.assertEqual(l.fingerprint(folder), before)
        self.assertEqual(status["input_sha256"], before)
        self.assertEqual(status["thread_cap"],min(6,status["wsl_available_cpus"]))
        cap = status["thread_cap"]
        self.assertEqual(status["tested_threads"], sorted({1, min(4, cap), cap}))
        self.assertGreaterEqual(status["minimum_wsl_available_gib"],1.0)
        cmd = mock_command("replay", out, folder, "0"*64)
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 22)
        (out / "replay.stop").touch()
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
