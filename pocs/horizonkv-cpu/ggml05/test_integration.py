# SPDX-License-Identifier: MIT
"""Offline Linux integration test. Build first, then run python3 test_integration.py.

Only the Windows RAM reading and the Windows-to-WSL process boundary are
substituted. The Linux wrapper, binary, CSV validation, report and ZIP are real.
This fixture exercises the replay format. It contains no measured Muse data.
"""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import launcher as l


N, D = 2000, 128
SCALE = struct.unpack("<f", struct.pack("<f", 1 / math.sqrt(D)))[0]
METHODS = ("ggml", "flash", "reshape", "dense4")
TIMES = [f"r{i}_ms" for i in range(12)]


def row(values):
    return struct.pack(f"<{len(values)}f", *values)


def write_layer(path, level):
    """Independent oracle: each query sees just one coordinate of two alternating keys.

    All Q, K and V values are exactly representable in F16. Each KV group
    serves 16 queries. Its two row types occur N/2 times each, so softmax
    reduces analytically to a two-way mixture for each query.
    """
    queries, keys, values, probabilities, outputs = (bytearray() for _ in range(5))
    for group in range(2):
        sign = 1 if group == 0 else -1
        key = [sign * (1 + j % 8) for j in range(D)]
        even = [sign * (1 + (j + level) % 5 / 4) for j in range(D)]
        odd = [sign * (1 + j % 7) / 8 for j in range(D)]
        keys.extend((row(key) + row([-v for v in key])) * (N // 2))
        values.extend((row(even) + row(odd)) * (N // 2))
        for h in range(16):
            j = (17 * h + level) % D
            q = [0.0] * D
            q[j] = (h + 1) / 8
            queries.extend(row(q))
            z = q[j] * key[j] * SCALE
            mix = 1 / (1 + math.exp(-2 * z))
            probabilities.extend(row([2 * mix / N, 2 * (1 - mix) / N]) * (N // 2))
            outputs.extend(row([mix * a + (1 - mix) * b for a, b in zip(even, odd)]))
    with path.open("wb") as f:
        f.write(struct.pack("<8s7If", b"HKV030\0\0", level, N, D, D, 32, 2, 1, SCALE))
        for payload in (queries, keys, values, probabilities, outputs):
            f.write(payload)


def fixture(root):
    folder = root / "local_replay"
    folder.mkdir(parents=True)
    meta = {"status": "COMPLETE", "target_case": "A2000", "target_tokens": N,
            "replay_capture": {"complete": True, "errors": []}}
    (root / "observation.json").write_text(json.dumps(meta), encoding="utf-8")
    for level, path in zip(l.LAYERS, l.layers(folder)):
        write_layer(path, level)
    return folder


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash"), "Linux bash required")
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        flags = set(Path("/proc/cpuinfo").read_text().split())
        if not {"avx2", "fma", "f16c"} <= flags:
            self.skipTest("AVX2, FMA and F16C required")
        tmp = tempfile.TemporaryDirectory(prefix="hkv private fixture ")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        for name in ("run_wsl.sh", "bench-linux-x64", "bench-linux-x64.sha256"):
            shutil.copyfile(l.ROOT / name, self.base / name)

    def measure(self, mode, folder=None):
        def command(mode, out, source, digest):
            return ["/bin/bash", str(self.base / "run_wsl.sh"), mode, str(out),
                    str(source) if source else "-", digest]

        with patch.object(l, "ROOT", self.base), patch.object(l, "command", command), \
                patch.object(l, "free_ram", return_value=l.FLOOR + l.GIB), \
                contextlib.redirect_stdout(io.StringIO()) as console:
            out, status = l.measure(mode, folder)
        if status.get("exit_code") == 26:
            self.skipTest("Linux RAM safety guard stopped the benchmark")
        if status["status"] != "COMPLETE":
            log = out / "local-stderr.txt"
            stderr = log.read_text(errors="replace") if log.exists() else ""
            self.fail(f"{status}\n{console.getvalue()}\n{stderr[-2000:]}")
        return out, status

    def check_archive(self, out, status, expected):
        with zipfile.ZipFile(out / "HKV_05_share.zip") as z:
            self.assertEqual(sorted(z.namelist()), sorted(expected))
            self.assertEqual(json.loads(z.read("status.json")), status)
            for name in z.namelist():
                content = z.read(name)
                self.assertNotIn(str(self.base).encode(), content)
                self.assertNotIn(b"HKV030\0\0", content)
                self.assertNotIn(b"HKV05:READY", content)

    def test_self_test(self):
        out, status = self.measure("selftest")
        self.check_archive(out, status, ["status.json"])

    def test_synthetic(self):
        out, status = self.measure("synthetic")
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["synthetic"])
        self.assertEqual(set(summary["layers"]), {"0", "1"})
        for group in summary["threads"].values():
            for item in group["methods"].values():
                self.assertNotEqual(item["gate"], "LAB_CANDIDATE")
        self.check_archive(out, status, ["bench.csv", "status.json", "summary.json", "summary.md"])

    def test_replay_six_layers(self):
        folder = fixture(self.base / "private captures")
        self.assertEqual(l.inspect_capture(folder), "A2000")
        before = l.fingerprint(folder)
        out, status = self.measure("replay", folder)
        self.assertEqual(status["input_sha256"], before)
        self.assertEqual(l.fingerprint(folder), before)
        cap = min(6, status["wsl_available_cpus"])
        threads = sorted({1, min(4, cap), cap})
        self.assertEqual(status["tested_threads"], threads)
        self.assertEqual(l.validate_csv(out / "bench.csv"), threads)

        with (out / "bench.csv").open(encoding="ascii", newline="") as f:
            rows = list(csv.DictReader(f))
        expected = [(layer, t, method) for layer in l.LAYERS for t in threads for method in METHODS]
        self.assertCountEqual([(int(r["layer"]), int(r["threads"]), r["method"]) for r in rows], expected)
        for r in rows:
            with self.subTest(layer=r["layer"], method=r["method"], threads=r["threads"]):
                self.assertEqual(tuple(int(r[k]) for k in ("n", "d", "dv")), (N, D, D))
                self.assertEqual(int(r["pass_heads"]), 32)
                self.assertEqual(float(r["max_pack_delta"]), 0)
                self.assertLess(float(r["max_rel_l2"]), 0.003)
                self.assertGreater(float(r["min_cosine"]), 0.999)
                if r["method"] == "flash":
                    self.assertEqual(float(r["max_prob_l1"]), -1)
                else:
                    self.assertTrue(0 <= float(r["max_prob_l1"]) < 0.003)
                self.assertTrue(all(float(r[col]) > 0 for col in TIMES))
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summary["synthetic"])  # The fixture exercises the real replay path.
        self.assertEqual(set(summary["threads"]), set(map(str, threads)))
        for group in summary["threads"].values():
            self.assertTrue(group["both_stock_ok"])
            for item in group["methods"].values():
                self.assertEqual(item["pass_heads"], 192)
                self.assertEqual(len(item["rounds_ms"]), len(TIMES))
        self.assertTrue((out / "summary.md").read_text(encoding="utf-8").strip())
        self.check_archive(out, status, ["bench.csv", "status.json", "summary.json", "summary.md"])

        # A damaged capture must fail preflight before any Linux process starts.
        broken = l.layers(folder)[-1]
        with broken.open("r+b") as f:
            f.truncate(broken.stat().st_size - 1)
        with self.assertRaises(ValueError):
            l.inspect_capture(folder)


if __name__ == "__main__":
    unittest.main(verbosity=2)
