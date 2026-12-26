# SPDX-License-Identifier: MIT
"""Offline report tests. No ggml, WSL, model or prior capture needed."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import report


def fixtures(cap=6, synthetic=False):
    rows = []
    for layer in ((0, 1) if synthetic else (0, 1, 3, 24, 25, 51)):
        for t in sorted({1, min(4, cap), cap}):
            for method, ms in (("ggml", 15), ("flash", 11), ("reshape", 10), ("dense4", 8)):
                r = dict(layer=layer, n=2000, d=128, dv=128, threads=t, method=method,
                         pass_heads=32, max_rel_l2=.02, min_cosine=.999,
                         max_prob_l1=(-1 if method == "flash" else .02),
                         max_pack_delta=0, work_bytes=100)
                r.update({k: ms * (7 - t) for k in report.TIMES})
                rows.append(r)
    return rows


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def create(self, rows, synthetic=False):
        with (self.out / "bench.csv").open("w", newline="", encoding="ascii") as stream:
            writer = csv.DictWriter(stream, fieldnames=report.HEADER)
            writer.writeheader()
            writer.writerows(rows)
        with contextlib.redirect_stdout(io.StringIO()) as console:
            result = report.create(self.out, synthetic)
        self.assertEqual(json.loads((self.out / "summary.json").read_text(encoding="utf-8")), result)
        self.assertIn("Attention単体", (self.out / "summary.md").read_text(encoding="utf-8"))
        self.assertIn("最大L2", console.getvalue())
        return result

    def test_comparison(self):
        s = self.create(fixtures()[::-1])
        self.assertEqual(list(s["threads"]), ["1", "4", "6"])
        self.assertEqual(s["best_overall"], dict(method="dense4", threads=6, ms=48.0))
        self.assertEqual(s["best_stock"], dict(method="flash", threads=6, ms=66.0))
        self.assertAlmostEqual(s["overall_speedup"], 11/8)
        for group in s["threads"].values():
            data = group["methods"]
            self.assertEqual(group["best_stock"], "flash")
            self.assertEqual(data["reshape"]["gate"], "LAB_CANDIDATE")
            self.assertEqual(data["reshape"]["wins"], 12)
            self.assertEqual(data["dense4"]["heads"], 192)
            self.assertIsNone(data["flash"]["max_prob_l1"])

    def test_synthetic_and_caps(self):
        for cap in range(1, 7):
            with self.subTest(cap=cap):
                s = self.create(fixtures(cap, True), True)
                self.assertEqual(list(s["threads"]), list(map(str, sorted({1, min(4, cap), cap}))))
                self.assertEqual(s["threads"]["1"]["methods"]["dense4"]["gate"], "SYNTHETIC")

    def test_matched_round_wins(self):
        rows = fixtures()
        for r in rows:
            if r["method"] == "dense4":
                for k in report.TIMES[:4 if r["threads"] == 6 else 3]:
                    r[k] = 11 * (7 - r["threads"])  # A tie is not a win
            if r["threads"] == 1 and r["method"] == "reshape":
                for k in report.TIMES:
                    r[k] = 65  # 66/65 < 1.10
        groups = self.create(rows)["threads"]
        self.assertEqual(groups["6"]["methods"]["dense4"]["wins"], 8)
        self.assertEqual(groups["6"]["methods"]["dense4"]["gate"], "NO_PASS")
        self.assertEqual(groups["4"]["methods"]["dense4"]["gate"], "LAB_CANDIDATE")
        self.assertEqual(groups["1"]["methods"]["reshape"]["gate"], "NO_PASS")

    def test_median_of_sums(self):
        rows = fixtures(1)
        for r in rows:
            for i, k in enumerate(report.TIMES):
                r[k] = 50 if r["layer"] % 3 == i % 3 else 1
        result = self.create(rows)
        # Layer count by residue is 4, 2, 0. The median total is 2*50+4.
        totals = [sum(r[k] for r in rows if r["method"] == "ggml") for k in report.TIMES]
        self.assertGreater(sorted(totals)[5], 6)
        self.assertEqual(result["threads"]["1"]["methods"]["ggml"]["ms"], sorted(totals)[5])

    def test_quality_and_pack_block(self):
        rows = fixtures(1)
        rows[1].update(pass_heads=31, min_cosine=.98)
        group = self.create(rows)["threads"]["1"]
        self.assertEqual(group["best_stock"], "ggml")
        self.assertEqual(group["methods"]["flash"]["gate"], "QUALITY")
        self.assertEqual(group["methods"]["dense4"]["gate"], "REF_MISMATCH")
        rows[0].update(pass_heads=31, max_rel_l2=.03)
        group = self.create(rows)["threads"]["1"]
        self.assertIsNone(group["best_stock"])
        self.assertIsNone(group["methods"]["dense4"]["speedup"])
        rows = fixtures(4)
        rows[0]["max_pack_delta"] = 1e-10
        s = self.create(rows)
        self.assertIsNone(s["best_overall"])
        self.assertEqual(s["threads"]["4"]["methods"]["dense4"]["gate"], "PACK_ERROR")

    def test_invalid_data(self):
        rows = fixtures()
        cases = [[], rows[:-1], rows + [rows[0]], [r for r in rows if r["threads"] != 4]]
        for bad in ({"n": 2999}, {"dv": 0}, {"method": "unknown"}, {"threads": 7},
                    {"r1_ms": 0}, {"r11_ms": "NaN"}, {"min_cosine": "Inf"},
                    {"pass_heads": 30}, {"max_prob_l1": -1}, {"max_prob_l1": .03},
                    {"max_pack_delta": -1}, {"max_rel_l2": .03}, {"work_bytes": -1}):
            cases.append([{**rows[0], **bad}] + rows[1:])
        cases.append([rows[0], {**rows[1], "max_prob_l1": 0}] + rows[2:])
        for i, bad_rows in enumerate(cases):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.create(bad_rows)
        with self.assertRaises(ValueError):
            self.create(fixtures(1, True))
        with self.assertRaises(ValueError):
            self.create([{**r, "n": 1999} for r in fixtures(1, True)], True)


if __name__ == "__main__":
    unittest.main()
