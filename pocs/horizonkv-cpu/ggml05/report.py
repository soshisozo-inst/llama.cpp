# SPDX-License-Identifier: MIT
"""Validate and summarize matched, single-query ggml CPU replay measurements."""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

STOCK = ("ggml", "flash")
METHODS = STOCK + ("reshape", "dense4")
ROUNDS = 12
TIMES = tuple(f"r{i}_ms" for i in range(ROUNDS))
INTEGERS = ("layer", "n", "d", "dv", "threads", "pass_heads", "work_bytes")
ERRORS = ("max_rel_l2", "min_cosine", "max_prob_l1", "max_pack_delta")
HEADER = INTEGERS[:5] + ("method", "pass_heads") + ERRORS + ("work_bytes",) + TIMES


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path: Path, synthetic: bool):
    layers = (0, 1) if synthetic else (0, 1, 3, 24, 25, 51)
    rows, shapes = {}, {}
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        require(tuple(next(reader, ())) == HEADER, "bench.csvの列名または順序が不正です。")
        for values in reader:
            require(len(values) == len(HEADER), "CSVの列数が不正です。")
            row = dict(zip(HEADER, values))
            for field in INTEGERS:
                row[field] = int(row[field])
            for field in ERRORS + TIMES:
                row[field] = float(row[field])
                require(math.isfinite(row[field]), "計測値に非有限値があります。")
            layer, threads, method = row["layer"], row["threads"], row["method"]
            key = (layer, threads, method)
            require(layer in layers and method in METHODS and 1 <= threads <= 6, "測定条件が不正です。")
            require(key not in rows, "同じ層、スレッド数、方式の計測が重複しています。")
            n, d, dv = row["n"], row["d"], row["dv"]
            require(1 <= n <= 4000 and (not synthetic or n == 2000)
                    and 32 <= d <= 512 and d % 32 == 0 and 1 <= dv <= 512, "QKVの形状が不正です。")
            require(shapes.setdefault(layer, (n, d, dv)) == (n, d, dv), "同じ層でQKVの形状が異なります。")
            require(row["work_bytes"] >= 0 and all(row[k] > 0 for k in TIMES), "計測時間または作業領域が不正です。")
            prob, cosine = row["max_prob_l1"], row["min_cosine"]
            require((prob == -1 if method == "flash" else prob >= 0)
                    and abs(cosine) <= 1.000001 and row["max_rel_l2"] >= 0
                    and row["max_pack_delta"] >= 0, "誤差の範囲またはFlashの欠測値が不正です。")
            valid = row["max_rel_l2"] <= .02 and cosine >= .999 and (method == "flash" or prob <= .02)
            require(0 <= row["pass_heads"] <= 32 and valid == (row["pass_heads"] == 32),
                    "照合ヘッド数と誤差の判定が一致しません。")
            rows[key] = row
    require(rows, "ベンチマークに測定行がありません。")
    cap = max(t for _, t, _ in rows)
    threads = sorted({1, min(4, cap), cap})
    require(set(rows) == {(l, t, m) for l in layers for t in threads for m in METHODS},
            "層・方式・スレッド数の組み合わせに不足または余分な行があります。")
    return rows, layers, threads


def combine(items):
    totals = [math.fsum(r[k] for r in items) for k in TIMES]
    ms = statistics.median(totals)
    require(math.isfinite(ms), "時間の合計が範囲外です。")
    passed = sum(r["pass_heads"] for r in items)
    max_prob = max(r["max_prob_l1"] for r in items)
    return dict(ms=ms, rounds_ms=totals, pass_heads=passed, heads=32 * len(items),
                quality_ok=passed == 32 * len(items),
                failed_layers=[r["layer"] for r in items if r["pass_heads"] < 32],
                max_rel_l2=max(r["max_rel_l2"] for r in items),
                min_cosine=min(r["min_cosine"] for r in items),
                max_prob_l1=None if max_prob == -1 else max_prob,
                max_pack_delta=max(r["max_pack_delta"] for r in items),
                max_layer_work_bytes=max(r["work_bytes"] for r in items))


def summarize(rows, layers, threads, synthetic):
    # All methods use the same packed K/V inputs. Any conversion loss blocks promotion.
    pack_delta = max(r["max_pack_delta"] for r in rows.values())
    groups, valid = {}, []
    for t in threads:
        methods = {m: combine([rows[l, t, m] for l in layers]) for m in METHODS}
        stock = [m for m in STOCK if methods[m]["quality_ok"]]
        best = min(stock, key=lambda m: methods[m]["ms"], default=None)
        ref = methods.get(best)
        for m, item in methods.items():
            ratio = ref["ms"] / item["ms"] if ref else None
            wins = sum(a < b for a, b in zip(item["rounds_ms"], ref["rounds_ms"])) if ref else None
            if item["quality_ok"] and pack_delta == 0:
                valid.append(dict(method=m, threads=t, ms=item["ms"]))
            if not item["quality_ok"]:
                gate = "QUALITY"
            elif pack_delta:
                gate = "PACK_ERROR"
            elif synthetic:
                gate = "SYNTHETIC"
            elif m in STOCK:
                gate = "CONTROL"
            elif len(stock) < 2:
                gate = "REF_MISMATCH"
            elif ratio >= 1.10 and wins >= 9:
                gate = "LAB_CANDIDATE"
            else:
                gate = "NO_PASS"
            item.update(speedup=ratio, wins=wins, gate=gate)
        groups[str(t)] = dict(best_stock=best, both_stock_ok=len(stock) == 2, methods=methods)
    best_stock = min((v for v in valid if v["method"] in STOCK), key=lambda v: v["ms"], default=None)
    best_all = min(valid, key=lambda v: v["ms"], default=None)
    result = dict(version="0.5", synthetic=synthetic, rounds=ROUNDS, max_pack_delta=pack_delta,
                  threads=groups, best_stock=best_stock, best_overall=best_all,
                  overall_speedup=(best_stock["ms"] / best_all["ms"] if best_stock else None))
    result["layers"] = {
        str(l): dict(n=rows[l, 1, "ggml"]["n"], d=rows[l, 1, "ggml"]["d"],
                     dv=rows[l, 1, "ggml"]["dv"],
                     median_ms={str(t): {m: statistics.median(rows[l, t, m][k] for k in TIMES)
                                         for m in METHODS} for t in threads})
        for l in layers}
    return result


def show_best(summary):
    def name(entry):
        if not entry:
            return "なし"
        return f"{entry['method']} {entry['threads']}スレッド {entry['ms']:.3f} ms"

    text = f"照合通過の最速（全スレッド数、参考）  標準 {name(summary['best_stock'])} ／ 全方式 {name(summary['best_overall'])}"
    if summary["overall_speedup"] is not None:
        text += f"  {summary['overall_speedup']:.3f}倍"
    return text


def render(summary):
    title = "合成2層・動作確認専用" if summary["synthetic"] else "保存済み実QKV・6層"
    intro = f"{title} ／ 最後の1クエリ ／ 各回の層合計の中央値（12回）"
    scope = "WSL上のAttention単体です。モデル全体の速度、入力処理、メール精度は未測定です。"
    table = ["スレッド", "方式", "ms", "標準最速", "速度比", "勝数", "照合", "最大相対L2",
             "最小cos", "最大確率L1", "判定"]
    md = ["# HorizonKV CPU 0.5", "", intro, "", scope, "",
          "|" + "|".join(table) + "|", "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    console = [intro, " t  方式          ms   標準    速度比   勝数    照合    最大L2   最小cos   確率L1  判定"]
    for t, group in summary["threads"].items():
        best = group["best_stock"] or "-"
        for m, a in group["methods"].items():
            ratio = f"{a['speedup']:.3f}x" if a["speedup"] is not None else "-"
            wins = f"{a['wins']}/12" if a["wins"] is not None and m != best else "-"
            heads = f"{a['pass_heads']}/{a['heads']}"
            prob = f"{a['max_prob_l1']:.2g}" if a["max_prob_l1"] is not None else "-"
            l2, cos = f"{a['max_rel_l2']:.2g}", f"{a['min_cosine']:.6f}"
            ms, gate = f"{a['ms']:.3f}", a["gate"]
            md.append("|" + "|".join((t, m, ms, best, ratio, wins, heads, l2, cos, prob, gate)) + "|")
            console.append(f"{t:>2}  {m:<7} {ms:>8}  {best:<5} {ratio:>7} {wins:>6} {heads:>7} "
                           f"{l2:>8} {cos:>9} {prob:>8}  {gate}")
    notes = [show_best(summary), f"K/VのF16変換時の最大絶対差 {summary['max_pack_delta']:.6g}。"
             "Flashの確率L1は取得できません。"]
    console += notes + [scope]
    md += ["", notes[0], "", notes[1], "",
           "標準はggmlとflashのうち同じスレッド数で照合に通った最速方式です。速度比は標準の中央値を各方式の中央値で割った値です。"
           "勝数は同じ回の層合計が標準より短かった回数です。同着を除きます。全スレッド数での比較は判定に使いません。",
           "",
           "全ヘッドで相対L2が0.02以下、コサイン類似度が0.999以上、取得可能な確率L1が0.02以下なら照合通過です。"
           "標準2方式と対象の照合に通り、K/V変換差がゼロ、同一スレッドで速度比1.10倍以上かつ9勝以上なら追加検証候補（LAB_CANDIDATE）です。"
           "合成データは候補選定に使いません。", "",
           "## 層別の中央値（ms）", "",
           "|層|可視キー|スレッド|ggml|flash|reshape|dense4|", "|---:|---:|---:|---:|---:|---:|---:|"]
    for l, layer in summary["layers"].items():
        for t, times in layer["median_ms"].items():
            md.append(f"|{l}|{layer['n']}|{t}|" + "|".join(f"{times[m]:.3f}" for m in METHODS) + "|")
    return "\n".join(md) + "\n", "\n".join(console)


def create(out: Path, synthetic: bool):
    summary = summarize(*read(out / "bench.csv", synthetic), synthetic)
    md, console = render(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(console)
    return summary
