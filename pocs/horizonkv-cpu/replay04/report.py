# SPDX-License-Identifier: MIT
"""Validate a complete replay before writing aggregate statistics or sharing data."""
from __future__ import annotations
import csv
import json
import math
import statistics
from pathlib import Path

METHODS=("dense03","guard03","dense1","dense4","strict4","adaptive4")
DENSE=("dense03","dense1","dense4")
PHASES=("scan_ms","rank_ms","screen_ms","redo_ms","qk_ms","softmax_ms","select_ms","values_ms")
TIMES=tuple("r%d_ms"%i for i in range(12))
HEADER=("layer","keys","d","dv","ordered","method","head","kept","full_v_fallback","mass",
        "prob_l1","rel_l2","cosine","quality","index_ms","index_bytes")+PHASES+TIMES
INTS={"layer","keys","d","dv","ordered","head","kept","full_v_fallback","quality","index_bytes"}
REAL=(0,1,3,24,25,51)
SYNTH=(0,1)

def need(ok,msg):
    if not ok: raise ValueError("計測データを確認してください。"+msg)

def read(path,synthetic):
    layers=SYNTH if synthetic else REAL
    records={}
    with path.open(encoding="ascii",newline="") as f:
        raw=csv.DictReader(f,strict=True)
        need(tuple(raw.fieldnames or ())==HEADER,"CSV列が一致しません")
        for row in raw:
            need(None not in row and None not in row.values(),"列数異常")
            m=row["method"]
            a={k:(int(v) if k in INTS else float(v)) for k,v in row.items() if k!="method"}
            layer,h=a["layer"],a["head"]
            need(m in METHODS and layer in layers and 0<=h<32,"層・方式・ヘッドが不正")
            need((layer,m,h) not in records,"重複行")
            need(all(math.isfinite(v) for v in a.values()),"非有限の値")
            need(all(a[k]>=0 for k in a if k!="cosine") and all(a[k]>0 for k in TIMES),"計測値が範囲外")
            need(1<=a["kept"]<=a["keys"]<=4096 and 32<=a["d"]<=512 and a["d"]%32==0 and 1<=a["dv"]<=512,"形状異常")
            need(all(a[k] in (0,1) for k in ("ordered","quality","full_v_fallback")),"判定値異常")
            need(a["mass"]<=1.000001 and abs(a["cosine"])<=1.000001,"誤差値異常")
            if m in DENSE:
                need(a["kept"]==a["keys"] and not a["full_v_fallback"],"全計算の行数異常")
            else:
                need(bool(a["full_v_fallback"])==(a["kept"]==a["keys"]),"復帰判定の不整合")
            if a["kept"]==a["keys"]:need(abs(a["mass"]-1)<1e-6,"全行の重みが1ではありません")
            ok=(a["prob_l1"]<=.02 and a["rel_l2"]<=(.02 if m in DENSE else .05) and a["cosine"]>=.999 and a["mass"]>=.98-1e-6)
            a["ok"]=bool(a["quality"] and ok)
            records[layer,m,h]=a
    need(len(records)==len(layers)*32*len(METHODS),"未完了")
    for l in layers:
        for m in METHODS:
            for h in range(32):
                a=records[l,m,h]
                need(all(a[k]==records[l,"dense03",0][k] for k in ("keys","d","dv","ordered")),"方式間の形状差")
                need(all(a[k]==records[l,m,0][k] for k in TIMES+PHASES+("index_ms","index_bytes")),"層時間に不一致")
    return records,layers

def aggregate(records,layers,synthetic):
    data={}
    for m in METHODS:
        rows=[records[l,m,h] for l in layers for h in range(32)]
        times=[sum(records[l,m,0][k] for l in layers) for k in TIMES]
        # Timings on a row are whole layers. Count a layer only once.
        phases={k:sum(records[l,m,0][k] for l in layers) for k in PHASES}
        bad=[f"{l}/{h}" for l in layers for h in range(32) if not records[l,m,h]["ok"]]
        data[m]=dict(ms=statistics.median(times),rounds_ms=times,phases_ms=phases,
                     index_ms=sum(records[l,m,0]["index_ms"] for l in layers),
                     index_bytes=sum(records[l,m,0]["index_bytes"] for l in layers),
                     heads=len(rows),reduced=sum(r["kept"]<r["keys"] for r in rows),
                     full_v_fallback=sum(r["full_v_fallback"] for r in rows),
                     value_row_ratio=sum(r["kept"] for r in rows)/sum(r["keys"] for r in rows),
                     min_mass=min(r["mass"] for r in rows),max_rel_l2=max(r["rel_l2"] for r in rows),
                     min_cosine=min(r["cosine"] for r in rows),max_prob_l1=max(r["prob_l1"] for r in rows),
                     quality_passed=len(rows)-len(bad),failed_layer_head=bad)
    valid=[m for m in DENSE if data[m]["quality_passed"]==data[m]["heads"]]
    best=min(valid,key=lambda m:data[m]["ms"]) if valid else None
    # Dense comparisons have fixed controls. V pruning competes with the fastest
    # valid dense method, not only with the convenient older baseline.
    for m,a in data.items():
        ctrl={"dense03":"dense03","guard03":"dense03","dense1":"dense03","dense4":"dense1"}.get(m,best)
        a["control"]=ctrl
        a["vs_03"]=data["dense03"]["ms"]/a["ms"]
        a["vs_best_dense"]=data[best]["ms"]/a["ms"] if best else None
        a["speedup"]=data[ctrl]["ms"]/a["ms"] if ctrl else None
        a["wins"]=sum(t<u for t,u in zip(a["rounds_ms"],data[ctrl]["rounds_ms"])) if ctrl else None
        a["with_index_vs_03"]=data["dense03"]["ms"]/(a["ms"]+a["index_ms"])
        if synthetic:
            a["gate"]="SYNTHETIC"
        elif "dense03" not in valid or ctrl not in valid or (m in ("strict4","adaptive4") and "dense4" not in valid):
            a["gate"]="REF_MISMATCH"
        elif a["quality_passed"]!=a["heads"]:
            a["gate"]="QUALITY"
        elif m=="dense03":
            a["gate"]="CONTROL"
        elif m=="guard03":
            a["gate"]="LEGACY"
        elif m in ("strict4","adaptive4") and not a["reduced"]:
            a["gate"]="NO_REDUCTION"
        elif a["speedup"]>=1.10 and a["wins"]>=9:
            a["gate"]="LAB_CANDIDATE"
        else:
            a["gate"]="NO_PASS"
    return {"best_valid_dense":best,"methods":data}

def render(s):
    data=s["overall"]["methods"]
    text=["# HorizonKV CPU 0.4  単一クエリの再計測","",
          ("合成テスト（開発用）" if s["synthetic"] else "v0.3の保存済み6層")+
          "。WSL・AVX2・1スレッド。層ごとに全32ヘッドを測定し、各回の層合計の中央値を使用。","",
          "|方式|時間 ms|比較対象|速度比|勝数/12|誤差基準内|V削減ヘッド|最小保持率|最大相対L2|判定|",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for m,a in data.items():
        ratio=f"{a['speedup']:.3f}×" if a["speedup"] is not None else "—"
        wins=a["wins"] if m!="dense03" and a["wins"] is not None else "—"
        text.append(f"|{m}|{a['ms']:.3f}|{a['control'] or '—'}|{ratio}|{wins}|{a['quality_passed']}/{a['heads']}|{a['reduced']}|{a['min_mass']:.6f}|{a['max_rel_l2']:.6f}|{a['gate']}|")
    old=data["guard03"];p=old["phases_ms"]
    text+=["",f"全計算で最速の照合通過方式は {s['overall']['best_valid_dense'] or 'なし'}。"
           f"旧方式の索引作成は {old['index_ms']:.3f} ms、1クエリに全額加算した場合の旧全計算比は {old['with_index_vs_03']:.3f}×。",
           "", "## 工程別の参考時間（別計測、各5回平均）","",
           f"旧方式は整数走査 {p['scan_ms']:.3f} ms、順位選択 {p['rank_ms']:.3f} ms、"
           f"選択後の再計算と保持率判定 {p['screen_ms']:.3f} ms、全計算への復帰 {p['redo_ms']:.3f} ms、"
           f"採用後のV集計等 {p['values_ms']:.3f} ms。","",
           "|方式|QK ms|softmax ms|V選択 ms|V集計 ms|残したVの行数比|","|---|---:|---:|---:|---:|---:|"]
    for m in METHODS[2:]:
        a=data[m];p=a["phases_ms"]
        text.append(f"|{m}|{p['qk_ms']:.3f}|{p['softmax_ms']:.3f}|{p['select_ms']:.3f}|{p['values_ms']:.3f}|{a['value_row_ratio']:.2%}|")
    text+=["","## 層別の時間（ms）","","|層|キー数|"+"|".join(METHODS)+"|","|---|---:|"+"---:|"*len(METHODS)]
    for k,v in s["layers"].items():
        text.append(f"|{k}|{v['keys']}|"+"|".join(f"{v['methods'][m]['ms']:.3f}" for m in METHODS)+"|")
    text+=["","速度比は比較対象の時間÷当該方式の時間。旧方式の索引作成時間は表の外に分離。"
           "全計算の再現誤差と近似方式の出力誤差を別に確認。全件で誤差基準を満たし、対照比1.10倍以上かつ12回中9回以上高速なら追加検証候補。"
           "計測対象は展開済みFP32のAttention演算。モデル全体の速度、連続生成、メールの正解率を示すものではありません。"]
    return "\n".join(text)+"\n"

def create(out:Path,synthetic:bool):
    rows,layers=read(out/"bench.csv",synthetic)
    s=dict(version="0.4",synthetic=synthetic,overall=aggregate(rows,layers,synthetic),
           layers={str(l):dict(keys=rows[l,"dense03",0]["keys"],**aggregate(rows,[l],synthetic)) for l in layers})
    (out/"summary.json").write_text(json.dumps(s,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    (out/"summary.md").write_text(render(s),encoding="utf-8")
    print("合成テスト" if synthetic else "保存済み実QKV", " / 層合計の中央値 / 1スレッド・12回")
    print("方式          ms   対照       速度比   誤差基準内    V削減   判定")
    for m,a in s["overall"]["methods"].items():
        ratio=f"{a['speedup']:.3f}x" if a["speedup"] is not None else "-"
        print(f"{m:<10} {a['ms']:7.3f}  {a['control'] or '-':<9} {ratio:>7}   {a['quality_passed']:3}/{a['heads']:<3}   {a['reduced']:3}    {a['gate']}")
    print("全計算で最速の照合通過方式",s["overall"]["best_valid_dense"] or "なし")
    print("旧方式の索引作成（表の外） %.3f ms / 全計算への復帰（別測定） %.3f ms"%(
        s["overall"]["methods"]["guard03"]["index_ms"],s["overall"]["methods"]["guard03"]["phases_ms"]["redo_ms"]))
    print("Attention単体の時間です。モデル全体のtok/sは測定していません。")
    return s
