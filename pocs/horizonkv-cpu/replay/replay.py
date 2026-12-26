# SPDX-License-Identifier: MIT
"""Model-free AVX2 replay in the already configured WSL. No Docker changes."""
from __future__ import annotations
import csv, json, math, os, subprocess, time, zipfile, statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LAYERS={0,1,3,24,25,51}

def wsl_path(p):
    p=Path(p).resolve()
    if len(p.drive)!=2 or p.drive[1]!=":":
        raise ValueError("通常のWindowsローカルドライブのフォルダで実行してください。")
    return "/mnt/"+p.drive[0].lower()+"/"+"/".join(p.parts[1:])

def summarize(path,synthetic=False):
    with path.open(encoding="utf-8") as f:rows=list(csv.DictReader(f))
    expected={0,1} if synthetic else LAYERS
    if len(rows)!=len(expected)*32 or {(int(r["layer"]),int(r["head"])) for r in rows}!={(l,h) for l in expected for h in range(32)}:
        raise ValueError("incomplete or duplicate replay rows")
    for r in rows:
        for k,v in r.items():
            if not math.isfinite(float(v)):raise ValueError(f"nonfinite replay {k}")
    def sm(g,key):return sum(float(r[key]) for r in g)
    def mn(g,key):return min(float(r[key]) for r in g)
    def mx(g,key):return max(float(r[key]) for r in g)
    def group(g):
        dense=sm(g,"dense_ms");sp=sm(g,"filter_ms");guard=sm(g,"guarded_ms")
        accepted=[r for r in g if int(r["guard_fallback"])==0]
        ref_ok=sum(int(r["reference_ok"]) for r in g);guard_ok=sum(int(r["guard_ok"]) for r in g)
        # All heads must be valid before considering a speedup; accepted candidate quality
        # evaluated against the actual graph output. Index build is separately accounted.
        full=ref_ok==guard_ok==len(g)
        return dict(heads=len(g),reference_ok=ref_ok,guard_ok=guard_ok,guard_accepted=len(accepted),
                    candidate_kept_median=statistics.median(float(r["candidate_kept"])/float(r["keys"]) for r in g),
                    candidate_min_mass=mn(g,"candidate_mass"),accepted_min_mass=mn(accepted,"guard_mass") if accepted else None,
                    accepted_max_rel_l2=mx(accepted,"guard_rel_l2") if accepted else None,
                    dense_ms=dense,filter_ms=sp,guard_ms=guard,
                    filter_speedup=dense/sp if sp else None,guard_speedup=dense/guard if guard else None,
                    max_reference_prob_l1=mx(g,"reference_prob_l1"),max_reference_rel_l2=mx(g,"reference_rel_l2"),
                    gate="LAB_CANDIDATE" if full and accepted and guard>0 and dense/guard>=1.1 and not synthetic else
                         ("REF_MISMATCH" if ref_ok!=len(g) else "NO_PASS"))
    by={}
    for l in sorted(expected):
        g=[r for r in rows if int(r["layer"])==l];by[str(l)]=group(g)
        by[str(l)].update(keys=int(g[0]["keys"]),ordered=bool(int(g[0]["ordered"])),index_ms=float(g[0]["index_ms"]),index_bytes=int(g[0]["index_bytes"]))
    result=group(rows);result.update(layers=by,index_ms=sum(x["index_ms"] for x in by.values()),
                                    index_bytes=sum(x["index_bytes"] for x in by.values()),synthetic=synthetic,
                                    note="packed F32 dense vs int7 filter, 1 thread, replay only; timings sum per-head medians, excludes index build")
    return result

def print_summary(d):
    print("層 / 表示キー / 正解照合 / 安全採用 / 安全速度比 / 最小質量 / 判定")
    for k,v in d["layers"].items():
        mass=v["accepted_min_mass"]
        print(f"{k:>2} / {v['keys']:>4} / {v['reference_ok']}/{v['heads']} / {v['guard_accepted']}/{v['heads']} / "
              f"{v['guard_speedup']:.3f}x / {mass if mass is not None else '-'} / {v['gate']}")
    print(f"全体: 正解照合 {d['reference_ok']}/{d['heads']} 安全採用 {d['guard_accepted']}/{d['heads']} "
          f"安全速度比 {d['guard_speedup']:.3f}x / 索引作成 {d['index_ms']:.2f}ms / {d['gate']}")
    print("モデルのtok/sではありません。安全判定は質量の下界＋実測誤差。索引作成時間は速度比に含みません。")

def run(out,free_ram,floor,synthetic=False):
    out=Path(out)
    if not synthetic:
        meta=json.loads((out/"observation.json").read_text(encoding="utf-8"))
        if meta.get("status")!="COMPLETE" or not meta.get("replay_capture",{}).get("complete"):
            raise ValueError("完全なQKV観測が必要です")
    if free_ram()[0]<floor:raise MemoryError("空き4GiB未満")
    stop=out/"replay.stop";stop.unlink(missing_ok=True)
    for name in ("replay_summary.json","replay_status.json"):(out/name).unlink(missing_ok=True)
    # The path will be passed as a literal argument, no shell interpolation.
    command=["wsl.exe","-d","Ubuntu-24.04","--exec","bash",wsl_path(ROOT/"run_wsl.sh"),
             "synthetic" if synthetic else "replay",wsl_path(out)]
    status="ERROR";reason="";start=time.perf_counter();minimum=free_ram()[0];p=None
    try:
        with (out/"replay.csv").open("wb") as csvf,(out/"replay_environment.txt").open("wb") as log:
            print("WSL CPU 1スレッド。モデルは停止済み。AVX2候補選択を測定…",flush=True)
            p=subprocess.Popen(command,stdout=csvf,stderr=log)
            while p.poll() is None:
                available=free_ram()[0];minimum=min(minimum,available)
                if available<floor:
                    stop.touch();status="STOP";reason="Windows RAM安全停止";break
                if time.perf_counter()-start>200:
                    stop.touch();status="STOP";reason="timeout";break
                time.sleep(.05)
            if status=="STOP":
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
            else:
                code=p.wait(timeout=5)
                if code!=0:raise RuntimeError(f"WSL replay failed ({code}); replay_environment.txt")
                data=summarize(out/"replay.csv",synthetic)
                (out/"replay_summary.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
                print_summary(data);status="COMPLETE"
    except KeyboardInterrupt:
        stop.touch();status="STOP";reason="ユーザー中断"
    except Exception as e:reason=f"{type(e).__name__}: {e}"
    finally:
        if p is not None and p.poll() is None:
            stop.touch()
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
        (out/"replay_status.json").write_text(json.dumps(dict(status=status,reason=reason,
              minimum_host_free_gib=round(minimum/1024**3,3),seconds=round(time.perf_counter()-start,3),
              synthetic=synthetic),ensure_ascii=False,indent=2),encoding="utf-8")
    print("Replay",status,reason)
    return status
