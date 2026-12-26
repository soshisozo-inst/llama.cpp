#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""K16 offline supervisor; never starts/stops WSL, Docker, servers, or installs packages."""
from __future__ import annotations
import argparse, csv, ctypes as C, datetime as dt, hashlib, json, os, re, shutil, subprocess, sys, tempfile, threading, time, zipfile
from pathlib import Path
import observe
import replay
ROOT=Path(__file__).resolve().parent
GIB=1024**3
FLOOR=4*GIB
POLL_SECONDS=.05
MEMORY_LOG_SECONDS=.5
RECOMMENDED={"short":16.5,"medium":17.0,"long":17.0,"parity":16.5,"replay":17.0,"replay_long":17.0}
ARCHIVE="llama-b13604-bin-win-cpu-x64.zip"
ARCHIVE_SHA="93bcd6979ef190fe4b42358e9bb2fdd2f46a9472ca67c5bf060ec00e883bd51c"
MODEL="Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf"
MODEL_SIZE=13354025248
MODEL_SHA="35f3b01dde6e168d973ce8af4b6a7495acd92c4d05eb116af53f991168e71595"

class Memory(C.Structure):
    _fields_=[("dwLength",C.c_uint32),("dwMemoryLoad",C.c_uint32)]+[(n,C.c_uint64) for n in
        ("ullTotalPhys","ullAvailPhys","ullTotalPageFile","ullAvailPageFile","ullTotalVirtual","ullAvailVirtual","ullAvailExtendedVirtual")]

_mem_status=None
def free_ram():
    global _mem_status
    if os.name!="nt":raise RuntimeError("Windowsネイティブの64bit Pythonで実行してください。")
    m=Memory();m.dwLength=C.sizeof(m)
    if _mem_status is None:
        _mem_status=C.WinDLL("kernel32",use_last_error=True).GlobalMemoryStatusEx
        _mem_status.argtypes=[C.POINTER(Memory)];_mem_status.restype=C.c_int
    if not _mem_status(C.byref(m)):raise OSError("GlobalMemoryStatusEx failed")
    return m.ullAvailPhys,m.ullTotalPhys

class ProcessMemory(C.Structure):
    _fields_=[("cb",C.c_uint32),("PageFaultCount",C.c_uint32)]+[(x,C.c_size_t) for x in
        ("PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage",
         "QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage","PrivateUsage")]

class ChildMemory:
    """Optional read-only statistics for the launched child; never used to relax safety."""
    def __init__(self,pid):
        self.handle=None
        try:
            k=C.WinDLL("kernel32",use_last_error=True)
            open_process=k.OpenProcess;open_process.argtypes=[C.c_uint32,C.c_int,C.c_uint32];open_process.restype=C.c_void_p
            self.close_handle=k.CloseHandle;self.close_handle.argtypes=[C.c_void_p];self.close_handle.restype=C.c_int
            self.get_info=C.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
            self.get_info.argtypes=[C.c_void_p,C.POINTER(ProcessMemory),C.c_uint32];self.get_info.restype=C.c_int
            self.handle=open_process(0x1000,False,pid)
        except Exception:
            self.close()
    def sample(self):
        if not self.handle:return None,None
        try:
            m=ProcessMemory();m.cb=C.sizeof(m)
            if self.get_info(self.handle,C.byref(m),m.cb):
                return round(m.WorkingSetSize/GIB,4),round(m.PrivateUsage/GIB,4)
        except Exception:pass
        return None,None
    def close(self):
        if self.handle:
            try:self.close_handle(self.handle)
            finally:self.handle=None

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b=f.read(8*1024**2)
            if not b:break
            h.update(b)
    return h.hexdigest()

def locate(filename,explicit=None):
    if explicit:
        p=Path(explicit).expanduser()
        if p.is_file() and p.name==filename:return p.resolve()
        raise ValueError("指定ファイル名・パスを確認してください: "+filename)
    bases=[Path.home()/"Downloads",ROOT.parent,ROOT.parent.parent]
    kinds=("","runtime")
    local=ROOT/"legacy_roots.json"
    if local.is_file():
        candidates=json.loads(local.read_text(encoding="utf-8"))
        if not isinstance(candidates,list) or any(not isinstance(x,str) or not re.fullmatch(r"[A-Za-z0-9_.-]+",x) or x in (".","..") for x in candidates):
            raise ValueError("legacy_roots.json invalid")
        kinds=tuple(candidates)+kinds
    subs=("downloads","models","extra_models","")
    for base in bases:
        for kind in kinds:
            for folder in (base/kind/kind,base/kind,base):
                for sub in subs:
                    p=folder/sub/filename
                    if p.is_file():return p.resolve()
    s=input(filename+" のフルパス（空欄で中止）> ").strip().strip('"')
    if not s:raise ValueError("既存ファイルが見つかりません。過去キットの取得済みファイルを指定してください。")
    return locate(filename,s)

def verify(p,expected,size=None):
    if not p.is_file() or (size is not None and p.stat().st_size!=size):
        raise ValueError("ファイルがないかサイズ不一致: "+p.name)
    print("SHA-256 照合",p.name,flush=True)
    if digest(p)!=expected:raise ValueError("SHA-256不一致: "+p.name)

def extract_cpu(archive,dest):
    # Only pinned archive from the previous kit is accepted, extraction is private and fresh.
    with zipfile.ZipFile(archive) as z:
        seen=set();total=0
        for info in z.infolist():
            name=info.filename
            parts=Path(name.replace("\\","/")).parts
            if not parts or any(x in (".","..","/") or ":" in x for x in parts) or name.startswith(("/","\\")):
                raise ValueError("unsafe archive path")
            key="/".join(parts).lower()
            if key in seen:raise ValueError("duplicate archive entry")
            seen.add(key);total+=info.file_size
            if total>512*1024**2 or (info.external_attr>>16)&0o170000==0o120000:
                raise ValueError("unsupported archive entry")
            target=dest.joinpath(*parts)
            if not target.resolve().is_relative_to(dest.resolve()):raise ValueError("archive escaped")
            if info.is_dir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as src,target.open("xb") as dst:shutil.copyfileobj(src,dst)
    libs=list(dest.rglob("llama.dll"))
    if len(libs)!=1:raise ValueError("CPU archive does not expose a unique llama.dll")
    folder=libs[0].parent
    for name in ("ggml-base.dll","ggml.dll"):
        if not (folder/name).is_file():raise ValueError("release DLL missing: "+name)
    # Prevent an accidental GPU/Vulkan build from being loaded even before the device check.
    if any(re.search(r"(?:^|[-_])(vulkan|cuda|hip|sycl|metal|opencl|musa|rpc)(?:[-_.]|$)",p.name,re.I)
           for p in folder.glob("ggml*.dll") if "rpc" not in p.name.lower()):
        raise ValueError("GPU backend found in CPU distribution")
    return folder

def zip_result(out,status,minimum,elapsed,exit_code,reason,mode=None):
    receipt=dict(kit_version="0.3",mode=mode,status=status,minimum_free_gib=round(minimum/GIB,3),elapsed_seconds=round(elapsed,3),
                 return_code=exit_code,reason=reason,archive_sha256=ARCHIVE_SHA,model_sha256=MODEL_SHA,
                 note="no hardware changes; diagnostic-only; partial CSV on STOP/ERROR is not a complete result")
    (out/"run.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf-8")
    # Share only derived data; raw engine log (contains local paths) stays local.
    raw=out/"worker.log"
    if raw.exists():
        # bounded last 40 KiB, redact common Windows paths and local home, no prompts/logits dumped
        with raw.open("rb") as f:
            f.seek(max(0,raw.stat().st_size-40000));s=f.read().decode("utf-8",errors="replace")
        s=s.replace(str(Path.home()),"<HOME>").replace(str(ROOT),"<KIT>")
        s=re.sub(r"[A-Za-z]:[\\/][^\r\n\"<>|]*","<LOCAL_PATH>",s)
        (out/"diagnostic_tail.txt").write_text(s,encoding="utf-8")
    dest=out/"HKV_03_share.zip"
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("run.json","observation.json","attention.csv","memory.csv","diagnostic_tail.txt","replay.csv","replay_summary.json","replay_status.json"):
            p=out/name
            if p.is_file():z.write(p,name)
    return dest

def summarize(out):
    p=out/"observation.json"
    if not p.exists():return
    d=json.loads(p.read_text(encoding="utf-8"))
    print("観測:",d.get("status"),"段階",d.get("stage"),"層",d.get("layers"),"head",d.get("heads"),"KV head",d.get("kv_heads"),
          "SWA",d.get("swa_layers"),"window",d.get("swa_window"))
    if d.get("error"):print("診断エラー:",d["error"])
    if d.get("replay_capture"):print("QKV capture:",d["replay_capture"])
    if d.get("attention_complete"):print("Attention観測は完了（logits比較は別判定）")
    for case in d.get("cases",[]):
        if "observation_parity" in case:print(case["case"],"観測あり/なしlogits:",case["observation_parity"])
    for r in d.get("summary",[]):
        print(f"{r['case']} 入力履歴{r['history']} q{r['query']} {r['mask_class']} "
              f"{r['layer_count']}層 {r['head_rows']}行 K98 中央/最大={r['k98_median']}/{r['k98_max']} "
              f"候補適格={r['adaptive_eligible_heads']}/{r['ordered_rows']} "
              f"全head適格層={r['adaptive_eligible_layers']}")

def run(mode,archive_path=None,model_path=None):
    if os.name!="nt" or C.sizeof(C.c_void_p)!=8:raise RuntimeError("Windows x64 Python が必要です")
    archive=locate(ARCHIVE,archive_path);verify(archive,ARCHIVE_SHA)
    model=None
    if mode!="probe":
        model=locate(MODEL,model_path);verify(model,MODEL_SHA,MODEL_SIZE)
    first,total=free_ram()
    print(f"Windows認識 {total/GIB:.2f} GiB / 空き {first/GIB:.2f} GiB / 安全停止4 GiB")
    if first<FLOOR:raise RuntimeError("空き4 GiB未満。開始しません。")
    if mode!="probe" and first<RECOMMENDED[mode]*GIB:
        print(f"開始前の空きが推奨{RECOMMENDED[mode]:.1f}GiB未満です。前回のMuse使用量を考慮すると安全停止の可能性があります。")
        print("不要なアプリを終了すると余裕が増えます。WSL・Dockerはこのキットから変更しません。")
        if input("安全停止条件付きで試行しますか [Y/N、Enter=N] > ").strip().lower()!="y":return
    out=ROOT/"results"/dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True,exist_ok=False)
    minimum=first;start=time.perf_counter();status="ERROR";reason="";code=None
    process=None
    try:
        with tempfile.TemporaryDirectory(prefix="hkv03-runtime-",dir=out) as tmp:
            folder=extract_cpu(archive,Path(tmp))
            # The pinned archive was SHA-256 verified. Nothing is installed globally.
            env=os.environ.copy()
            for key in list(env):
                if key.startswith(("GGML_","LLAMA_ARG_")):env.pop(key,None)
            env["PYTHONUTF8"]="1";env["PYTHONUNBUFFERED"]="1"
            command=[sys.executable,"-u",str(ROOT/"observe.py"),"--mode",mode,"--runtime",str(folder),"--out",str(out)]
            if model:command+=["--model",str(model)]
            cur,_=free_ram();minimum=min(minimum,cur)
            if cur<FLOOR:raise MemoryError("RAM安全停止（起動前）")
            with (out/"worker.log").open("w",encoding="utf-8",errors="replace") as log:
                process=subprocess.Popen(command,cwd=str(folder),env=env,stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1)
                phase=["launch"]
                def consume():
                    for line in process.stdout:
                        log.write(line);log.flush()
                        if line.startswith("HKV_PROGRESS "):
                            msg=line[len("HKV_PROGRESS "):].rstrip()
                            phase[0]=msg;print(msg,flush=True)
                thread=threading.Thread(target=consume,daemon=True);thread.start()
                child_mem=ChildMemory(process.pid)
                try:
                    with (out/"memory.csv").open("w",encoding="utf-8",newline="") as mf:
                        mw=csv.writer(mf);mw.writerow(["elapsed_seconds","windows_available_gib","child_working_set_gib","child_private_gib","phase"])
                        prev_log=-1.0
                        while process.poll() is None:
                            cur,_=free_ram()
                            is_min=cur<minimum
                            minimum=min(minimum,cur)
                            elapsed=time.perf_counter()-start
                            if cur<FLOOR:
                                # Stop first; telemetry must not delay the safety action.
                                status="STOP";reason="RAM安全停止"
                                if process.poll() is None:process.kill()
                                mw.writerow([round(elapsed,3),round(cur/GIB,4),None,None,phase[0]+" / STOP"]);mf.flush()
                                break
                            if elapsed-prev_log>=MEMORY_LOG_SECONDS or is_min:
                                ws,private=child_mem.sample()
                                mw.writerow([round(elapsed,3),round(cur/GIB,4),ws,private,phase[0]]);mf.flush()
                                prev_log=elapsed
                            time.sleep(POLL_SECONDS)
                    code=process.wait(timeout=20)
                    if status!="STOP":
                        result=out/"observation.json"
                        measured=json.loads(result.read_text(encoding="utf-8")).get("status") if result.is_file() else None
                        status=measured if code==0 and measured in ("COMPLETE","PROBE_OK") else "ERROR"
                        if status=="ERROR":reason="worker failed; see diagnostic_tail and observation"
                except KeyboardInterrupt:
                    status="STOP";reason="ユーザー中断"
                    if process.poll() is None:process.kill()
                    code=process.wait(timeout=20)
                finally:
                    child_mem.close()
                    if process.poll() is None:process.kill();code=process.wait(timeout=20)
                    thread.join(timeout=10)
                    if process.stdout:process.stdout.close()
    except BaseException as e:
        if process is not None and process.poll() is None:
            process.kill();code=process.wait(timeout=20)
        status="STOP" if isinstance(e,(KeyboardInterrupt,MemoryError)) else "ERROR"
        reason=f"{type(e).__name__}: {e}"
    finally:
        dest=zip_result(out,status,minimum,time.perf_counter()-start,code,reason,mode)
        try:summarize(out)
        except Exception as e:print("表示エラー:",e)
        print(f"結果 {status} / 空き最小 {minimum/GIB:.2f} GiB / {reason}")
        print("共有用ZIP",dest)
    return out,status

def replay_run(out,synthetic=False):
    replay.run(out,free_ram,FLOOR,synthetic)
    # Update separate share archive after replay. Never include local_replay.
    dest=out/"HKV_03_share.zip"
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("run.json","observation.json","attention.csv","memory.csv","diagnostic_tail.txt",
                     "replay.csv","replay_summary.json","replay_status.json"):
            p=out/name
            if p.is_file():z.write(p,name)
    print("共有用ZIP",dest)

def capture_run(mode,archive,model):
    result=run(mode,archive,model)
    if result is not None:
        out,status=result
        if status=="COMPLETE":replay_run(out)

def latest():
    root=ROOT/"results"
    for out in sorted(root.iterdir(),reverse=True) if root.exists() else []:
        p=out/"observation.json"
        if p.is_file():
            data=json.loads(p.read_text(encoding="utf-8"))
            if data.get("status")=="COMPLETE" and data.get("replay_capture",{}).get("complete"):
                return out
    raise ValueError("完全なQKV観測がありません")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=tuple(observe.PROFILES))
    ap.add_argument("--archive");ap.add_argument("--model");ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:observe.self_test();return
    if a.mode:
        (capture_run if a.mode.startswith("replay") else run)(a.mode,a.archive,a.model);return
    while True:
        print("\nHorizonKV CPU 0.3 | 実QKV / AVX2 CPU replay / オフライン\n"
              "  1  初回: Muse 2,000トークン → 6層QKV → WSL比較\n"
              "  2  長文: Muse 4,000トークン → 6層QKV → WSL比較（先に1）\n"
              "  C  観測あり/なしlogits比較 320（v0.2.1相当）\n"
              "  S  AVX2合成データ比較（WSL / モデル不要）\n"
              "  R  直近の完全QKVを再比較（WSL / モデル不要）\n"
              "  M  現在の空きRAM\n"
              "  P  DLL・CPU・ABI確認だけ\n"
              "  T  自己テスト（モデル不要）\n  0  終了")
        cmd=input("番号 [Enter=1] > ").strip().upper() or "1"
        try:
            if cmd=="0":return
            elif cmd=="T":subprocess.run([sys.executable,"-m","unittest","-v","test_probe","test_capture"],cwd=ROOT,check=True)
            elif cmd=="M":
                free,total=free_ram();print(f"Windows認識 {total/GIB:.2f} GiB / 空き {free/GIB:.2f} GiB")
            elif cmd in ("1","2"):
                capture_run({"1":"replay","2":"replay_long"}[cmd],a.archive,a.model)
            elif cmd in ("C","P"):
                run({"C":"parity","P":"probe"}[cmd],a.archive,a.model)
            elif cmd=="S":
                out=ROOT/"results"/dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                out.mkdir(parents=True,exist_ok=False);replay_run(out,True)
            elif cmd=="R":replay_run(latest())
        except (Exception,KeyboardInterrupt) as e:print("停止:",type(e).__name__,e)
if __name__=="__main__":main()
