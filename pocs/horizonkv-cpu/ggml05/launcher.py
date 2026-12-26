# SPDX-License-Identifier: MIT
"""K16 experiment 0.5. Only read the six existing, local 0.3 snapshots."""
from __future__ import annotations

import csv
import ctypes
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import time
import zipfile

ROOT = Path(__file__).resolve().parent
OLD_KIT = "SaTelly_K16_HorizonKV_CPU_PoC_v0_3"
DISTRO = "Ubuntu-24.04"
LAYERS = (0, 1, 3, 24, 25, 51)
GIB = 1024**3
FLOOR = 4 * GIB
HEADER = struct.Struct("<8s7If")
MISSING = "v0.3で取得した6層分の local_replay と同じ測定の observation.json が必要です。"
WSL_HINT = "WSL2の Ubuntu-24.04 と /mnt/c 等の自動マウントを確認してください。"
ERRORS = {
    20: "WSL引数を確認してください。",
    21: "Windowsの出力先がWSLから見えません。",
    22: "WSL実行ファイルのSHA-256が一致しません。",
    23: "x86_64 Linuxが必要です。",
    24: "WSL側がAVX2・FMA・F16Cのいずれかに対応していません。",
    25: "中断要求を受けました。",
    26: "WSLの空きが1 GiB未満、または取得できません。",
    27: "v0.3の入力ファイルがWSLから見えません。",
    28: "WSL計測が制限時間を超えました。",
    29: "ggmlベンチマークが異常終了しました。",
    30: "WSLプロセスで利用可能なCPU数を取得できません。"
}


class Memory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in ("total", "available", "page", "page_free",
                                              "virtual", "virtual_free", "extended")]


def free_ram():
    m = Memory()
    m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError("Windowsの空きメモリを取得できません。")
    return m.available


def wsl_path(path):
    p = Path(path).resolve()
    if not re.fullmatch("[a-zA-Z]:", p.drive):
        raise ValueError("ローカルのWindowsドライブを選択してください。")
    return "/mnt/" + p.drive[0].lower() + "/" + "/".join(p.parts[1:])


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def binary_digest():
    binary = ROOT / "bench-linux-x64"
    checksum = ROOT / "bench-linux-x64.sha256"
    if not binary.is_file() or not checksum.is_file():
        raise FileNotFoundError("実行ファイルまたはSHA-256一覧がありません。ZIP全体を展開してください。")
    fields = checksum.read_text(encoding="ascii").split()
    if not fields or not re.fullmatch("[0-9a-f]{64}", fields[0]) or sha256(binary) != fields[0]:
        raise ValueError(ERRORS[22])
    return fields[0]


def layers(folder):
    return [folder / f"layer-{layer:02d}.hkv" for layer in LAYERS]


def inspect_capture(folder):
    """Validate 0.3 completion, six headers, case, layout and exact byte counts."""
    meta = folder.parent / "observation.json"
    if not meta.is_file() or meta.stat().st_size > 2 * 1024**2:
        raise ValueError(MISSING)
    data = json.loads(meta.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(MISSING)
    rc = data.get("replay_capture")
    case = data.get("target_case")
    if (data.get("status") != "COMPLETE" or not isinstance(rc, dict)
            or rc.get("complete") is not True or rc.get("errors")
            or case not in ("A2000", "B4000") or data.get("target_tokens") != int(case[1:])):
        raise ValueError(MISSING)
    for expected, path in zip(LAYERS, layers(folder)):
        if not path.is_file():
            raise ValueError(MISSING)
        with path.open("rb") as f:
            header = f.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError("v0.3のQKVファイルが途中で切れています。")
        magic, layer, n, d, dv, hq, hk, ordered, scale = HEADER.unpack(header)
        if (magic != b"HKV030\0\0" or layer != expected or not 1 <= n <= int(case[1:])
                or not 32 <= d <= 512 or d % 32 or not 1 <= dv <= 512 or (hq, hk) != (32, 2)
                or ordered not in (0, 1) or (case == "A2000" and (n, ordered) != (2000, 1))
                or not math.isfinite(scale) or abs(scale - 1 / math.sqrt(d)) > 1e-6):
            raise ValueError("v0.3のQKVヘッダーが不正です。")
        size = HEADER.size + 4 * (hq * d + hk * n * (d + dv) + hq * (n + dv))
        if path.stat().st_size != size:
            raise ValueError("v0.3のQKVファイルサイズが不正です。")
    return case


def fingerprint(folder):
    """Stable aggregate in canonical layer order. No names or raw data in the ZIP."""
    h = hashlib.sha256()
    for path in layers(folder):
        h.update(bytes.fromhex(sha256(path)))
    return h.hexdigest()


def candidates(base):
    """Only inspect dated runs and known layouts, never scan the whole drive."""
    if base.name == "local_replay":
        yield base
        return
    if (base / "local_replay").is_dir():
        yield base / "local_replay"
        return
    results = base if base.name == "results" else base / "results"
    if results.is_dir():
        for run in results.iterdir():
            if re.fullmatch(r"\d{8}-\d{6}-\d{6}", run.name) and run.is_dir():
                yield run / "local_replay"
    if (base / OLD_KIT / "results").is_dir():
        yield from candidates(base / OLD_KIT / "results")


def discover():
    roots = [Path.home() / "Downloads", ROOT.parent, ROOT.parent.parent]
    for root in dict.fromkeys(roots):
        if not root.is_dir():
            continue
        try:
            for kit in root.glob(OLD_KIT + "*"):
                if kit.is_dir():
                    yield from candidates(kit)
        except OSError:
            continue


def choose(options, initial=True):
    for path in sorted(set(options), key=lambda p: (p.parent.name, str(p)), reverse=True):
        try:
            case = inspect_capture(path)
        except (OSError, ValueError):
            continue
        if not initial or case == "A2000":
            return path
    return None


def prompt_capture(auto):
    path = choose(discover()) if auto else None
    if path is None:
        if auto:
            print("v0.3の完了したA2000を自動検出できませんでした。")
        raw = input("v0.3の測定フォルダまたは local_replay のパス（空欄で戻る）> ").strip()
        if not raw:
            return None
        if raw[0] in ("'", '"') and raw[-1] == raw[0]:
            raw = raw[1:-1]
        path = choose(candidates(Path(raw).expanduser().resolve()), initial=auto)
        if path is None:
            raise ValueError(MISSING + (" 自動選択ではA2000のみ対応します。" if auto else ""))
    print("読取専用", path, inspect_capture(path))
    return path


def command(mode, out, folder, digest):
    # Resolve the system executable, never search the input directory or PATH.
    system = Path(os.environ["SystemRoot"]) / "System32" / "wsl.exe"
    if not system.is_file():
        raise FileNotFoundError(WSL_HINT)
    return [str(system), "-d", DISTRO, "--exec", "/bin/bash", wsl_path(ROOT / "run_wsl.sh"),
            mode, wsl_path(out), wsl_path(folder) if folder else "-", digest]


def stop_child(child, marker):
    if child is None or child.poll() is not None:
        return
    try:
        # Ask the Linux wrapper to stop only its own benchmark and remove its
        # private executable. Never send a distribution-wide shutdown command.
        marker.touch()
        child.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired, KeyboardInterrupt):
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def read_markers(log, status):
    # Only whitelisted numeric fields are copied from local stderr to status.
    if not log.is_file():
        return False
    done = False
    with log.open("rb") as f:
        for raw in f:
            line = raw.strip()
            if not line.startswith(b"HKV05:"):
                continue
            cpu = re.fullmatch(rb"HKV05:CPU ([1-9][0-9]{0,5}) ([1-6])", line)
            mem = re.fullmatch(rb"HKV05:MIN_KIB ([0-9]{1,18})", line)
            rc = re.fullmatch(rb"HKV05:BENCH_RC ([0-9]{1,3})", line)
            if cpu:
                count, limit = map(int, cpu.groups())
                if limit == min(count, 6):
                    status.update(wsl_available_cpus=count, thread_cap=limit)
            elif mem:
                status["minimum_wsl_available_gib"] = round(int(mem[1]) / (1024**2), 4)
            elif rc:
                status["benchmark_exit_code"] = int(rc[1])
            elif line == b"HKV05:DONE":
                done = True
    return done


def explain_failure(rc, status):
    if rc == 29:
        code = status.get("benchmark_exit_code")
        if code == 134:
            return "ggml計測プログラムが中断されました（SIGABRT）。計測結果は無効です。"
        if code == 132:
            return "CPUが未対応の命令で停止しました（SIGILL）。"
        if code == 139:
            return "計測プログラムでメモリアクセス違反が発生しました（SIGSEGV）。"
        if code is not None:
            return f"ggml計測プログラムが終了コード{code}を返しました。"
    return ERRORS.get(rc, WSL_HINT)


def validate_csv(path):
    # Reject WSL diagnostics, paths and arbitrary text before inclusion in a share file.
    if not 0 < path.stat().st_size <= 16 * 1024**2:
        raise ValueError("CSVサイズ異常")
    with path.open(encoding="ascii", newline="") as f:
        rows = csv.reader(f, strict=True)
        fields = next(rows, [])
        if not fields or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item) for item in fields):
            raise ValueError("CSVヘッダー異常")
        count = 0
        threads = set()
        column = fields.index("threads") if "threads" in fields else None
        for row in rows:
            if len(row) != len(fields):
                raise ValueError("CSV列数異常")
            if column is not None:
                if not re.fullmatch("[1-6]", row[column]):
                    raise ValueError("スレッド数が不正です。")
                threads.add(int(row[column]))
            for item in row:
                if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]*", item):
                    continue
                if not re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", item) or not math.isfinite(float(item)):
                    raise ValueError("CSVの値が不正です。")
            count += 1
        if count == 0:
            raise ValueError("CSVが空です。")
        return sorted(threads)


def archive(out, status):
    (out / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    names = ["status.json"]
    if status["status"] == "COMPLETE" and status["mode"] != "selftest":
        names.extend(["bench.csv", "summary.json", "summary.md"])
    dest = out / "HKV_05_share.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(out / name, name)
    return dest


def measure(mode, folder=None):
    out = ROOT / "results" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    status = {"version": "0.5", "mode": mode, "status": "ERROR", "reason": "preflight",
              "distro": DISTRO, "minimum_host_free_gib": None, "ggml": "b13604"}
    marker = out / "replay.stop"
    log = out / "local-stderr.txt"
    child = None

    def check():
        available = free_ram()
        rounded = round(available / GIB, 4)
        prev = status["minimum_host_free_gib"]
        status["minimum_host_free_gib"] = rounded if prev is None else min(rounded, prev)
        if available < FLOOR:
            raise MemoryError

    try:
        check()
        digest = binary_digest()
        status["binary_sha256"] = digest
        if mode == "replay":
            status["case"] = inspect_capture(folder)
            status["input_sha256"] = fingerprint(folder)
        cmd = command(mode, out, folder, digest)
        print(f"WSL {DISTRO} / ggml b13604 / AVX2・FMA・F16C / 最大6スレッド", flush=True)
        print("Windows空き4 GiB・Linux空き1 GiB未満で停止。中断はCtrl+C。", flush=True)
        dest = out / ("local-selftest.txt" if mode == "selftest" else "bench.csv")
        status["reason"] = "launch"
        with log.open("wb") as err, dest.open("wb") as result:
            check()
            child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=result, stderr=err)
            status["reason"] = "runtime"
            while child.poll() is None:
                check()
                if time.monotonic() - start > 330:
                    raise TimeoutError
                time.sleep(.05)
            status["exit_code"] = child.wait()
        check()
        rc = status["exit_code"]
        done = read_markers(log, status)
        if rc or not done or "thread_cap" not in status:
            if rc in (25, 26, 28, 130):
                status["status"] = "STOP"
            status["reason"] = "wsl_exit_" + str(rc)
            if mode == "selftest":
                print("自己テストに失敗しました。")
            print(explain_failure(rc, status), "詳細は出力先の local-stderr.txt を確認してください。")
        else:
            if mode == "replay" and fingerprint(folder) != status["input_sha256"]:
                status["reason"] = "input_changed"
                raise ValueError("実行中に入力ファイルが変化しました。")
            if mode == "selftest":
                print(dest.read_text(encoding="utf-8", errors="replace")[:1024].strip())
            else:
                status["reason"] = "validation"
                threads = validate_csv(dest)
                cap = status["thread_cap"]
                if threads != sorted({1, min(4, cap), cap}):
                    raise ValueError("WSLのCPU数から決めたスレッド条件と測定結果が一致しません。")
                status["tested_threads"] = threads
                print("WSLの利用可能な論理CPU数", status["wsl_available_cpus"],
                      "/ 計測スレッド数", "・".join(map(str, threads)))
                import report
                report.create(out, synthetic=(mode == "synthetic"))
                if not all((out / name).is_file() for name in ("summary.json", "summary.md")):
                    raise ValueError("集計結果が不足しています。")
            status.update(status="COMPLETE", reason="ok")
    except (KeyboardInterrupt, MemoryError, TimeoutError) as exc:
        status["status"] = "STOP"
        status["reason"] = {KeyboardInterrupt: "cancelled", MemoryError: "low_host_ram",
                            TimeoutError: "timeout"}.get(type(exc), "stopped")
        print("測定を停止しました。", status["reason"])
    except Exception as exc:
        status["error_type"] = type(exc).__name__
        print("測定エラー", type(exc).__name__, exc)
    finally:
        stop_child(child, marker)
        if status["status"] != "COMPLETE":
            try:
                read_markers(log, status)
            except OSError:
                pass
        status["elapsed_seconds"] = round(time.monotonic() - start, 3)
        dest = archive(out, status)
        print("処理結果", status["status"], "空き最小", status["minimum_host_free_gib"], "GiB")
        if "minimum_wsl_available_gib" in status:
            print("WSL空き最小", status["minimum_wsl_available_gib"], "GiB")
        print("共有用ZIP", dest)
    return out, status


def main():
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise SystemExit("Windows x64のPythonから実行してください。")
    while True:
        print("\nHorizonKV CPU 0.5  |  ggml b13604 / F16・Flash・reshape・dense4  |  オフライン・モデル不要\n"
              "  1  v0.3の最新A2000を自動選択して比較\n"
              "  2  v0.3の測定フォルダを指定して比較\n"
              "  S  合成データで比較（旧結果不要）\n"
              "  T  ggml・AVX2自己テスト（旧結果不要）\n"
              "  0  終了")
        try:
            key = input("番号 [Enter=1] > ").strip().upper() or "1"
            if key == "0":
                return
            if key in ("1", "2"):
                capture = prompt_capture(key == "1")
                if capture:
                    measure("replay", capture)
            elif key in ("S", "T"):
                measure("synthetic" if key == "S" else "selftest")
        except (KeyboardInterrupt, EOFError):
            return
        except Exception as e:
            print("処理を中止しました。", type(e).__name__, e)


if __name__ == "__main__":
    main()
