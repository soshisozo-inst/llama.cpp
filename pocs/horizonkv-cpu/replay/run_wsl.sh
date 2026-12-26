#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode="$1"; out="$2"
[[ -d "$out" ]] || { echo 'output directory missing' >&2; exit 2; }
grep -qm1 -E '^flags[[:space:]]*:.*\bavx2\b' /proc/cpuinfo || { echo 'AVX2 unavailable' >&2; exit 2; }
grep -qm1 -E '^flags[[:space:]]*:.*\bfma\b' /proc/cpuinfo || { echo 'FMA unavailable' >&2; exit 2; }
available(){ awk '/^MemAvailable:/{print $2;exit}' /proc/meminfo; }
avail="$(available)"
[[ "$avail" =~ ^[0-9]+$ ]] && (( avail >= 1048576 )) || { echo 'Linux RAM below 1 GiB' >&2; exit 2; }
tmp="$(mktemp -d)"
child=''
cleanup(){ if [[ -n "$child" ]]; then kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi; rm -f "$tmp/bench"; rmdir "$tmp"; }
trap cleanup EXIT
trap 'exit 130' INT TERM
cp bench-linux-x64 "$tmp/bench"
chmod 700 "$tmp/bench"
echo "# Linux $(uname -srmo); logical CPUs $(nproc); available KiB $avail" >&2
if [[ "$mode" == 'synthetic' ]]; then args=(--synthetic)
elif [[ "$mode" == 'replay' ]]; then
  args=()
  for layer in 00 01 03 24 25 51; do
    file="$out/local_replay/layer-$layer.hkv"
    [[ -f "$file" ]] || { echo "missing layer $layer" >&2; exit 2; }
    args+=("$file")
  done
else echo 'invalid replay mode' >&2; exit 2; fi
"$tmp/bench" "${args[@]}" &
child=$!
start=$SECONDS
while kill -0 "$child" 2>/dev/null; do
  avail="$(available)"
  if [[ -f "$out/replay.stop" ]] || [[ ! "$avail" =~ ^[0-9]+$ ]] || (( avail < 1048576 || SECONDS-start > 180 )); then
    echo 'replay safety stop' >&2
    kill "$child" 2>/dev/null || true
    sleep .1
    kill -9 "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
    child=''
    exit 3
  fi
  sleep .1
done
set +e
wait "$child"; rc=$?
set -e
child=''
exit "$rc"
