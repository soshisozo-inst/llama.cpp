#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Arguments arrive as literal strings via wsl.exe --exec /bin/bash.
set -euo pipefail
export PATH=/usr/bin:/bin
export LC_ALL=C
umask 077
fail() { printf 'HKV05:%s\n' "$1" >&2; exit "$2"; }
[[ $# == 4 ]] || fail ARGUMENTS 20
mode=$1
output=$2
input=$3
digest=$4
cd -- "$(dirname -- "$0")"
[[ "$output" == /* && -d "$output" ]] || fail OUTPUT 21
[[ "$digest" =~ ^[0-9a-f]{64}$ ]] || fail DIGEST 22
[[ $(uname -m) == x86_64 ]] || fail ARCH 23
for flag in avx2 fma f16c; do
    grep -qm1 -E "^flags[[:space:]]*:.*[[:space:]]${flag}([[:space:]]|$)" /proc/cpuinfo || fail CPU 24
done

# nproc honors process affinity. Ignore inherited OpenMP caps while counting,
# then apply per-process limits only to this benchmark and its own libraries.
unset OMP_NUM_THREADS OMP_THREAD_LIMIT OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
cpus=$(nproc) || fail NPROC 30
[[ "$cpus" =~ ^[1-9][0-9]{0,5}$ ]] || fail NPROC 30
limit=$((cpus < 6 ? cpus : 6))
export HKV_MAX_THREADS=$limit
export OMP_DYNAMIC=FALSE OMP_NUM_THREADS=$limit OMP_THREAD_LIMIT=$limit
export OMP_MAX_ACTIVE_LEVELS=1 OMP_PROC_BIND=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
printf 'HKV05:CPU %d %d\n' "$cpus" "$limit" >&2
# If ggml deliberately aborts on an unsupported shape, don't leave snapshots
# or outputs in core dumps. No system-wide setting or service is changed.
ulimit -c 0
min_kib=''
stop_check() {
    [[ ! -e "$output/replay.stop" ]] || fail STOP 25
    local field value unit free_kib=''
    while read -r field value unit; do
        if [[ "$field" == 'MemAvailable:' && "$unit" == kB ]]; then
            free_kib=$value
            break
        fi
    done < /proc/meminfo
    [[ "$free_kib" =~ ^[0-9]+$ ]] || fail LOW_RAM 26
    if [[ -z "$min_kib" ]] || (( free_kib < min_kib )); then min_kib=$free_kib; fi
    (( free_kib >= 1048576 )) || fail LOW_RAM 26
}

stop_check
case "$mode" in
    synthetic) args=(--synthetic) ;;
    selftest)  args=(--self-test) ;;
    replay)
        [[ "$input" == /* && -d "$input" ]] || fail INPUT 27
        args=()
        for layer in 00 01 03 24 25 51; do
            file="$input/layer-$layer.hkv"
            [[ -f "$file" ]] || fail INPUT 27
            args+=("$file")
        done ;;
    *) fail ARGUMENTS 20 ;;
esac
# The Windows drive may be mounted noexec. Do not modify the old capture.
tmp=$(mktemp -d /tmp/hkv05.XXXXXXXXXX)
child=''
cleanup() {
    local rc=$?
    trap '' INT TERM HUP
    if [[ -n "$child" ]] && kill -0 "$child" 2>/dev/null; then
        kill -TERM "$child" 2>/dev/null || true
        for ((i=0; i<10; ++i)); do
            kill -0 "$child" 2>/dev/null || break
            sleep .05
        done
        kill -KILL "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    [[ -z "$min_kib" ]] || printf 'HKV05:MIN_KIB %d\n' "$min_kib" >&2
    rm -f -- "$tmp/bench"
    rmdir -- "$tmp"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
cp -- ./bench-linux-x64 "$tmp/bench"
chmod 700 "$tmp/bench"
actual=$(sha256sum -- "$tmp/bench")
[[ "${actual%% *}" == "$digest" ]] || fail DIGEST 22
stop_check
printf 'HKV05:READY %s\n' "$(uname -srmo)" >&2
"$tmp/bench" "${args[@]}" &
child=$!
start=$SECONDS
while kill -0 "$child" 2>/dev/null; do
    stop_check
    (( SECONDS-start <= 300 )) || fail TIMEOUT 28
    sleep .1
done
rc=0
wait "$child" || rc=$?
child=''
if (( rc != 0 )); then
    printf 'HKV05:BENCH_RC %d\n' "$rc" >&2
    fail BENCH 29
fi
stop_check
printf 'HKV05:DONE\n' >&2
