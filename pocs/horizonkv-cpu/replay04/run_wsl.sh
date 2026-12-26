#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# The launcher passes literal arguments via wsl.exe --exec /bin/bash.
set -euo pipefail
export PATH=/usr/bin:/bin
export LC_ALL=C
umask 077
fail() { printf 'HKV04:%s\n' "$1" >&2; exit "$2"; }
[[ $# == 4 ]] || fail ARGUMENTS 20
mode=$1
output=$2
input=$3
digest=$4
cd -- "$(dirname -- "$0")"
[[ "$output" == /* && -d "$output" ]] || fail OUTPUT 21
[[ "$digest" =~ ^[0-9a-f]{64}$ ]] || fail DIGEST 22
[[ $(uname -m) == x86_64 ]] || fail ARCH 23
for flag in avx2 fma; do
    grep -qm1 -E "^flags[[:space:]]*:.*[[:space:]]${flag}([[:space:]]|$)" /proc/cpuinfo || fail CPU 24
done
stop_check() {
    [[ ! -e "$output/replay.stop" ]] || fail STOP 25
    local free_kib
    free_kib=$(awk '/^MemAvailable:/{print $2;exit}' /proc/meminfo)
    [[ "$free_kib" =~ ^[0-9]+$ ]] && (( free_kib >= 1048576 )) || fail LOW_RAM 26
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
# Executing from /tmp also works when the Windows drive is mounted noexec.
tmp=$(mktemp -d /tmp/hkv04.XXXXXXXXXX)
child=''
cleanup() {
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null || true
        sleep .1
        kill -KILL "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    rm -f -- "$tmp/bench"
    rmdir -- "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
cp -- ./bench-linux-x64 "$tmp/bench"
chmod 700 "$tmp/bench"
actual=$(sha256sum -- "$tmp/bench")
[[ "${actual%% *}" == "$digest" ]] || fail DIGEST 22
stop_check
printf 'HKV04:READY %s\n' "$(uname -srmo)" >&2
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
(( rc == 0 )) || fail BENCH 29
printf 'HKV04:DONE\n' >&2
