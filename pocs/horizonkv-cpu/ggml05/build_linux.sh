#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
cd "$(dirname "$0")"
src=${1:-../../..}
src=$(realpath "$src")
obj=$PWD/.build
mkdir -p "$obj"
ver=eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d
[[ -f "$src/ggml/src/ggml.c" ]] || { echo 'Specify the path to the pinned llama.cpp b13604 source tree.' >&2;exit 2; }
(cd "$src"; sha256sum -c "$OLDPWD/ggml-sources.sha256" --quiet)
sed -e 's/@GGML_VERSION_MAJOR@/1/g' -e 's/@GGML_VERSION_MINOR@/3/g' -e 's/@GGML_VERSION_PATCH@/0/g' -e 's/@GGML_VERSION@/1.3.0/g' -e "s/@GGML_BUILD_COMMIT@/$ver/g" "$src/ggml/src/ggml-version.h.in" >"$obj/ggml-version.h"
opts=(-O3 -DNDEBUG -ffunction-sections -fdata-sections -D_GNU_SOURCE -DGGML_USE_CPU -mavx2 -mfma -mf16c -pthread -I"$src/ggml/include" -I"$src/ggml/src" -I"$src/ggml/src/ggml-cpu" -I"$obj")
files=(ggml.c ggml.cpp ggml-alloc.c ggml-backend.cpp ggml-backend-meta.cpp ggml-opt.cpp ggml-threading.cpp ggml-quants.c gguf.cpp ggml-backend-dl.cpp ggml-backend-reg.cpp)
files+=(ggml-cpu/{ggml-cpu.c,ggml-cpu.cpp,repack.cpp,hbm.cpp,quants.c,traits.cpp,amx/amx.cpp,amx/mmq.cpp,tiled/tiled.cpp,tiled/tiled-kernel.cpp,binary-ops.cpp,unary-ops.cpp,vec.cpp,ops.cpp,arch/x86/quants.c,arch/x86/repack.cpp})
compile() {
  local f=$1 dest="$obj/${1//\//_}.o"
  if [[ "$f" == *.c ]];then
    gcc -std=gnu11 "${opts[@]}" -c "$src/ggml/src/$f" -o "$dest.tmp"
  else
    g++ -std=c++17 "${opts[@]}" -c "$src/ggml/src/$f" -o "$dest.tmp"
  fi
  mv "$dest.tmp" "$dest"
}
objs=()
pids=()
finish_batch() {
    local pid failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    pids=()
    return "$failed"
}
for f in "${files[@]}"; do
    objs+=("$obj/${f//\//_}.o")
    compile "$f" &
    pids+=("$!")
    if (( ${#pids[@]} == 4 ));then finish_batch;fi
done
finish_batch
g++ -std=c++17 -Wall -Wextra "${opts[@]}" -c bench.cpp -o "$obj/main.o"
g++ -r "$obj/main.o" "${objs[@]}" -o bench-linux-x64.o
g++ -static -Wl,--gc-sections bench-linux-x64.o -pthread -lm -ldl -o bench-linux-x64
./bench-linux-x64 --self-test
sha256sum bench-linux-x64 > bench-linux-x64.sha256
