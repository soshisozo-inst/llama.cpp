#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -mavx2 -mfma -Wall -Wextra -Wpedantic -c bench.cpp -o bench-linux-x64.o
g++ -static bench-linux-x64.o -o bench-linux-x64
./bench-linux-x64 --self-test
sha256sum bench-linux-x64 > bench-linux-x64.sha256
