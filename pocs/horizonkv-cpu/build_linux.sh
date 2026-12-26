#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -mavx2 -mfma -Wall -Wextra -Wpedantic -static bench.cpp -o bench-linux-x64
