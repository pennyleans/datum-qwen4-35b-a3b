#!/bin/bash
# The harness links the stock shared library. No engine patch.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
stock=$(realpath "$1")
out=$(realpath "$2")
test "$(git -C "$stock" rev-parse HEAD)" = 18e1bd7e513971330432b4d0f5b217cf5237dbc1
git -C "$stock" diff --exit-code HEAD -- src ggml include common
cd "$stock"
g++ -std=c++17 -O3 -Iinclude -Iggml/include -Ivendor/hash -Isrc "$here/stock-probe.cpp" vendor/hash/sha256/sha256.c \
    -L"$out/bin" -Wl,-rpath,'$ORIGIN' -lllama -lggml -lggml-base -o "$out/bin/stock-probe"
