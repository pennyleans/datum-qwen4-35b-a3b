#!/bin/bash
set -eu
cd "$(dirname "$0")"
arch=${ARCH:-86}
case $arch in 80|86|89|90|120) ;; *) echo 'ARCH must be 80, 86, 89, 90 or 120' >&2;exit 2;;esac
mkdir -p build
cc -O3 -fno-fast-math -ffp-contract=off -c ../../src/df_trig.c -o build/trig.o
"${NVCC:-/usr/local/cuda/bin/nvcc}" -O3 -std=c++17 -arch=sm_$arch --fmad=false --ftz=false --prec-div=true --prec-sqrt=true -Xcompiler=-ffp-contract=off -lineinfo "${1:-main}.cu" build/trig.o -l:libcrypto.so.3 -o "build/${1:-glimmer}"
