#!/usr/bin/env bash
# Run from the patched archive. The driver-linked executable is never run here.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
here=$(cd "$(dirname "$0")" && pwd)
src=$1/src
shift
cuda=/usr/local/cuda-13.0
build=build-private
dir=ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir
obj=$build/$dir/datum/datum-gt.cu.o
(cd "$build"; make -f "$dir"/build.make -j2 "$dir"/{datum/datum-gt.cu,ggml-cuda.cu}.o)
for unit in df_common df_ref; do
    cc -std=c17 -O2 -ffp-contract=off -ffunction-sections -fdata-sections -c "$src/$unit.c" -o "$build/$unit.o"
done
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -Iggml/include -I"$src"
       -Iggml/src/ggml-cuda/datum "$here"/gt-check.cpp "$build"/{df_common,df_ref}.o
       -Wl,--gc-sections "$build"/ggml/src/libggml-base.a -static-libstdc++ -static-libgcc)
c++ "${flags[@]}" -o "$build"/bin/gt-check-host
"$build"/bin/gt-check-host "$@"
c++ "${flags[@]}" -DTEST_DEVICE -isystem "$cuda/include" "$obj" -L"$cuda/lib64" \
    -lcudart_static -lrt -ldl -pthread -o "$build"/bin/gt-check-device
mkdir -p "$build"/stage
cp "$build"/bin/gt-check-device "$build"/stage/
(cd "$build"/stage; sha256sum gt-check-device >SHA256SUMS)
"$cuda"/bin/cuobjdump -lelf "$build"/stage/gt-check-device
echo "Device binary compiled only"
for arch in 89 120a; do
    ptx=$build/gt-$arch.ptx
    "$cuda"/bin/nvcc -std=c++17 -Iggml/include -arch="compute_$arch" -O3 --ftz=false --prec-div=true --fmad=false \
        -ptx ggml/src/ggml-cuda/datum/datum-gt.cu -o "$ptx"
    grep -qF div.rn.f32 "$ptx"
    grep -qF fma.rn.f32 "$ptx"
    grep -qF shfl.sync.down.b32 "$ptx"
    if grep -qF .ftz "$ptx"; then echo "FTZ in $ptx" >&2; exit 1; fi
    echo "compute_$arch PTX has rounded division, explicit FMA and warp reduction, no FTZ"
done
