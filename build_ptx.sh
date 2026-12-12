#!/bin/sh
# Compile the device kernels to PTX text with clang's NVPTX backend and check the law on the result.
# The committed ptx/*.ptx files are the artifacts; this script reproduces them (clang 18.1.3 gave the committed bytes).
# usage: [DF_FLAGS="-DNAME ..."] sh build_ptx.sh [OUTDIR]
#   DF_FLAGS=-DDF_ED3 sh build_ptx.sh ptx/e3   gives the modules of the edition 3 draft (df_fwd.ptx and df_fwd80.ptx there are committed)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/ptx}
# An installed CUDA toolkit changes the .version line clang writes; an empty --cuda-path keeps the
# bytes the same on every machine.
nocuda=$(mktemp -d); trap 'rmdir "$nocuda"' EXIT
for k in df_kern df_fwd; do
    # ptx60 gives shfl.sync, the warp shuffle the L-4 tree runs on. The forward kernels use dp4a, the
    # four-way byte dot step of the exact form (L-5), which cards from sm_61 on have.
    arch=sm_52; [ $k = df_fwd ] && arch=sm_61
    clang -x cuda --cuda-device-only --cuda-path="$nocuda" -nocudainc -nocudalib --cuda-gpu-arch=$arch -Xclang -target-feature -Xclang +ptx60 \
        ${DF_FLAGS:-} \
        -O2 -ffp-contract=off -fno-fast-math -S "$here/src/$k.cu" -o "$out/$k.ptx"
    # the checker's status decides; a pipe into tail would hide it
    r=$(python3 "$here/tools/check_ptx.py" "$out/$k.ptx") || { echo "$r"; echo "FAIL: $k.ptx breaks the law (tools/check_ptx.py)"; exit 1; }
    echo "$r" | tail -1
done
# The tensor-core kernels of the forward pass (mma.sync on signed bytes, sm_80 on): the same source with
# -DDF_SM80 gives those kernels alone.
clang -x cuda --cuda-device-only --cuda-path="$nocuda" -nocudainc -nocudalib --cuda-gpu-arch=sm_80 -Xclang -target-feature -Xclang +ptx70 -DDF_SM80 ${DF_FLAGS:-} \
    -O2 -ffp-contract=off -fno-fast-math -S "$here/src/df_fwd.cu" -o "$out/df_fwd80.ptx"
r=$(python3 "$here/tools/check_ptx.py" "$out/df_fwd80.ptx") || { echo "$r"; echo "FAIL: df_fwd80.ptx breaks the law (tools/check_ptx.py)"; exit 1; }
echo "$r" | tail -1
(cd "$out" && sha256sum df_kern.ptx df_fwd.ptx df_fwd80.ptx)
