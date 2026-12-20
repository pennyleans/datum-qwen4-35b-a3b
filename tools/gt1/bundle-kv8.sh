#!/bin/sh
# The optional CUDA int8 cache uses its own checked PTX.
set -eu
out=${1:?pass the libexec directory}
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
DF_FLAGS=-DDF_KV=8 sh build_ptx.sh "$tmp"
cp "$tmp/df_fwd.ptx" "$out/df_cache.ptx"
cp "$tmp/df_fwd80.ptx" "$out/df_cache80.ptx"
