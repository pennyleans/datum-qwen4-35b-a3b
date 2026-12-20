#!/bin/sh
# Match the first predeclared 128K rotation. The control includes the 2,048-token warmup.
set -eu
cd "$(dirname "$0")"
umask 077
models=${DATUM_MODELS:?Set DATUM_MODELS to the pinned pair}
base="$models/Qwen4-35B-A3B-GT1.dpf"
table="$models/Qwen4-35B-A3B-GT1-engram.dpf"
test "$(uname -sm)" = 'Darwin arm64'
test ! -e output.jsonl
shasum -a 256 -c -s pins
shasum -a 256 "$base" "$table" | awk '{print $1}' >weights
cmp weights expected
sw_vers
sysctl hw.memsize
clang --version | head -1
clang -std=c17 -O3 -ffp-contract=off -Isrc -DDF_METAL probe.c src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c src/sha256.c src/df_metal.m -fobjc-arc -framework Foundation -framework Metal -lm -o probe 2>compiler.log || { tail -12 compiler.log;exit 1; }
shasum -a 256 probe src/df_metal.metal p131072-0.ids
date -u
memory_pressure -Q
sysctl vm.swapusage
/usr/bin/time -l ./probe src/df_metal.metal 8 131072 256 248046 248044 0 "$base" "$table" <p131072-0.ids >output.jsonl 2>device.log
test "$(wc -l < output.jsonl)" -eq 2
sysctl vm.swapusage
date -u
shasum -a 256 output.jsonl device.log weights pins >result.sha
echo 'complete'
