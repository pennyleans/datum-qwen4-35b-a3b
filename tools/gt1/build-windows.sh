#!/bin/sh
# Build from Linux with Ubuntu 24.04's gcc-mingw-w64-x86-64-posix (GCC 13).
set -eu
cd "$(dirname "$0")/../.."
out=${1:?give an output directory outside this tree}
mkdir -p "$out/libexec"
lib=$(cd "$out/libexec" && pwd)
cc=x86_64-w64-mingw32-gcc-posix
[ "$($cc -dumpfullversion | cut -d- -f1 | cut -d. -f1)" = 13 ] || { echo 'Use GCC 13. GCC 16.2 misaligns AVX2 stack spills in softmax.' >&2; exit 1; }
core='src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c src/sha256.c src/df_avx2.c'
chat='src/datum.c src/datum_chat.c src/datum_serve.c src/df_grammar.c src/df_run.c src/df_gen.c src/df_chat.c src/df_json.c src/df_tok.c src/df_pics.c src/df_vis.c src/df_img.c'
flags='-include tools/gt1/win-clock.h -std=c17 -O2 -ffp-contract=off -D_FILE_OFFSET_BITS=64 -D_WIN32_WINNT=0x0602 -DDF_AVX2 -Isrc -mavx2 -mfma -fopenmp -static'
build() {
    name=$1; shift
    $cc $flags $core "$@" -lws2_32 -lm -s -o "$lib/$name.exe"
}
build datum-avx2 -DDF_INFERENCE $chat
build datum-cuda -DDF_INFERENCE -DDF_CUDA $chat src/df_card.c src/df_vis_card.c
build m2 src/m2.c
build m3 -DDF_CUDA src/m3.c src/df_card.c
cp ptx/df_fwd.ptx ptx/df_fwd80.ptx ptx/df_vis.ptx fixtures/p1.ids fixtures/model.ids "$lib/"
sh tools/gt1/bundle-kv8.sh "$lib"
cp LICENSE NOTICE THIRD-PARTY.md DIGESTS tools/gt1/datum.cmd tools/gt1/launch.ps1 "$out/"
# Ubuntu supplies the notices for the statically linked runtimes.
lic=$out/licenses
mkdir -p "$lic"
cp "${MINGW_NOTICE:-/usr/share/doc/mingw-w64-common/copyright}" "$lic/mingw-w64.txt"
cp /usr/share/doc/gcc-13-base/copyright "$lic/gcc.txt"
cp /usr/share/common-licenses/GPL-3 "$lic/GPL-3.txt"
sed -n '/^GCC RUNTIME LIBRARY EXCEPTION$/,/^libquadmath\/$/{ /^libquadmath\/$/!p; }' "$lic/gcc.txt" > "$lic/GCC-Exception.txt"
test -s "$lic/GCC-Exception.txt"
