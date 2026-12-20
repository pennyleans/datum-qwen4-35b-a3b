#!/bin/sh
# G3 coding answers (spec 9): every prompt of OUT/{he,mbpp,lcb}.ids, greedy, on one model load per benchmark,
# on the card when this machine has one. Writes OUT/BENCH.answers (one line a prompt) and OUT/BENCH.log.
# usage: sh tools/g3.sh OUT MODEL.gguf [TABLE.gguf_file]      (OUT from tools/g3.py prompts)
# Environment: CC, N_CODE (most answer ids for HumanEval+ and MBPP+, default 768), N_LCB (default 2048), CPU=1,
#   STOPS (two stop ids; default the model's <|im_end|> and <|endoftext|>).
# A stopped run resumes after the last whole answer line.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 2 ] || [ $# -eq 3 ] || { echo "usage: sh tools/g3.sh OUT MODEL.gguf [TABLE.gguf_file]" >&2; exit 2; }
o=$1; model=$2; table=${3:-}
out=$o/build; mkdir -p "$out"
. "$here/tools/cc.sh"
base="-std=c17 -ffp-contract=off -O2 -I$here/src"
omp=""; echo 'int main(void){return 0;}' > "$out/omp.c"; $cc -fopenmp "$out/omp.c" -o "$out/omp" 2>/dev/null && omp="-fopenmp"
build_tok
lib=""; for l in /usr/lib/wsl/lib/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1; do [ -e "$l" ] && lib=$l; done
if [ "${CPU:-0}" = 0 ] && [ -n "$lib" ]; then
    build_ask -DDF_CUDA "$here/src/df_card.c" -ldl; target=$here/ptx/df_fwd.ptx
    # DATUM_KV=N (the integer cache experiment): kernels from DF_FLAGS=-DDF_KV=N sh build_ptx.sh ptx/kvN
    case ${DATUM_KV:-0} in 0) ;; *) target=$here/ptx/kv$DATUM_KV/df_fwd.ptx; [ -f "$target" ] || { echo "build $target first" >&2; exit 2; } ;; esac
elif [ "${CPU:-0}" = 0 ] && [ "$(uname -s)" = Darwin ]; then
    build_ask -DDF_METAL "$here/src/df_metal.m" -fobjc-arc -framework Foundation -framework Metal; target=$here/src/df_metal.metal
elif grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo 2>/dev/null; then
    build_ask -mavx2 -mfma -DDF_AVX2 "$here/src/df_avx2.c"; target=$( (getconf _NPROCESSORS_ONLN || echo 1) 2>/dev/null)
else
    build_ask -DDF_SCALAR "$here/src/df_ref.c"; target=$( (getconf _NPROCESSORS_ONLN || echo 1) 2>/dev/null)
fi
stop=${STOPS:-}
[ -n "$stop" ] || for t in '<|im_end|>' '<|endoftext|>'; do
    id=$(printf '%s' "$t" | "$out/tok" "$model" encode --special)
    case $id in *' '*|'') echo "the model file has no single token $t" >&2; exit 1 ;; esac
    stop="$stop $id"
done
for b in he mbpp lcb; do
    [ -s "$o/$b.ids" ] || { echo "no $o/$b.ids (run tools/g3.py prompts)" >&2; exit 2; }
    n=$(wc -l < "$o/$b.ids"); touch "$o/$b.answers"
    done=$(wc -l < "$o/$b.answers")             # whole lines only: a cut last line is dropped
    head -n "$done" "$o/$b.answers" > "$o/$b.keep" && mv "$o/$b.keep" "$o/$b.answers"
    [ "$done" -lt "$n" ] || { echo "$b: $n of $n answered"; continue; }
    max=${N_CODE:-768}; [ $b = lcb ] && max=${N_LCB:-2048}
    echo "$(date -u +%H:%M:%SZ) $b: prompts $((done + 1)) to $n, at most $max answer ids"
    tail -n +"$((done + 1))" "$o/$b.ids" | "$out/generate" "$target" 0 "$max" $stop "$model" ${table:+"$table"} >> "$o/$b.answers" 2>> "$o/$b.log"
    echo "$(date -u +%H:%M:%SZ) $b: $(wc -l < "$o/$b.answers") of $n answered; $(grep -c '^prompt ' "$o/$b.log") timed lines in $b.log"
done
