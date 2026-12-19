#!/bin/sh
# Thinking-on answers (the Mods' baselines): the prompts of OUT/BENCH.ids drawn with the L-7 sampler on one
# model load, on the card when this machine has one. Prompt n of the file (counted from 0) draws with seed
# SEED + n, so a shard, a resumed run and a whole run give the same answer line for it.
# usage: sh tools/think.sh OUT BENCH MODEL.gguf [TABLE.gguf_file]      (OUT and BENCH from tools/think.py prompts, e.g. omni-dev)
# Environment: SEED (default 0), TEMPERATURE (0.6; not TEMP, which often names the temporary folder), TOP_K (20), TOP_P (0.95), MAX (most answer ids, default 16384),
#   FIRST and LAST (a shard: lines FIRST to LAST of BENCH.ids, from 1; default all), CC, CPU=1, STOPS (two stop ids),
#   SEEDS (a file of one seed a line, one for each line of BENCH.ids, used instead of SEED + n).
#   MODS (mod files, LAW L-9, loaded in front of the model in this order; paths without spaces).
#   ANSWERS (answers drawn earlier for these prompts with the same seeds and MAX, by the base say: each is fed
#   in one pass and drawn only from its first id this model picks otherwise; the same answers as without it).
#   SCREEN=1 (with ANSWERS): draw nothing; per prompt the line of generate --first --watch WATCH (WATCH: the id
#   of </think> unless set): the first id this model picks otherwise (-1: none), how many, the answer's length,
#   the first place it picks WATCH where the answer has another (-1: none) and how many; into BENCH.screen.
# Writes OUT/BENCH[.FIRST-LAST].answers (one line a prompt; .screen with SCREEN=1) and .log; a stopped run
# resumes after the last whole line.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 3 ] || [ $# -eq 4 ] || { echo "usage: sh tools/think.sh OUT BENCH MODEL.gguf [TABLE.gguf_file]" >&2; exit 2; }
o=$1; b=$2; model=$3; table=${4:-}
[ -s "$o/$b.ids" ] || { echo "no $o/$b.ids (run tools/think.py prompts)" >&2; exit 2; }
out=$o/build; mkdir -p "$out"
. "$here/tools/cc.sh"
base="-std=c17 -ffp-contract=off -O2 -I$here/src"
omp=""; echo 'int main(void){return 0;}' > "$out/omp.c"; $cc -fopenmp "$out/omp.c" -o "$out/omp" 2>/dev/null && omp="-fopenmp"
build_tok
lib=""; for l in /usr/lib/wsl/lib/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1; do [ -e "$l" ] && lib=$l; done
if [ "${CPU:-0}" = 0 ] && [ -n "$lib" ]; then
    build_ask -DDF_CUDA "$here/src/df_card.c" -ldl; target=$here/ptx/df_fwd.ptx
elif [ "${CPU:-0}" = 0 ] && [ "$(uname -s)" = Darwin ]; then
    build_ask -DDF_METAL "$here/src/df_metal.m" -fobjc-arc -framework Foundation -framework Metal; target=$here/src/df_metal.metal
elif grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo 2>/dev/null; then
    build_ask -mavx2 -mfma -DDF_AVX2 "$here/src/df_avx2.c"; target=${THREADS:-$( (getconf _NPROCESSORS_ONLN || echo 1) 2>/dev/null)}
else
    build_ask -DDF_SCALAR "$here/src/df_ref.c"; target=${THREADS:-$( (getconf _NPROCESSORS_ONLN || echo 1) 2>/dev/null)}
fi
stop=${STOPS:-}
[ -n "$stop" ] || for t in '<|im_end|>' '<|endoftext|>'; do
    id=$(printf '%s' "$t" | "$out/tok" "$model" encode --special)
    case $id in *' '*|'') echo "the model file has no single token $t" >&2; exit 1 ;; esac
    stop="$stop $id"
done
n=$(wc -l < "$o/$b.ids"); first=${FIRST:-1}; last=${LAST:-$n}
[ "$first" -ge 1 ] && [ "$last" -le "$n" ] && [ "$first" -le "$last" ] || { echo "FIRST and LAST must be within 1 .. $n" >&2; exit 2; }
name=$b; [ "$first" = 1 ] && [ "$last" = "$n" ] || name=$b.$first-$last
kind=answers; [ "${SCREEN:-0}" = 1 ] && kind=screen
[ "$kind" = answers ] || [ -n "${ANSWERS:-}" ] || { echo "SCREEN=1 needs ANSWERS" >&2; exit 2; }
touch "$o/$name.$kind"
done=$(wc -l < "$o/$name.$kind")         # whole lines only: a cut last line is dropped
head -n "$done" "$o/$name.$kind" > "$o/$name.keep" && mv "$o/$name.keep" "$o/$name.$kind"
from=$((first + done))
[ "$from" -le "$last" ] || { echo "$name: $((last - first + 1)) of $((last - first + 1)) $([ $kind = answers ] && echo answered || echo screened)"; exit 0; }
seed=$(( ${SEED:-0} + from - 1 ))
echo "$(date -u +%H:%M:%SZ) $name: prompts $from to $last, $([ -n "${SEEDS:-}" ] && echo "seeds from $SEEDS" || echo "seed $seed on"), at most ${MAX:-16384} answer ids"
seeds="--seed $seed"
if [ -n "${SEEDS:-}" ]; then
    [ "$(grep -c . "$SEEDS")" = "$n" ] || { echo "SEEDS must hold one seed for each of the $n lines of $o/$b.ids" >&2; exit 2; }
    grep . "$SEEDS" | sed -n "${from},${last}p" > "$out/$name.seeds"; seeds="--seeds $out/$name.seeds"     # out: never SEEDS itself
fi
rec=""
if [ -n "${ANSWERS:-}" ]; then
    [ "$(grep -c . "$ANSWERS")" = "$n" ] || { echo "ANSWERS must hold one answer for each of the $n lines of $o/$b.ids" >&2; exit 2; }
    grep . "$ANSWERS" | sed -n "${from},${last}p" > "$out/$name.recorded"; rec="--answers $out/$name.recorded"
    if [ "$kind" = screen ]; then
        w=${WATCH:-$(printf '%s' '</think>' | "$out/tok" "$model" encode --special)}
        case $w in *' '*|'') echo "the model file has no single token </think> (set WATCH)" >&2; exit 1 ;; esac
        rec="$rec --first --watch $w"
    fi
fi
sed -n "${from},${last}p" "$o/$b.ids" |
    "$out/generate" --temp "${TEMPERATURE:-0.6}" --top-k "${TOP_K:-20}" --top-p "${TOP_P:-0.95}" $seeds $rec \
        "$target" 0 "${MAX:-16384}" $stop ${MODS:-} "$model" ${table:+"$table"} >> "$o/$name.$kind" 2>> "$o/$name.log"
echo "$(date -u +%H:%M:%SZ) $name: $(wc -l < "$o/$name.$kind") of $((last - first + 1)) $([ $kind = answers ] && echo answered || echo screened)"
