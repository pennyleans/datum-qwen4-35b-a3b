#!/bin/sh
# Text in, text out: one question through the model's chat layout, greedy (L-7), on the card when
# this machine has one and on the CPU otherwise. The same question gives the same bytes anywhere.
# usage: sh ask.sh [-n MAX_TOKENS] [-e EFFORT] [-c] [-d] [-p] MODEL.gguf [TABLE.gguf_file] "question"
#   -n  most tokens to generate (default 256); the run ends earlier at the model's end token
#   -e  reasoning effort written into the system turn: xhigh, high (default), low or off
#   -c  CPU even when a card is present
#   -d  also compute the logits digest with the check driver
#   -p  print the prompt's token ids and stop (no run)
# Environment: CC, OUT (work directory), THREADS.
# The bundled CUDA modules use packed edition 2, up to 1536 positions per pass.
# PACKED_DIR can select a separate build from PACKED=1 sh run_m3.sh.
# Prints the answer, then the prompt's token count, the ID digests and, with -d, the logits digest.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
max=256; effort=high; cpu=0; only=0; digest=0
while getopts n:e:cdp o; do case $o in n) max=$OPTARG ;; e) effort=$OPTARG ;; c) cpu=1 ;; d) digest=1 ;; p) only=1 ;; *) exit 2 ;; esac; done
shift $((OPTIND - 1))
[ $# -eq 2 ] || [ $# -eq 3 ] || { echo "usage: sh ask.sh [-n MAX_TOKENS] [-e EFFORT] [-c] [-d] [-p] MODEL.gguf [TABLE.gguf_file] \"question\"" >&2; exit 2; }
case $effort in xhigh|high|low|off) ;; *) echo "effort is xhigh, high, low or off" >&2; exit 2 ;; esac
model=$1; table=""; [ $# -eq 3 ] && { table=$2; shift; }; q=$2
out=${OUT:-${TMPDIR:-/tmp}/datum-ask}
mkdir -p "$out"
. "$here/tools/cc.sh"
be=ref; fl=""; extra=""
case "$(uname -m)" in
    x86_64|amd64)
        if grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo 2>/dev/null ||
           sysctl -n machdep.cpu.leaf7_features 2>/dev/null | grep -qw AVX2; then
            be=avx2; fl="-mavx2 -mfma -DDF_AVX2"; extra="$here/src/df_avx2.c"
        fi ;;
    aarch64|arm64) be=neon; fl="-DDF_NEON"; extra="$here/src/df_neon.c" ;;
esac
omp=""; echo 'int main(void){return 0;}' > "$out/omp.c"
$cc -fopenmp "$out/omp.c" -o "$out/omp" 2>/dev/null && omp="-fopenmp"
threads=${THREADS:-$( (getconf _NPROCESSORS_ONLN || sysctl -n hw.ncpu || echo 1) 2>/dev/null | head -1)}
[ -n "$omp" ] || threads=1
base="-std=c17 -ffp-contract=off -O2 -I$here/src"
sum() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | awk '{print $1}'; }
build_tok
lib=""; card_be=""
for l in /usr/lib/wsl/lib/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1; do [ -e "$l" ] && lib=$l; done
if [ "$cpu" = 0 ]; then
    if [ -n "$lib" ]; then
        card_be=cuda
    elif [ "$(uname -s)" = Darwin ]; then
        printf '#import <Metal/Metal.h>\nint main(void){return MTLCreateSystemDefaultDevice()==nil;}\n' > "$out/mtl.m"
        if $cc -fobjc-arc "$out/mtl.m" -framework Foundation -framework Metal -o "$out/mtl" 2>/dev/null && "$out/mtl" 2>/dev/null; then
            card_be=metal
        fi
    fi
fi

# The prompt, as the model file's chat template lays out one question: the template's own system
# turn, the user turn, the opening of the assistant turn. The layout is encoded with its control
# tokens; the question is encoded alone with control tokens off, so nothing typed in it can become one
# (the rule the template states). Stock tokenizes the flat string instead; the ids are the same
# unless the question starts with white space or spells a control token.
[ $effort = off ] && think='<think></think>' || think='<think>'
printf '<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n<|im_start|>user\n' "$effort" | "$out/tok" "$model" encode --special > "$out/p1.ids"
printf '%s' "$q" | "$out/tok" "$model" encode --data > "$out/p2.ids"
printf '<|im_end|>\n<|im_start|>assistant\n%s' "$think" | "$out/tok" "$model" encode --special > "$out/p3.ids"
cat "$out/p1.ids" "$out/p2.ids" "$out/p3.ids" | tr '\n' ' ' | sed 's/  */ /g; s/ $//' > "$out/prompt.ids"; echo >> "$out/prompt.ids"
[ $only = 1 ] && { cat "$out/prompt.ids"; exit 0; }
[ "$max" -ge 1 ] 2>/dev/null || { echo "-n takes a count of 1 or more" >&2; exit 2; }
stop=""; last=""
for t in '<|im_end|>' '<|endoftext|>'; do
    id=$(printf '%s' "$t" | "$out/tok" "$model" encode --special)
    case $id in *' '*|'') echo "the model file has no single token $t" >&2; exit 1 ;; esac
    stop="$stop --stop $id"; last="$last $id"
done
n=$(wc -w < "$out/prompt.ids" | tr -d ' ')

cuda="-DDF_CUDA"
ptx=$here/ptx/df_fwd.ptx
metal=$here/src/df_metal.metal
if [ "$card_be" = cuda ] && [ -n "${PACKED_DIR:-}" ]; then
    ptx=$PACKED_DIR/df_fwd.ptx
    [ -s "$ptx" ] && [ -s "$PACKED_DIR/df_fwd80.ptx" ] || { echo "missing packed modules in $PACKED_DIR" >&2; exit 2; }
fi

if [ "$digest" = 0 ]; then
    if [ "$card_be" = cuda ]; then
        target=$ptx
        build_ask $cuda "$here/src/df_card.c" -ldl
    elif [ "$card_be" = metal ]; then
        target=$metal
        build_ask -DDF_METAL "$here/src/df_metal.m" -fobjc-arc -framework Foundation -framework Metal
    else
        target=$threads
        if [ "$be" = ref ]; then
            build_ask -DDF_SCALAR "$here/src/df_ref.c"
        else
            build_ask $fl "$extra"
        fi
    fi
    "$out/generate" "$target" "$n" "$max" $last "$model" ${table:+"$table"} < "$out/prompt.ids" > "$out/answer.ids" 2> "$out/run.log" ||
        { cat "$out/run.log" >&2; exit 1; }
    where=$(sed -n 's/^device //p' "$out/run.log")
    speed=$(grep '^wall time' "$out/run.log")
else
    fwd="$here/src/df_model.c $here/src/df_mod.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
    if [ "$card_be" = cuda ]; then
        $cc $base $fl $omp $cuda "$here/src/m3.c" "$here/src/df_card.c" $fwd $extra -ldl -lm -o "$out/m3"
        "$out/m3" --ptx "$ptx" --ids "$out/prompt.ids" --prefill --last --greedy $((max - 1)) $stop "$model" ${table:+"$table"} > "$out/run.log"
        where=$(awk '/^device / {sub(/^device /, ""); sub(/, ptx .*/, ""); print; exit}' "$out/run.log")
        speed=$(grep '^card time' "$out/run.log")
    elif [ "$card_be" = metal ]; then
        $cc $base $fl $omp -DDF_METAL "$here/src/m3.c" "$here/src/df_metal.m" $fwd $extra -fobjc-arc -framework Foundation -framework Metal -lm -o "$out/m3"
        "$out/m3" --metal "$metal" --ids "$out/prompt.ids" --prefill --last --greedy $((max - 1)) $stop "$model" ${table:+"$table"} > "$out/run.log"
        where=$(awk '/^device / {sub(/^device /, ""); sub(/, ptx .*/, ""); print; exit}' "$out/run.log")
        speed=$(grep '^card time' "$out/run.log")
    else
        $cc $base $fl $omp "$here/src/m2.c" $fwd $extra -lm -o "$out/m2"
        "$out/m2" --backend $be --threads "$threads" --ids "$out/prompt.ids" --prefill --last --greedy $((max - 1)) $stop "$model" ${table:+"$table"} > "$out/run.log"
        where="CPU ($be, $threads threads)"
        speed=$(grep '^wall time' "$out/run.log")
    fi
    awk '/^pos / {print $7}' "$out/run.log" > "$out/answer.ids"
fi
[ -s "$out/answer.ids" ] || { cat "$out/run.log" >&2; echo "no answer: the run printed no token" >&2; exit 1; }
# the text shown leaves out the end token when the run stopped on one; answer.ids keeps it
end=$(tail -1 "$out/answer.ids"); shown=$out/answer.ids
for id in $last; do [ "$end" = "$id" ] && { sed '$d' "$out/answer.ids" > "$out/shown.ids"; shown=$out/shown.ids; }; done
"$out/tok" "$model" decode --special < "$shown" > "$out/answer.txt"
cat "$out/answer.txt"; echo
echo "---"
echo "prompt $n tokens, answer $(wc -l < "$out/answer.ids" | tr -d ' ') tokens, on $where; $speed"
echo "prompt ids  $(sum "$out/prompt.ids")"
echo "answer ids  $(sum "$out/answer.ids")"
if [ "$digest" = 1 ]; then grep '^logits digest' "$out/run.log"; fi
