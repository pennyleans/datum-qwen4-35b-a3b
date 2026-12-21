#!/bin/sh
# M2 check: the forward pass on a small synthetic model of the target architecture.
# 1. every local build (compiler, optimization level, backend, thread count) gives one logits digest
# 2. so does the prompt fed layer by layer (--prefill) instead of token by token; and the same weights
#    stored as F32 (no coded tensor, so no integer product) give the digest of the quantized file under
#    edition 1 of L-5 (--edition 1, float form on coded weights): the decoders and the graph are witnessed
#    apart from the integer form
# 3. every decoder is bit-equal to gguf-py; sin and cos are correctly rounded and the other pinned
#    functions stay inside their bounds (against mpmath, skipped when mpmath is not installed)
# 4. with STOCK set, the logits agree with stock llama.cpp on the F32 file within TOL (relative rms)
# usage: [GGUF_PY=<llama.cpp>/gguf-py] [STOCK=<llama.cpp> STOCK_BUILD=<build dir>] sh run_m2.sh [OUT]
# Needs python3 with numpy and gguf-py (pip install gguf, or GGUF_PY). OUT defaults to a temporary directory.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-${TMPDIR:-/tmp}/datum-m2}
tol=${TOL:-1e-4}
mkdir -p "$out"
[ -n "${GGUF_PY:-}" ] && export PYTHONPATH="$GGUF_PY${PYTHONPATH:+:$PYTHONPATH}"
[ -z "${GGUF_PY:-}" ] && [ -n "${STOCK:-}" ] && export PYTHONPATH="$STOCK/gguf-py${PYTHONPATH:+:$PYTHONPATH}"

python3 "$here/tools/make_tiny.py" "$out/tiny.gguf" 1
python3 "$here/tools/make_tiny.py" "$out/tiny-deq.gguf" 1 deq
python3 "$here/tools/make_tiny.py" "$out/tiny-split.gguf" 1 split
# 300 token ids: a small generator, a repeated span (n-gram rows recur), and the two special ids
awk 'BEGIN { x = 7; for (i = 0; i < 300; i++) { x = (x * 75 + 74) % 65537; id[i] = x % 500 }
             for (i = 100; i < 140; i++) id[i] = id[i - 100]; id[200] = 510; id[201] = 511;
             for (i = 0; i < 300; i++) printf "%d ", id[i]; print "" }' > "$out/ids.txt"

src="$here/src/m2.c $here/src/df_model.c $here/src/df_mod.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
base="-std=c17 -ffp-contract=off -Wall -Wextra"
n=0
: > "$out/digests.txt"; : > "$out/digests-f32.txt"
run() { # label, binary, backend, threads, model files
    lab=$1; bin=$2; be=$3; th=$4; shift 4
    "$bin" --backend "$be" --threads "$th" --ids "$out/ids.txt" "$@" > "$out/run.log" 2>&1 || { cat "$out/run.log"; echo "FAIL: $lab exited with a failure"; exit 1; }
    d=$(awk '/^logits digest/ {print $3}' "$out/run.log")
    [ ${#d} -eq 64 ] || { cat "$out/run.log"; echo "FAIL: $lab printed no digest"; exit 1; }
    case "$lab" in *-deq|*-ed1) echo "$lab $d" >> "$out/digests-f32.txt" ;; *) echo "$lab $d" >> "$out/digests.txt" ;; esac
    n=$((n + 1))
}
for cc in gcc clang cc; do
    command -v "$cc" >/dev/null 2>&1 || continue
    [ "$cc" = cc ] && { command -v gcc >/dev/null 2>&1 || command -v clang >/dev/null 2>&1; } && continue
    omp=""; echo 'int main(void){return 0;}' > "$out/omp.c"
    $cc -fopenmp "$out/omp.c" -o "$out/omp" 2>/dev/null && omp="-fopenmp"
    for opt in -O0 -O2 -O3; do
        for isa in base avx2 neon; do
            case "$isa" in
                base) fl=""; be="ref"; extra="" ;;
                avx2) fl="-mavx2 -mfma -DDF_AVX2"; be="avx2"; extra="$here/src/df_avx2.c" ;;
                neon) fl="-DDF_NEON"; be="neon"; extra="$here/src/df_neon.c" ;;
            esac
            case "$(uname -m):$isa" in x86_64:neon) continue ;; x86_64:*|*:base) ;; aarch64:neon|arm64:neon) ;; *) continue ;; esac
            bin="$out/m2-$cc$opt-$isa"
            $cc $base $opt $fl $omp -I"$here/src" $src $extra -lm -o "$bin"
            run "$cc$opt-$isa-t1" "$bin" $be 1 "$out/tiny.gguf"
            [ "$opt" = -O2 ] || continue
            [ -n "$omp" ] && run "$cc$opt-$isa-t3" "$bin" $be 3 "$out/tiny.gguf"
            run "$cc$opt-$isa-deq" "$bin" $be 1 "$out/tiny-deq.gguf"
            run "$cc$opt-$isa-ed1" "$bin" $be 1 --edition 1 "$out/tiny.gguf"
            run "$cc$opt-$isa-split" "$bin" $be 1 "$out/tiny-split.gguf" "$out/tiny-split.gguf.ple"
            run "$cc$opt-$isa-prefill" "$bin" $be 1 --prefill "$out/tiny.gguf"
            last=$bin; lastbe=$be
        done
    done
done
c=$(awk '{print $2}' "$out/digests.txt" | sort -u | wc -l)
[ "$n" -gt 0 ] && [ "$c" -eq 1 ] || { cat "$out/digests.txt"; echo "MISMATCH: $n runs, $c digests"; exit 1; }
c=$(awk '{print $2}' "$out/digests-f32.txt" | sort -u | wc -l)
[ "$c" -eq 1 ] || { cat "$out/digests-f32.txt"; echo "MISMATCH: the F32 copy and edition 1 gave $c digests"; exit 1; }
[ "$(awk 'NR==1 {print $2}' "$out/digests-f32.txt")" != "$(awk 'NR==1 {print $2}' "$out/digests.txt")" ] || { echo "FAIL: the exact form gave the float form's digest"; exit 1; }
echo "tiny.gguf $(python3 -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$out/tiny.gguf")"
echo "logits digest $(awk 'NR==1 {print $2}' "$out/digests.txt")"
echo "edition 1 and F32 copy $(awk 'NR==1 {print $2}' "$out/digests-f32.txt")"
echo "PASS: $n runs, one digest (and one for the F32 copy and edition 1)"

# witnesses for the decoders (gguf-py) and the pinned functions (mpmath, when installed)
for kc in gcc clang cc; do command -v "$kc" >/dev/null 2>&1 && break; done
$kc $base -O2 -I"$here/src" "$here/src/dump_math.c" "$here/src/df_math.c" "$here/src/df_trig.c" "$here/src/df_common.c" "$here/src/df_ref.c" -lm -o "$out/dump_math"
python3 "$here/tools/check_decode_all.py" "$out/dump_math"
if python3 -c "import mpmath" 2>/dev/null; then python3 "$here/tools/check_math.py" "$out/dump_math"
else echo "SKIP: check_math.py needs mpmath"; fi
echo "PASS: decoders and pinned functions"

if [ -n "${STOCK:-}" ]; then
    b=${STOCK_BUILD:-$STOCK/build}
    c++ -O2 -std=c++17 -Wno-deprecated-declarations -I"$STOCK/include" -I"$STOCK/ggml/include" "$here/tools/stock_ref.cpp" \
        -L"$b/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$b/bin" -o "$out/stock_ref"
    "$out/stock_ref" --ids "$out/ids.txt" --logits "$out/stock.bin" "$out/tiny-deq.gguf" > "$out/stock.log" 2>&1
    "$last" --backend "$lastbe" --ids "$out/ids.txt" --logits "$out/df.bin" "$out/tiny-deq.gguf" > /dev/null
    python3 "$here/tools/cmp_logits.py" "$out/df.bin" "$out/stock.bin" 512 "$tol"
    echo "PASS: within $tol of stock llama.cpp on the F32 file"
fi
