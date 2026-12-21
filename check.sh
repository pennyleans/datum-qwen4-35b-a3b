#!/bin/sh
# One command: build with the local C compiler, run, and compare with the pinned digests (DIGESTS).
#   1. the 11 kernels on the fixtures, the 4 of edition 3 and dots     (seconds, any machine);
#      pictures decoded and resized, and the vision tower when VISION is set
#   2. the forward pass on the small synthetic model                   (needs tiny.gguf, see below),
#      the same with edition 3 experts and n-gram table (fixtures/tiny_gt*.gguf), and the L-8b refusals;
#      picture cells (fixtures/pic.script);
#      datum (chat and serve): one context across prompts, JSON mode, the server's APIs (python3)
#   3. the same on this machine's NVIDIA card, from the committed PTX  (when the driver library is present)
#   4. the real model, when its two files are given: the tokenizer, the CPU, then the card; the stock pair
#      (model_file, table_file) or the GT1 pair (gt_model_file, gt_table_file), each with its own logits pin
# usage: sh check.sh [MODEL.gguf TABLE.gguf_file]
# Environment: CC (compiler), OUT (work directory, default a temporary one), THREADS (default: all),
#   TINY (another path for the small model fixtures/tiny.gguf; when neither exists tools/make_tiny.py writes it,
#   which needs python3 with numpy and gguf), CARD=0 skips the card, CARD=1 requires it,
#   ENCODER (encoding_qwen4.py of Qwen/Qwen4-35B-A3B: datum's chat prompts are checked against it),
#   VISION (mmproj-BF16.gguf of unsloth/Qwen4-35B-A3B-GGUF: the vision tower is checked on fixtures/vis.png).
# Prints PASS, SKIP or FAIL per step and writes OUT/receipt.json. Exit status 0 only when no step failed.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-${TMPDIR:-/tmp}/datum-check}
mkdir -p "$out"
pin() { awk -v k="$1" '$1 == k {print $2}' "$here/DIGESTS"; }
fail=0
note() { echo "$1: $2"; [ "$1" = FAIL ] && fail=1; return 0; }

. "$here/tools/cc.sh"
arch=$(uname -m); os=$(uname -s)
be=ref; fl=""; extra=""
case "$arch" in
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
core="$here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
fwd="$here/src/df_model.c $here/src/df_mod.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $core"
ccv=$($cc --version 2>/dev/null | head -1 | tr -d '"\\')
card=${CARD:-auto}; lib=$cuda_lib; card_be=""
if [ -n "$lib" ]; then
    card_be=cuda
elif [ "$os" = Darwin ]; then
    printf '#import <Metal/Metal.h>\nint main(void){return MTLCreateSystemDefaultDevice()==nil;}\n' > "$out/mtl.m"
    if $cc -fobjc-arc "$out/mtl.m" -framework Foundation -framework Metal -o "$out/mtl" 2>/dev/null && "$out/mtl" 2>/dev/null; then
        card_be=metal
    fi
fi
[ "$card" = auto ] && { [ -n "$card_be" ] && card=1 || card=0; }
echo "compiler $ccv; $os $arch; backends ref${extra:+ and $be}${card_be:+ and $card_be}; $threads thread(s)"
sum() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | awk '{print $1}'; }

# ---- 1. kernels ----
: > "$out/kernels.txt"
kern_ok=1; kern_list="ref${extra:+, $be}"
for b in ref $be; do
    [ "$b" = ref ] && { f=""; e=""; } || { f=$fl; e=$extra; }
    [ "$b" = ref ] || [ -n "$extra" ] || continue
    $cc $base $f $core "$here/src/m1.c" $e -lm -o "$out/m1-$b"
    "$out/m1-$b" "$here/fixtures" $b | sed 1d > "$out/m1-$b.txt"
    while read -r k d; do
        [ "$d" = "$(pin "$k")" ] || { note FAIL "kernel $k ($b) gave $d, pinned $(pin "$k")"; kern_ok=0; }
    done < "$out/m1-$b.txt"
    [ "$(wc -l < "$out/m1-$b.txt")" -eq 11 ] || { note FAIL "backend $b printed $(wc -l < "$out/m1-$b.txt") kernel digests, not 11"; kern_ok=0; }
    cp "$out/m1-$b.txt" "$out/kernels.txt"
done
if [ "$card" = 1 ] && [ "$card_be" = metal ]; then
    $cc $base -DDF_METAL -DDF_M1_ONLY $core "$here/src/m1.c" "$here/src/df_metal.m" -fobjc-arc -framework Foundation -framework Metal -lm -o "$out/m1-metal"
    "$out/m1-metal" "$here/fixtures" metal --metal "$here/src/df_metal.metal" | sed 1d > "$out/m1-metal.txt"
    while read -r k d; do
        [ "$d" = "$(pin "$k")" ] || { note FAIL "kernel $k (metal) gave $d, pinned $(pin "$k")"; kern_ok=0; }
    done < "$out/m1-metal.txt"
    [ "$(wc -l < "$out/m1-metal.txt")" -eq 11 ] || { note FAIL "backend metal printed $(wc -l < "$out/m1-metal.txt") kernel digests, not 11"; kern_ok=0; }
    kern_list="$kern_list, metal"
fi
[ $kern_ok = 1 ] && note PASS "11 kernels equal the pinned digests ($kern_list)"

# ---- 1b. edition 3 kernels (L-2b, L-5b): H_64, the block decoders, the exact products ----
gt_ok=1
for b in ref $be; do
    [ "$b" = ref ] && { f=""; e=""; } || { f=$fl; e=$extra; }
    [ "$b" = ref ] || [ -n "$extra" ] || continue
    $cc $base $f $core "$here/src/m1gt.c" $e -lm -o "$out/m1gt-$b"
    "$out/m1gt-$b" $b | sed 1d > "$out/m1gt-$b.txt"
    while read -r k d; do
        [ "$d" = "$(pin "$k")" ] || { note FAIL "edition 3 kernel $k ($b) gave $d, pinned $(pin "$k")"; gt_ok=0; }
    done < "$out/m1gt-$b.txt"
    [ "$(wc -l < "$out/m1gt-$b.txt")" -eq 4 ] || { note FAIL "backend $b printed $(wc -l < "$out/m1gt-$b.txt") edition 3 digests, not 4"; gt_ok=0; }
    cp "$out/m1gt-$b.txt" "$out/gtkernels.txt"
done
cat "$out/gtkernels.txt" >> "$out/kernels.txt"
[ $gt_ok = 1 ] && note PASS "4 edition 3 kernels equal the pinned digests ($kern_list)"

# ---- 1c0. dots: many L-4 pairs at once (the vision tower's products) equal dot byte for byte ----
$cc $base $fl $core "$here/src/dots.c" $extra -lm -o "$out/dots"
if "$out/dots" > "$out/dots.txt" 2>&1; then note PASS "dots ($be): $(awk '{print $3}' "$out/dots.txt") pairs equal the reference dot"
else cat "$out/dots.txt"; note FAIL "dots ($be) differ from the reference dot"; fi

# ---- 1c. pictures (decode, size, resize) and, when VISION names the stock projector file, the vision tower ----
vis_px=""; vis_sha=""; vis_rows=""
$cc $base $fl $omp "$here/src/vis.c" "$here/src/df_vis.c" "$here/src/df_img.c" "$here/src/df_gguf.c" \
    "$here/src/df_math.c" "$here/src/df_trig.c" $core $extra -lm -o "$out/vis"
for a in "" "--max-tokens 8" "--min-tokens 128"; do
    for f in ppm png jpg; do "$out/vis" --pixels $a "$here/fixtures/vis.$f" || echo "refused $f $a"; done
done > "$out/vis-pixels.txt"
vis_px=$(sum "$out/vis-pixels.txt")
[ "$vis_px" = "$(pin vis_pixels)" ] && note PASS "pictures: PPM, PNG and JPEG decoded and resized to three sizes equal the pinned digest" ||
    { cat "$out/vis-pixels.txt"; note FAIL "pictures gave $vis_px, pinned $(pin vis_pixels)"; }
if [ -n "${VISION:-}" ]; then
    vis_sha=$(sum "$VISION")
    if [ "$vis_sha" != "$(pin vis_file)" ]; then note FAIL "VISION is not the pinned projector file: $vis_sha"
    else
        chk=""; [ "$be" = ref ] || chk="--check ref"
        # shellcheck disable=SC2086
        "$out/vis" --threads "$threads" $chk "$VISION" "$here/fixtures/vis.png" > "$out/vis-rows.txt" 2>&1 || true
        vis_rows=$(awk '/^rows / {print $7}' "$out/vis-rows.txt")
        if [ "$vis_rows" = "$(pin vis_rows)" ] && ! grep -q DIFFER "$out/vis-rows.txt"; then
            note PASS "vision tower ($be${chk:+ and ref}): 30 rows of fixtures/vis.png equal the pinned digest"
        else cat "$out/vis-rows.txt"; note FAIL "vision tower gave $vis_rows, pinned $(pin vis_rows)"; fi
        if [ "$be" = avx2 ]; then     # the Metal tower's arithmetic with flush-to-zero, as Apple's GPU computes
            $cc $base $fl $omp "$here/src/visftz.c" "$here/src/df_vis.c" "$here/src/df_img.c" "$here/src/df_gguf.c" \
                "$here/src/df_math.c" "$here/src/df_trig.c" $core $extra -lm -o "$out/visftz"
            d=$("$out/visftz" --ftz "$VISION" "$here/fixtures/vis.png" 2>&1 | awk '/^rows / {print $7}')
            [ "$d" = "$(pin vis_rows)" ] && note PASS "Metal tower arithmetic with flush-to-zero (visftz): 30 rows equal the pinned digest" ||
                note FAIL "visftz --ftz gave $d, pinned $(pin vis_rows)"
        fi
    fi
else note SKIP "vision tower: set VISION to mmproj-BF16.gguf of unsloth/Qwen4-35B-A3B-GGUF"
fi

# IDs 999 and 998 cannot stop generation because the tiny model has only 512 tokens.
check_ask() {
    "$out/generate" "$1" 5 8 999 998 "$tiny" < "$out/start.ids" > "$out/got.ids" &&
    cmp -s "$out/got.ids" "$out/want.ids" &&
    "$out/generate" "$1" 5 1 999 998 "$tiny" < "$out/start.ids" > "$out/got.ids" &&
    cmp -s "$out/got.ids" "$out/first.ids" &&
    "$out/generate" "$1" 5 8 999 "$(cat "$out/first.ids")" "$tiny" < "$out/start.ids" > "$out/got.ids" &&
    cmp -s "$out/got.ids" "$out/first.ids" &&
    note PASS "greedy IDs, one-token limit and stop token ($2)" || note FAIL "greedy generation ($2)"
    # PROMPT_COUNT 0: the prompt, its first 3 IDs, the prompt again, on one model load; each line as if alone
    head -3 "$out/start.ids" > "$out/start3.ids"
    { tr '\n' ' ' < "$out/start.ids"; echo; tr '\n' ' ' < "$out/start3.ids"; echo; tr '\n' ' ' < "$out/start.ids"; echo; } > "$out/many.ids"
    "$out/generate" "$1" 3 8 999 998 "$tiny" < "$out/start3.ids" > "$out/got3.ids" &&
    { for f in want got3 want; do tr '\n' ' ' < "$out/$f.ids" | sed 's/ $//'; echo; done; } > "$out/many.want" &&
    "$out/generate" "$1" 0 8 999 998 "$tiny" < "$out/many.ids" > "$out/many.got" 2> /dev/null &&
    cmp -s "$out/many.got" "$out/many.want" &&
    note PASS "three prompts on one load, each answered as if alone ($2)" || note FAIL "prompts on one load ($2)"
    # sampling (L-7, draft): prompt q of one load draws with seed S + q, as a lone run with that seed does
    { for q in 0 1 2; do tr '\n' ' ' < "$out/start.ids"; echo; done; } > "$out/smp.ids"
    { for q in 0 1 2; do "$out/generate" --temp 0.6 --top-k 20 --top-p 0.95 --seed $((5 + q)) "$1" 5 8 999 998 "$tiny" < "$out/start.ids" 2> /dev/null | tr '\n' ' ' | sed 's/ $//'; echo; done; } > "$out/smp.want" &&
    "$out/generate" --temp 0.6 --top-k 20 --top-p 0.95 --seed 5 "$1" 0 8 999 998 "$tiny" < "$out/smp.ids" > "$out/smp.got" 2> /dev/null &&
    cmp -s "$out/smp.got" "$out/smp.want" && [ "$(sum "$out/smp.got")" = "$(pin ask_sample_ids)" ] &&
    note PASS "sampled IDs: three seeds on one load, each as if alone, at the pin ($2)" || note FAIL "sampled IDs ($2)"
}

# --answers (exact resume): over answers drawn earlier, by the base or by the mod itself, cut short, or with an ID
# changed, generate under patch.mod.dpf prints the mod's plain run byte for byte, chunk by chunk or in one pass;
# --first names the ID where base and mod part; a stop inside a recorded answer and a shorter limit hold.
check_replay() {
    g=$out/generate; T=$1; lbl=$2; r_ok=1
    ids=$(tr '\n' ' ' < "$mx/tiny.ids")
    { for f in 1-12 1-40 5-9 1-80 20-30; do echo "$ids" | cut -d' ' -f$f; done; } > "$out/rp.ids"
    set -- "$gtf" "$tiny"; pm="$mx/patch.mod.dpf"
    for smp in "--temp 0.6 --top-k 20 --top-p 0.95 --seed 5" ""; do
        "$g" $smp "$T" 0 40 999 998 "$@" < "$out/rp.ids" > "$out/rp.A" 2> /dev/null &&
        "$g" $smp "$T" 0 40 999 998 "$pm" "$@" < "$out/rp.ids" > "$out/rp.B" 2> /dev/null || r_ok=0
        awk '{ $26 = ($26 + 1) % 512; print }' "$out/rp.B" > "$out/rp.Bx"; cut -d' ' -f1-30 "$out/rp.B" > "$out/rp.Bc"
        for c in 3 256; do
            for r in A Bx Bc; do
                "$g" $smp --answers "$out/rp.$r" --chunk $c "$T" 0 40 999 998 "$pm" "$@" < "$out/rp.ids" 2> /dev/null | cmp -s - "$out/rp.B" ||
                    { echo "replay of $r, chunk $c, '$smp' differs"; r_ok=0; }
            done
        done
        "$g" $smp --answers "$out/rp.B" --chunk 3 "$T" 0 40 999 998 "$@" < "$out/rp.ids" 2> /dev/null | cmp -s - "$out/rp.A" || { echo "base over the mod's answers, '$smp'"; r_ok=0; }
        paste -d'|' "$out/rp.A" "$out/rp.B" | awk -F'|' '{ n = split($1, a, " "); split($2, b, " "); f = -1
            for (i = 1; i <= n; i++) if (a[i] != b[i]) { f = i - 1; break }; print f }' > "$out/rp.want"
        "$g" $smp --answers "$out/rp.A" --first "$T" 0 40 999 998 "$pm" "$@" < "$out/rp.ids" 2> /dev/null | cut -d' ' -f1 | cmp -s - "$out/rp.want" ||
            { echo "--first, '$smp'"; r_ok=0; }
        st=$(head -1 "$out/rp.B" | cut -d' ' -f21)
        "$g" $smp "$T" 0 40 "$st" 998 "$pm" "$@" < "$out/rp.ids" > "$out/rp.Bs" 2> /dev/null &&
        "$g" $smp --answers "$out/rp.A" --chunk 3 "$T" 0 40 "$st" 998 "$pm" "$@" < "$out/rp.ids" 2> /dev/null | cmp -s - "$out/rp.Bs" || { echo "stop, '$smp'"; r_ok=0; }
        "$g" $smp "$T" 0 17 999 998 "$pm" "$@" < "$out/rp.ids" > "$out/rp.B17" 2> /dev/null &&
        "$g" $smp --answers "$out/rp.B" --chunk 4 "$T" 0 17 999 998 "$pm" "$@" < "$out/rp.ids" 2> /dev/null | cmp -s - "$out/rp.B17" || { echo "limit, '$smp'"; r_ok=0; }
    done
    [ $r_ok = 1 ] && note PASS "exact resume ($lbl): generate --answers under patch.mod.dpf prints the mod's plain run byte for byte over the base's answers, its own cut short or with an ID changed (chunks 3 and 256, sampled and greedy); --first names where they part" ||
        note FAIL "exact resume ($lbl)"
}

# ---- 2. synthetic model ----
$cc $base $fl $omp "$here/src/m2.c" $fwd $extra -lm -o "$out/m2"
tiny=${TINY:-$here/fixtures/tiny.gguf}
if [ ! -f "$tiny" ] && python3 -c "import numpy, gguf" 2>/dev/null; then
    python3 "$here/tools/make_tiny.py" "$out/tiny.gguf" 1 > /dev/null && tiny=$out/tiny.gguf
fi
tiny_logits=""; tiny_sha=""
if [ -f "$tiny" ]; then
    tiny_sha=$(sum "$tiny")
    if [ "$tiny_sha" != "$(pin tiny_file)" ]; then
        note SKIP "synthetic model: $tiny is not the pinned file ($tiny_sha); take tiny.gguf from the release"
    else
        ok=1
        for b in ref $be; do
            [ "$b" = ref ] || [ -n "$extra" ] || continue
            d=$("$out/m2" --backend $b --threads 1 --ids "$here/fixtures/tiny.ids" "$tiny" | awk '/^logits digest/ {print $3}')
            [ "$d" = "$(pin tiny_logits)" ] || { note FAIL "synthetic model ($b) gave $d, pinned $(pin tiny_logits)"; ok=0; }
            tiny_logits=$d
        done
        d=$("$out/m2" --backend $be --threads $threads --prefill --ids "$here/fixtures/tiny.ids" "$tiny" | awk '/^logits digest/ {print $3}')
        [ "$d" = "$(pin tiny_logits)" ] || { note FAIL "synthetic model, prompt fed layer by layer, gave $d"; ok=0; }
        awk '{for (i = 1; i <= NF && n < 5; i++) {print $i; n++}}' "$here/fixtures/tiny.ids" > "$out/start.ids"
        "$out/m2" --backend ref --ids "$out/start.ids" --last --greedy 7 "$tiny" > "$out/greedy.log"
        awk '/^pos / {print $7}' "$out/greedy.log" > "$out/want.ids"
        head -1 "$out/want.ids" > "$out/first.ids"
        build_ask -DDF_SCALAR "$here/src/df_ref.c"
        check_ask 1 ref
        if [ -n "$extra" ]; then
            build_ask $fl "$extra"
            check_ask 1 "$be"
        fi
        [ $ok = 1 ] && note PASS "synthetic model: logits digest $tiny_logits (token by token and layer by layer)"
    fi
else
    note SKIP "synthetic model: no tiny.gguf (take it from the release, or install numpy and gguf for python3)"
fi

# ---- 2b. edition 3 synthetic model: tiny_gt.gguf (and tiny_gt_e2.gguf, tiny_gt_e4.gguf) in front of tiny.gguf ----
gt_logits=""; gt_e2_logits=""; gt_e4_logits=""; gt_refused=0
gtf=$here/fixtures/tiny_gt.gguf; gte=$here/fixtures/tiny_gt_e2.gguf; gt4=$here/fixtures/tiny_gt_e4.gguf
if [ -f "$tiny" ] && [ "$tiny_sha" = "$(pin tiny_file)" ]; then
    if [ "$(sum "$gtf")" != "$(pin tiny_gt_file)" ] || [ "$(sum "$gte")" != "$(pin tiny_gt_e2_file)" ] || [ "$(sum "$gt4")" != "$(pin tiny_gt_e4_file)" ]; then
        note FAIL "edition 3 synthetic model: fixtures/tiny_gt*.gguf are not the pinned files"
    else
        ok=1
        for b in ref $be; do
            [ "$b" = ref ] || [ -n "$extra" ] || continue
            d=$("$out/m2" --backend $b --threads 1 --ids "$here/fixtures/tiny.ids" "$gtf" "$tiny" | awk '/^logits digest/ {print $3}')
            [ "$d" = "$(pin tiny_gt_logits)" ] || { note FAIL "edition 3 synthetic model ($b) gave $d, pinned $(pin tiny_gt_logits)"; ok=0; }
            gt_logits=$d
        done
        d=$("$out/m2" --backend $be --threads $threads --prefill --ids "$here/fixtures/tiny.ids" "$gtf" "$tiny" | awk '/^logits digest/ {print $3}')
        [ "$d" = "$(pin tiny_gt_logits)" ] || { note FAIL "edition 3 synthetic model, prompt fed layer by layer, gave $d"; ok=0; }
        gt_e2_logits=$("$out/m2" --backend $be --threads $threads --ids "$here/fixtures/tiny.ids" "$gte" "$gtf" "$tiny" | awk '/^logits digest/ {print $3}')
        [ "$gt_e2_logits" = "$(pin tiny_gt_e2_logits)" ] || { note FAIL "edition 3 synthetic model, GT2_E128 table, gave $gt_e2_logits"; ok=0; }
        gt_e4_logits=$("$out/m2" --backend $be --threads $threads --ids "$here/fixtures/tiny.ids" "$gt4" "$gtf" "$tiny" | awk '/^logits digest/ {print $3}')
        [ "$gt_e4_logits" = "$(pin tiny_gt_e4_logits)" ] || { note FAIL "edition 3 synthetic model, GT4_E128 table, gave $gt_e4_logits"; ok=0; }
        [ $ok = 1 ] && note PASS "edition 3 synthetic model: logits digest $gt_logits (token by token and layer by layer), $gt_e2_logits (GT2_E128 table), $gt_e4_logits (GT4_E128 table)"
        # L-8b: every case of fixtures/tiny_gt.refuse is a byte patch of tiny_gt.gguf that the loader must refuse, with its reason
        n_case=0
        { sed "s#^#tiny_gt.gguf #" "$here/fixtures/tiny_gt.refuse"; sed "s#^#tiny_gt_e4.gguf #" "$here/fixtures/tiny_gt_e4.refuse"; } > "$out/refuse.cases"
        while read -r rfile name off bytes want; do
            n_case=$((n_case + 1))
            cp "$here/fixtures/$rfile" "$out/refuse.gguf"
            i=0
            for v in $(echo "$bytes" | tr ',' ' '); do
                printf "\\$(printf '%03o' "$v")" | dd of="$out/refuse.gguf" bs=1 seek=$((off + i)) conv=notrunc 2>/dev/null
                i=$((i + 1))
            done
            rest=$tiny; [ "$rfile" = tiny_gt.gguf ] || rest="$gtf $tiny"      # a table file goes in front of the experts
            if "$out/m2" --backend ref --threads 1 --ids "$here/fixtures/tiny.ids" "$out/refuse.gguf" $rest > /dev/null 2> "$out/refuse.err"; then
                note FAIL "edition 3 refusal $name: the loader accepted the file"
            elif grep -Fq "$want" "$out/refuse.err"; then gt_refused=$((gt_refused + 1))
            else note FAIL "edition 3 refusal $name: $(head -1 "$out/refuse.err"), not '$want'"; fi
        done < "$out/refuse.cases"
        [ "$(sum "$here/fixtures/tiny_gt.refuse")" = "$(pin tiny_gt_refuse)" ] || note FAIL "fixtures/tiny_gt.refuse is not the pinned file"
        [ "$(sum "$here/fixtures/tiny_gt_e4.refuse")" = "$(pin tiny_gt_e4_refuse)" ] || note FAIL "fixtures/tiny_gt_e4.refuse is not the pinned file"
        [ $gt_refused = $n_case ] && note PASS "edition 3 refusals: $gt_refused of $n_case patched files refused with their reason"
    fi
fi

# ---- 2c. MTP synthetic model: tiny_mtp.gguf (layer 8 = the MTP block) in front of tiny.gguf ----
# 20 prompt ids and 40 greedy tokens. df_generate with the block's own drafts, and with drafts that are
# the greedy tokens with every fifth one wrong (--oracle: each pass keeps 0 .. D drafts and rolls back
# the rest), must give the tokens and the logits of plain steps. The drafts' logits (draft digest) of two
# runs are kept for the card.
mtp_logits=""; mtp_d3=""; mtp_d3o=""; smp_logits=""; smp_d3=""; smp_d3o=""
smp="--temp 0.6 --top-k 20 --top-p 0.95 --seed 7"
mtpf=$here/fixtures/tiny_mtp.gguf
if [ -f "$tiny" ] && [ "$tiny_sha" = "$(pin tiny_file)" ]; then
    if [ "$(sum "$mtpf")" != "$(pin tiny_mtp_file)" ]; then
        note FAIL "MTP synthetic model: fixtures/tiny_mtp.gguf is not the pinned file"
    else
        ok=1
        awk '{for (i = 1; i <= NF; i++) {print $i; if (++n == 20) exit}}' "$here/fixtures/tiny.ids" > "$out/mtp.ids"
        "$out/m2" --backend $be --ids "$out/mtp.ids" --greedy 40 "$mtpf" "$tiny" > "$out/mtp-plain.log"
        mtp_logits=$(awk '/^logits digest/ {print $3}' "$out/mtp-plain.log")
        [ "$mtp_logits" = "$(pin tiny_mtp_logits)" ] || { note FAIL "MTP synthetic model, plain steps, gave $mtp_logits, pinned $(pin tiny_mtp_logits)"; ok=0; }
        awk '/^pos / {print $7}' "$out/mtp-plain.log" > "$out/mtp-oracle.ids"
        for run in "--mtp 3" "--mtp 1 --oracle $out/mtp-oracle.ids" "--mtp 3 --oracle $out/mtp-oracle.ids" "--mtp 7 --oracle $out/mtp-oracle.ids --prefill" "--mtp 3 --oracle $out/mtp-oracle.ids --backend ref --threads $threads"; do
            "$out/m2" --backend $be --ids "$out/mtp.ids" --greedy 40 $run "$mtpf" "$tiny" > "$out/mtp-run.log"
            d=$(awk '/^logits digest/ {print $3}' "$out/mtp-run.log")
            [ "$d" = "$mtp_logits" ] || { note FAIL "MTP synthetic model, $run, gave $d"; ok=0; }
            case "$run" in
                "--mtp 3") mtp_d3=$(awk '/^draft digest/ {print $3}' "$out/mtp-run.log") ;;
                "--mtp 3 --oracle $out/mtp-oracle.ids") mtp_d3o=$(awk '/^draft digest/ {print $3}' "$out/mtp-run.log") ;;
            esac
        done
        [ $ok = 1 ] && note PASS "MTP synthetic model: logits digest $mtp_logits, plain steps and df_generate with drafts (D 1, 3, 7; kept and rolled back)"
        # sampling (L-7, draft): the same 40 tokens drawn by df_sample; each draw is keyed on its position, so
        # drafts (the block's own, or the drawn tokens with every fifth one wrong) change no token and no byte
        ok=1
        "$out/m2" --backend $be --ids "$out/mtp.ids" --greedy 40 $smp --logits "$out/smp.bin" "$mtpf" "$tiny" > "$out/smp-plain.log"
        smp_logits=$(awk '/^logits digest/ {print $3}' "$out/smp-plain.log")
        [ "$smp_logits" = "$(pin tiny_mtp_sample_logits)" ] || { note FAIL "sampling, plain steps, gave $smp_logits, pinned $(pin tiny_mtp_sample_logits)"; ok=0; }
        smp_witness=""
        if python3 -c "import numpy" 2>/dev/null; then       # a second implementation from the law's words
            smp_witness=$(python3 "$here/tools/check_sample.py" "$out/smp-plain.log" "$out/smp.bin" 512 7 0.6 20 0.95 41 2>&1) ||
                { note FAIL "sampling: $smp_witness"; ok=0; }
            smp_witness="; $smp_witness"
        else
            note SKIP "sampling: the Python witness (tools/check_sample.py) needs numpy for python3"
        fi
        awk '/^pos / {print $7}' "$out/smp-plain.log" > "$out/smp-oracle.ids"
        cmp -s "$out/smp-oracle.ids" "$out/mtp-oracle.ids" && { note FAIL "sampling drew the greedy tokens"; ok=0; }
        for run in "--mtp 3" "--mtp 3 --oracle $out/smp-oracle.ids" "--mtp 7 --oracle $out/smp-oracle.ids --prefill" "--mtp 1 --oracle $out/smp-oracle.ids --backend ref --threads $threads"; do
            "$out/m2" --backend $be --ids "$out/mtp.ids" --greedy 40 $smp $run "$mtpf" "$tiny" > "$out/smp-run.log"
            d=$(awk '/^logits digest/ {print $3}' "$out/smp-run.log")
            [ "$d" = "$smp_logits" ] || { note FAIL "sampling, $run, gave $d"; ok=0; }
            case "$run" in
                "--mtp 3") smp_d3=$(awk '/^draft digest/ {print $3}' "$out/smp-run.log")      # the block's drafts, drawn with their own keys
                    [ "$smp_d3" = "$(pin tiny_mtp_sample_drafts)" ] || { note FAIL "sampling: draft digest $smp_d3, pinned $(pin tiny_mtp_sample_drafts)"; ok=0; } ;;
                "--mtp 3 --oracle $out/smp-oracle.ids") smp_d3o=$(awk '/^draft digest/ {print $3}' "$out/smp-run.log")
                    [ "$(awk '/^mtp 3:/ {print $8}' "$out/smp-run.log")" -gt 0 ] || { note FAIL "sampling: no oracle draft was kept"; ok=0; } ;;
            esac
        done
        for g in "--temp 0 --seed 9" "--temp 0.6 --top-k 1 --seed 9 --mtp 3"; do
            "$out/m2" --backend $be --ids "$out/mtp.ids" --greedy 40 $g "$mtpf" "$tiny" > "$out/smp-t0.log"
            [ "$(awk '/^logits digest/ {print $3}' "$out/smp-t0.log")" = "$mtp_logits" ] || { note FAIL "sampling: $g is not the argmax"; ok=0; }
        done
        [ $ok = 1 ] && note PASS "sampling: logits digest $smp_logits ($smp), plain steps and df_generate with drafts (D 1, 3, 7; kept and rolled back); temp 0 and top-k 1 are the argmax$smp_witness" || smp_logits=""
    fi
fi

# ---- 2c'. picture cells: fixtures/pic.script (text, a 5 x 3 picture, text, a 2 x 4 picture, text) ----
# Picture rows in place of token embeddings at M-RoPE positions [t, y, x] (VISION.md, trunk side). Token by token
# and layer by layer, ref and this machine's kernels, the MTP block on, a stash taken after each picture and
# restored into a reset context, and greedy tokens with drafts after the script: one digest.
pic_logits=""
if [ -f "$tiny" ] && [ "$tiny_sha" = "$(pin tiny_file)" ] && [ "$(sum "$mtpf")" = "$(pin tiny_mtp_file)" ]; then
    $cc $base $fl $omp "$here/src/m2pic.c" $fwd $extra -lm -o "$out/m2pic"
    ok=1; ps="$here/fixtures/pic.script"
    pic_logits=$("$out/m2pic" --backend $be --script "$ps" "$tiny" | awk '/logits digest/ {print $NF}')
    [ "$pic_logits" = "$(pin tiny_pic_logits)" ] || { note FAIL "picture cells gave $pic_logits, pinned $(pin tiny_pic_logits)"; ok=0; }
    for run in "--backend ref" "--prefill" "--threads $threads --prefill" "--mtp" "--stash 3" "--stash 7 --prefill --mtp"; do
        # shellcheck disable=SC2086
        "$out/m2pic" --backend $be $run --script "$ps" "$mtpf" "$tiny" > "$out/pic-run.log" 2>&1 || ok=0
        d=$(awk '/logits digest/ {print $NF}' "$out/pic-run.log")
        [ "$d" = "$pic_logits" ] && ! grep -q DIFFER "$out/pic-run.log" || { cat "$out/pic-run.log"; note FAIL "picture cells, $run, gave $d"; ok=0; }
    done
    for run in "--gen 12 0" "--mtp --gen 12 3" "--mtp --prefill --gen 12 7"; do
        # shellcheck disable=SC2086
        d=$("$out/m2pic" --backend $be $run --script "$ps" "$mtpf" "$tiny" | awk '/logits digest/ {print $NF}')
        [ "$d" = "$(pin tiny_pic_gen)" ] || { note FAIL "picture cells then greedy, $run, gave $d, pinned $(pin tiny_pic_gen)"; ok=0; }
    done
    [ $ok = 1 ] && note PASS "picture cells: logits digest $pic_logits (steps and layer by layer, MTP on, stash after each picture, then greedy with D 0, 3, 7)"
    # the run layer (chat and serve): pictures among prompt ids, kept, rewound and stashed by their keys
    $cc $base $fl $omp "$here/src/runpic.c" "$here/src/df_run.c" $fwd $extra -lm -o "$out/runpic"
    "$out/runpic" --target "$threads" "$tiny" > "$out/runpic.log" 2>&1 &&
        note PASS "pictures in the run layer: $(grep -c '^PASS' "$out/runpic.log") prompts reuse, rewind and stash by picture key, each as if alone" ||
        { grep '^FAIL' "$out/runpic.log" || tail -3 "$out/runpic.log"; note FAIL "pictures in the run layer (log: $out/runpic.log)"; }
fi

# ---- 2d. converter: gtcal table (C) writes the n-gram table bytes of tools/quant_gt.py table (numpy) ----
# A seeded Q8_0 table of 20,000 rows of 128 (one all-zero row), converted to GT1, GT2 and GT4_E128 both ways.
if python3 -c "import numpy" 2>/dev/null; then
    $cc $base $fl $omp "$here/src/gtcal.c" $fwd $extra -lm -o "$out/gtcal-cpu"
    python3 -c 'import sys, numpy as np; sys.path.insert(0, sys.argv[1]); import gguf_lite as G
r = np.random.default_rng(1); x = r.standard_normal((20000, 4, 32)) * np.exp(r.normal(-4, 1.5, (20000, 4, 1))); x[0] = 0
d = (np.abs(x).max(-1, keepdims=True) / 127).astype(np.float16); df = d.astype(np.float32)
q = np.clip(np.rint(np.where(df > 0, x / np.where(df > 0, df, 1), 0)), -127, 127).astype(np.int8)
G.Writer(sys.argv[2], 64).tensor("per_layer_token_embd.weight", [128, 20000], 8, np.concatenate([d.view(np.uint8), q.view(np.uint8)], -1).tobytes()).close()' \
        "$here/tools" "$out/q8-table.gguf"
    ok=1
    for t in 1003 1004 1005; do
        python3 "$here/tools/quant_gt.py" table --type $t --threads 2 --model /dev/null --source-sha256 0 \
            --table "$out/q8-table.gguf" --out "$out/table-py.$t" > "$out/table-py.$t.log" 2>&1 &&
        python3 "$here/tools/quant_gt.py" table --type $t --threads 2 --gtcal "$out/gtcal-cpu" --model /dev/null --source-sha256 0 \
            --table "$out/q8-table.gguf" --out "$out/table-c.$t" > "$out/table-c.$t.log" 2>&1 &&
        cmp -s "$out/table-py.$t" "$out/table-c.$t" || ok=0
    done
    [ $ok = 1 ] && note PASS "converter: gtcal table writes the bytes of quant_gt.py table (GT1, GT2 and GT4_E128, 20,000 rows)" ||
        note FAIL "converter: gtcal table and quant_gt.py table differ (see $out/table-*.log)"
else
    note SKIP "converter: no numpy for python3"
fi

# ---- 2e. mods (L-9): fixtures/*.mod.dpf in front of tiny_gt.gguf and tiny.gguf (tools/make_tiny_mod.py) ----
# Splice mods whose experts cannot enter (down all zero and margins +inf; margins 1e6) give the base's logits
# with no entry. in.mod.dpf (margins 0), patch.mod.dpf, and the two mounted together each give one digest,
# scalar (1 thread, steps) and AVX2 (1 thread, steps; all threads, layer by layer). patch.mod.dpf gives the logits of
# copies of the base files with its bytes written in (mod_patch.equiv), and with in.mod.dpf in front of
# those copies the logits of the two mounted together. scales.mod.dpf (new block scales for whole base experts,
# and one whole expert) gives the logits of scales_patch.mod.dpf, which holds those experts whole with the scales
# written in, and one digest with patch.mod.dpf in either order. Every case of mod.refuse and the whole-set
# cases are refused with their reason.
mx=$here/fixtures; mod_in=""; mod_patch=""; mod_mix=""; mod_scales=""; mod_refused=0
if [ -n "$gt_logits" ]; then
    ok=1
    for f in birth in out patch wrongtype scales scales_patch scales_iq scales_nodown scales_noids; do
        [ "$(sum "$mx/$f.mod.dpf")" = "$(pin "mod_${f}_file")" ] || { note FAIL "fixtures/$f.mod.dpf is not the pinned file"; ok=0; }
    done
    [ "$(sum "$here/fixtures/mod.refuse")" = "$(pin mod_refuse)" ] && [ "$(sum "$here/fixtures/mod_patch.equiv")" = "$(pin mod_equiv)" ] ||
        { note FAIL "fixtures/mod.refuse or mod_patch.equiv is not the pinned file"; ok=0; }
fi
if [ -n "$gt_logits" ] && [ $ok = 1 ]; then
    mrun() { "$out/m2" --ids "$mx/tiny.ids" "$@" > "$out/mod.log" 2>&1; awk '/^logits digest/ {print $3}' "$out/mod.log"; }
    ents() { awk '/^mods / {print $NF}' "$out/mod.log"; }
    for f in birth out; do
        d=$(mrun --backend $be --threads $threads "$mx/$f.mod.dpf" "$gtf" "$tiny")
        [ "$d" = "$gt_logits" ] && [ "$(ents)" = 0 ] || { note FAIL "$f gave $d with $(ents) entries; the base gives $gt_logits"; ok=0; }
    done
    for run in "--backend ref --threads 1" "--backend $be --threads 1" "--backend $be --threads $threads --prefill"; do
        mod_in=$(mrun $run "$mx/in.mod.dpf" "$gtf" "$tiny"); e=$(ents)
        [ "$mod_in" = "$(pin mod_in_logits)" ] && [ "$e" = "$(pin mod_in_entries)" ] || { note FAIL "in.mod.dpf ($run) gave $mod_in with $e entries"; ok=0; }
        mod_patch=$(mrun $run "$mx/patch.mod.dpf" "$gtf" "$tiny")
        [ "$mod_patch" = "$(pin mod_patch_logits)" ] || { note FAIL "patch.mod.dpf ($run) gave $mod_patch"; ok=0; }
        mod_mix=$(mrun $run "$mx/in.mod.dpf" "$mx/patch.mod.dpf" "$gtf" "$tiny")
        [ "$mod_mix" = "$(pin mod_mix_logits)" ] || { note FAIL "in.mod.dpf and patch.mod.dpf ($run) gave $mod_mix"; ok=0; }
        mod_scales=$(mrun $run "$mx/scales.mod.dpf" "$gtf" "$tiny")
        [ "$mod_scales" = "$(pin mod_scales_logits)" ] || { note FAIL "scales.mod.dpf ($run) gave $mod_scales"; ok=0; }
        d=$(mrun $run "$mx/scales_patch.mod.dpf" "$gtf" "$tiny")
        [ "$d" = "$mod_scales" ] || { note FAIL "scales_patch.mod.dpf ($run) gave $d, scales.mod.dpf $mod_scales"; ok=0; }
        for set in "scales patch" "patch scales"; do
            d=$(mrun $run "$mx/${set% *}.mod.dpf" "$mx/${set#* }.mod.dpf" "$gtf" "$tiny")
            [ "$d" = "$(pin mod_scales_mix_logits)" ] || { note FAIL "$set mods ($run) gave $d"; ok=0; }
        done
    done
    cp "$gtf" "$out/gt-patched.gguf"; cp "$tiny" "$out/tiny-patched.gguf"
    while read -r tgt at mo n; do
        [ "$tgt" = tiny_gt.gguf ] && f=$out/gt-patched.gguf || f=$out/tiny-patched.gguf
        dd if="$mx/patch.mod.dpf" bs=32 skip=$((mo / 32)) count=$((n / 32)) 2>/dev/null | dd of="$f" bs=32 seek=$((at / 32)) conv=notrunc 2>/dev/null
    done < "$mx/mod_patch.equiv"
    d=$(mrun --backend $be --threads $threads "$out/gt-patched.gguf" "$out/tiny-patched.gguf")
    [ "$d" = "$(pin mod_patch_logits)" ] || { note FAIL "the base files with patch.mod.dpf's bytes written in gave $d"; ok=0; }
    d=$(mrun --backend $be --threads $threads --allow-base-mismatch "$mx/in.mod.dpf" "$out/gt-patched.gguf" "$out/tiny-patched.gguf")
    [ "$d" = "$(pin mod_mix_logits)" ] || { note FAIL "in.mod.dpf on the patched base files gave $d"; ok=0; }
    [ $ok = 1 ] && note PASS "mods: no entry gives the base's logits; splice $mod_in ($(pin mod_in_entries) entries), patch $mod_patch (equal to the patched files), both $mod_mix; scales $mod_scales (equal to the whole experts), with the patch $(pin mod_scales_mix_logits)"
    n_case=0
    while read -r rfile name off bytes want; do
        n_case=$((n_case + 1))
        cp "$mx/$rfile" "$out/refuse.gguf"
        i=0
        for v in $(echo "$bytes" | tr ',' ' '); do
            printf "\\$(printf '%03o' "$v")" | dd of="$out/refuse.gguf" bs=1 seek=$((off + i)) conv=notrunc 2>/dev/null
            i=$((i + 1))
        done
        if "$out/m2" --backend ref --threads 1 --ids "$mx/tiny.ids" "$out/refuse.gguf" "$gtf" "$tiny" > /dev/null 2> "$out/refuse.err"; then
            note FAIL "mod refusal $name: the loader accepted the file"
        elif grep -Fq "$want" "$out/refuse.err"; then mod_refused=$((mod_refused + 1))
        else note FAIL "mod refusal $name: $(head -1 "$out/refuse.err"), not '$want'"; fi
    done < "$mx/mod.refuse"
    # whole sets: gt and tiny are the two base files, a flag passes through, a name is a fixture
    for c in "wrongtype.mod.dpf gt tiny|a patch type differs from the base bank's" "patch.mod.dpf patch.mod.dpf gt tiny|is patched by two mods" \
             "in.mod.dpf|no model file, only mods" "in.mod.dpf tiny|is not the base file's SHA-256" \
             "gt in.mod.dpf tiny|a mod comes before the model's files" "--allow-base-mismatch in.mod.dpf tiny|a splice mod needs an edition 3 base" \
             "scales_iq.mod.dpf gt tiny|scales need GT1_XS or GT2_XS banks" "scales.mod.dpf scales.mod.dpf gt tiny|is patched by two mods" \
             "scales_nodown.mod.dpf gt tiny|K outside 1 .. 256" "scales_noids.mod.dpf gt tiny|scales without scale_ids"; do
        n_case=$((n_case + 1)); files=""
        for f in ${c%%|*}; do
            case $f in gt) files="$files $gtf" ;; tiny) files="$files $tiny" ;; --*) files="$files $f" ;; *) files="$files $mx/$f" ;; esac
        done
        if "$out/m2" --backend ref --threads 1 --ids "$mx/tiny.ids" $files > /dev/null 2> "$out/refuse.err"; then
            note FAIL "mod refusal ${c%%|*}: the loader accepted the set"
        elif grep -Fq "${c#*|}" "$out/refuse.err"; then mod_refused=$((mod_refused + 1))
        else note FAIL "mod refusal ${c%%|*}: $(head -1 "$out/refuse.err"), not '${c#*|}'"; fi
    done
    [ $mod_refused = $n_case ] && note PASS "mod refusals: $mod_refused of $n_case patched files and sets refused with their reason"
    [ -x "$out/generate" ] && check_replay $threads "$be"
elif [ -z "$gt_logits" ]; then
    note SKIP "mods: the edition 3 synthetic model did not run"
fi

# ---- 2f. datum (chat and serve): one context across prompts, JSON mode, the server's APIs ----
$cc -std=c17 -O2 -Wall -Wextra -I"$here/src" "$here/src/json_test.c" "$here/src/df_grammar.c" "$here/src/df_chat.c" "$here/src/df_json.c" \
    "$here/src/df_tok.c" "$here/src/df_gguf.c" -lm -o "$out/json_test"
r=$("$out/json_test" | tail -1) && note PASS "JSON mode: $r" || note FAIL "JSON mode: $r"
# Prompts of the synthetic model's ids on one context: a prompt, its extension, a branch from its middle,
# the prompt again, another, the extension extended; then two long ones by turns (the stash). Each answer
# must equal the one generate gives the line alone.
check_feed() {
    "$1" feed --max 8 --keep "$3" --stash-mb "$4" "$2" "$tiny" < "$out/feed.ids" > "$out/feed.got" 2> /dev/null &&
    cmp -s "$out/feed.got" "$out/feed.want"
}
# The store: the same prompts with the stash off and conversations set aside on disk, in two processes (the
# second finds the first's files), then with one file's state changed by a bit (refused by its digest, fed again).
check_store() {
    rm -rf "$out/store"
    for run in 1 2 3; do
        [ $run = 3 ] && python3 -c "import sys,glob; p=sorted(glob.glob(sys.argv[1]+'/*.dst'))[0]; b=bytearray(open(p,'rb').read()); b[-100]^=1; open(p,'wb').write(b)" "$out/store"
        "$1" feed --max 8 --keep 8 --stash-mb 0 --store "$out/store" --store-mb 64 "$2" "$tiny" < "$out/feed.ids" > "$out/feed.got" 2> "$out/store-$run.log" &&
            cmp -s "$out/feed.got" "$out/feed.want" || return 1
    done
    grep -q 'from the store' "$out/store-2.log" && grep -q 'do not match its digest' "$out/store-3.log"
}
if [ -n "$tiny_logits" ]; then
    awk '{for (i = 1; i <= NF; i++) a[n++] = $i} END {
        line(0, 40); line2(0, 40, 40, 20); line2(0, 25, 60, 31); line(0, 40); line(100, 51); line2(0, 40, 40, 31)
        line(0, 200); line2(100, 200, 0, 30); line(0, 200); line2(100, 200, 0, 30); line(0, 200) }
        function line(f, k,  i) { for (i = 0; i < k; i++) printf "%s%s", a[(f + i) % n], (i + 1 < k ? " " : "\n") }
        function line2(f, k, g, m,  i) { for (i = 0; i < k; i++) printf "%s ", a[(f + i) % n]; line(g, m) }' "$here/fixtures/tiny.ids" > "$out/feed.ids"
    "$out/generate" 1 0 8 999 998 "$tiny" < "$out/feed.ids" > "$out/feed.want" 2> /dev/null
    save_be=$card_be; card_be=""; build_datum; datum_cpu=$bin; card_be=$save_be
    check_feed "$datum_cpu" 1 8 64 && check_feed "$datum_cpu" "$threads" 1 0 &&
        note PASS "datum: $(wc -l < "$out/feed.ids" | tr -d ' ') prompts on one context (checkpoints, rewinds, the stash), each answered as if alone ($be)" ||
        note FAIL "datum: prompts on one context differ from each alone ($be; $out/feed.got)"
    check_store "$datum_cpu" "$threads" &&
        note PASS "datum: the store, the same prompts from files set aside by an earlier process, a changed file refused by its digest ($be)" ||
        note FAIL "datum: the store ($be; $out/store-*.log)"
    if python3 -c "import json" 2>/dev/null && python3 "$here/tools/make_tiny_chat.py" "$tiny" "$here/README.md" "$out/tiny_chat.gguf"; then
        if python3 "$here/tools/check_serve.py" "$datum_cpu" "$threads" "$out/tiny_chat.gguf" > "$out/serve-cpu.log" 2>&1; then
            note PASS "datum serve on the synthetic chat model ($be): $(grep -c '^PASS' "$out/serve-cpu.log") checks of the OpenAI and Ollama APIs"
        else
            grep '^FAIL' "$out/serve-cpu.log" || true; note FAIL "datum serve ($be; log: $out/serve-cpu.log)"
        fi
        if [ -n "${VISION:-}" ] && [ "$(sum "$VISION")" = "$(pin vis_file)" ] &&
           python3 "$here/tools/make_tiny_chat.py" "$tiny" "$here/README.md" "$out/tiny_chat_vis.gguf" --vision; then
            # an Ollama message's images, then an OpenAI image_url part: the prompt ids with each picture's rows
            python3 -c 'import base64, json, sys; b = base64.b64encode(open(sys.argv[1], "rb").read()).decode()
print(json.dumps({"messages": [{"role": "user", "content": "Describe.", "images": [b]}, {"role": "assistant", "content": "A picture."},
    {"role": "user", "content": [{"type": "image_url", "image_url": "data:image/jpeg;base64," + b}, {"type": "text", "text": "again"}]}]}))' \
                "$here/fixtures/vis.jpg" > "$out/pic-request.json"
            d=$("$datum_cpu" ids --mmproj "$VISION" 1 "$out/tiny_chat_vis.gguf" < "$out/pic-request.json" | (sha256sum 2>/dev/null || shasum -a 256) | awk '{print $1}')
            [ "$d" = "$(pin tiny_vis_ids)" ] && note PASS "datum: picture parts render as vision_start, one image_pad a row, vision_end (Ollama images and image_url)" ||
                note FAIL "datum: picture request ids gave $d, pinned $(pin tiny_vis_ids)"
        fi
        if [ -n "${ENCODER:-}" ]; then
            python3 "$here/tools/check_chat.py" "$ENCODER" "$datum_cpu" "$out/tiny_chat.gguf" > "$out/chat.log" 2>&1 &&
                note PASS "datum: $(tail -1 "$out/chat.log" | sed 's/^PASS //')" || { grep '^FAIL' "$out/chat.log" || true; note FAIL "datum: chat rendering (log: $out/chat.log)"; }
        else
            note SKIP "datum: chat rendering vs the upstream encoder (set ENCODER to encoding_qwen4.py of Qwen/Qwen4-35B-A3B)"
        fi
    else
        note SKIP "datum serve: no python3"
    fi
else
    note SKIP "datum: needs the synthetic model"
fi

# ---- 3. card ----
ptx=$here/ptx/df_fwd.ptx; metal=$here/src/df_metal.metal
ptx_sha=$(sum "$ptx"); ptx80_sha=$(sum "$here/ptx/df_fwd80.ptx"); metal_sha=$(sum "$metal")
device=""; card_logits=""; card_root=""; tensor=""; prefill_root=""; kern_arg=""; kern_sha=""; kern_file=""; card_gt=""; card_mtp=""; card_smp=""
[ "$ptx_sha" = "$(pin ptx_fwd)" ] || note FAIL "ptx/df_fwd.ptx is $ptx_sha, pinned $(pin ptx_fwd)"
[ "$ptx80_sha" = "$(pin ptx_fwd80)" ] || note FAIL "ptx/df_fwd80.ptx is $ptx80_sha, pinned $(pin ptx_fwd80)"
[ "$(sum "$here/ptx/df_vis.ptx")" = "$(pin ptx_vis)" ] || note FAIL "ptx/df_vis.ptx is $(sum "$here/ptx/df_vis.ptx"), pinned $(pin ptx_vis)"
[ "$metal_sha" = "$(pin metal_fwd)" ] || note FAIL "src/df_metal.metal is $metal_sha, pinned $(pin metal_fwd)"
[ "$(sum "$here/src/df_vis.metal")" = "$(pin metal_vis)" ] || note FAIL "src/df_vis.metal is $(sum "$here/src/df_vis.metal"), pinned $(pin metal_vis)"
check_card() {
    log=$1; shift
    "$out/m3" $kern_arg "$kern_file" --ids "$here/fixtures/tiny.ids" --grid --check ref "$@" "$tiny" > "$log" 2>&1 &&
        grep -Fq ", ptx $kern_sha" "$log" &&
        grep -q "^check: the card's bytes equal the CPU's" "$log" &&
        [ "$(awk '/^logits digest/ {print $3}' "$log")" = "$(pin tiny_logits)" ] &&
        [ "$(awk '/^grid root/ {print $3}' "$log")" = "$(pin tiny_root)" ]
}
# edition 3: tiny_gt.gguf in front of tiny.gguf, every layer and the logits against the CPU
check_card_gt() {
    log=$1; shift
    "$out/m3" $kern_arg "$kern_file" --ids "$here/fixtures/tiny.ids" --grid --check ref "$@" "$gtf" "$tiny" > "$log" 2>&1 &&
        grep -Fq ", ptx $kern_sha" "$log" &&
        grep -q "^check: the card's bytes equal the CPU's" "$log" &&
        [ "$(awk '/^logits digest/ {print $3}' "$log")" = "$(pin tiny_gt_logits)" ] &&
        [ "$(awk '/^grid root/ {print $3}' "$log")" = "$(pin tiny_gt_root)" ]
}
# mods (L-9, CUDA and Metal): patch.mod.dpf in front of tiny_gt.gguf and tiny.gguf, every layer and the logits against the CPU
check_card_mod() {
    log=$1; shift
    "$out/m3" $kern_arg "$kern_file" --ids "$here/fixtures/tiny.ids" --grid --check ref "$@" "$mx/patch.mod.dpf" "$gtf" "$tiny" > "$log" 2>&1 &&
        grep -Fq ", ptx $kern_sha" "$log" &&
        grep -q "^check: the card's bytes equal the CPU's" "$log" &&
        [ "$(awk '/^logits digest/ {print $3}' "$log")" = "$(pin mod_patch_logits)" ] &&
        [ "$(awk '/^grid root/ {print $3}' "$log")" = "$(pin mod_patch_root)" ]
}
# scales (CUDA and Metal): scales.mod.dpf in front of the same pair; the bank goes up with the records in its copy
check_card_scales() {
    log=$1; shift
    "$out/m3" $kern_arg "$kern_file" --ids "$here/fixtures/tiny.ids" --grid --check ref "$@" "$mx/scales.mod.dpf" "$gtf" "$tiny" > "$log" 2>&1 &&
        grep -Fq ", ptx $kern_sha" "$log" &&
        grep -q "^check: the card's bytes equal the CPU's" "$log" &&
        [ "$(awk '/^logits digest/ {print $3}' "$log")" = "$(pin mod_scales_logits)" ]
}
# a mod the backend cannot run yet is refused by name (arguments: log, reason, mod)
check_card_mod_refused() {
    log=$1; why=$2; shift 2
    ! "$out/m3" $kern_arg "$kern_file" --ids "$here/fixtures/tiny.ids" "$@" "$gtf" "$tiny" > "$log" 2>&1 && grep -Fq "$why" "$log"
}
# MTP (CUDA and Metal): tiny_mtp.gguf in front of tiny.gguf, 40 tokens; the logits must be those of the CPU's plain
# steps and the drafts' logits those of the CPU's run with the same flags (arguments: log, the CPU's logits digest,
# its draft digest, flags)
check_card_mtp() {
    log=$1; lgd=$2; want=$3; shift 3
    "$out/m3" $kern_arg "$kern_file" --ids "$out/mtp.ids" --greedy 40 "$@" "$mtpf" "$tiny" > "$log" 2>&1 &&
        grep -Fq ", ptx $kern_sha" "$log" &&
        [ -n "$lgd" ] && [ "$(awk '/^logits digest/ {print $3}' "$log")" = "$lgd" ] &&
        [ -n "$want" ] && [ "$(awk '/^draft digest/ {print $3}' "$log")" = "$want" ]
}
# converter taps (CUDA): gtcal tap-card's records equal gtcal tap's, 9 sequences of 32 tokens (arguments: log, layers, batch, files)
check_card_taps() {
    log=$1; layers=$2; batch=$3; shift 3
    "$out/gtcal" tap "$layers" 32 1 "$here/fixtures/tiny.ids" "$@" > "$out/taps-cpu.bin" 2> "$log" &&
        "$out/gtcal" tap-card "$layers" 32 "$batch" "$here/fixtures/tiny.ids" "$ptx" "$@" > "$out/taps-card.bin" 2>> "$log" &&
        cmp "$out/taps-cpu.bin" "$out/taps-card.bin" >> "$log" 2>&1
}
# a test driver on this machine's card: card_bin OUT SOURCES...
card_bin() {
    o=$1; shift
    if [ "$card_be" = metal ]; then
        $cc $base $fl $omp -DDF_METAL "$@" "$here/src/df_metal.m" $fwd $extra -fobjc-arc -framework Foundation -framework Metal -lm -o "$o"
    else
        $cc $base $fl $omp -DDF_CUDA "$@" "$here/src/df_card.c" $fwd $extra -ldl -lm -o "$o"
    fi
}
if [ "$card" = 1 ] && [ -z "$card_be" ]; then
    note FAIL "CARD=1 and no supported GPU (NVIDIA CUDA or Apple Metal) on this machine"
elif [ "$card" = 1 ]; then
    if [ "$card_be" = metal ]; then
        kern_arg="--metal"; kern_file=$metal; kern_sha=$metal_sha
        $cc $base $fl $omp -DDF_METAL "$here/src/m3.c" "$here/src/df_metal.m" $fwd $extra -fobjc-arc -framework Foundation -framework Metal -lm -o "$out/m3"
        [ -n "$tiny_logits" ] && build_ask -DDF_METAL "$here/src/df_metal.m" -fobjc-arc -framework Foundation -framework Metal
    else
        kern_arg="--ptx"; kern_file=$ptx; kern_sha=$ptx_sha
        $cc $base $fl $omp -DDF_CUDA "$here/src/m3.c" "$here/src/df_card.c" $fwd $extra $dl -lm -o "$out/m3"
        [ -n "$tiny_logits" ] && build_ask -DDF_CUDA "$here/src/df_card.c" $dl
    fi
    if [ -n "$tiny_logits" ]; then
        check_ask "$kern_file" card
        [ -n "$gt_logits" ] && [ -f "${mx:-}/patch.mod.dpf" ] && check_replay "$kern_file" card
        build_datum
        check_feed "$bin" "$target" 8 64 && note PASS "datum on the card: prompts on one context (checkpoints, rewinds, the stash), each answered as if alone" ||
            note FAIL "datum on the card: prompts on one context differ from each alone ($out/feed.got)"
        check_store "$bin" "$target" && note PASS "datum on the card: the store, files set aside by an earlier process, a changed file refused" ||
            note FAIL "datum on the card: the store ($out/store-*.log)"
        if [ -f "$out/tiny_chat.gguf" ]; then
            python3 "$here/tools/check_serve.py" "$bin" "$target" "$out/tiny_chat.gguf" > "$out/serve-card.log" 2>&1 &&
                note PASS "datum serve on the card: $(grep -c '^PASS' "$out/serve-card.log") checks of the OpenAI and Ollama APIs" ||
                { grep '^FAIL' "$out/serve-card.log" || true; note FAIL "datum serve on the card (log: $out/serve-card.log)"; }
        fi
        if check_card "$out/card-tiny.log"; then
            note PASS "card: synthetic steps match the CPU at every layer and in the logits"
        else
            tail -5 "$out/card-tiny.log"; note FAIL "card: synthetic steps differ (log: $out/card-tiny.log)"
        fi
        device=$(awk '/^device / {sub(/^device /, ""); sub(/, ptx .*/, ""); print; exit}' "$out/card-tiny.log" | tr -d '"\\')
        card_logits=$(awk '/^logits digest/ {print $3}' "$out/card-tiny.log")
        card_root=$(awk '/^grid root/ {print $3}' "$out/card-tiny.log")
        if check_card "$out/card-prefill.log" --prefill --batch 33; then
            prefill_root=$(awk '/^grid root/ {print $3}' "$out/card-prefill.log")
            tensor=$(awk '/^tensor-core kernels:/ {print $NF}' "$out/card-prefill.log")
            case "$tensor" in
                "$ptx80_sha"|off) note PASS "card ($device): prefill grid root $prefill_root, tensor kernels $tensor" ;;
                *) note FAIL "unexpected tensor module in $out/card-prefill.log" ;;
            esac
        else
            tail -5 "$out/card-prefill.log"; note FAIL "card: synthetic prefill differs (log: $out/card-prefill.log)"
        fi
        if check_card_gt "$out/card-gt.log" && check_card_gt "$out/card-gt-prefill.log" --prefill --batch 33; then
            card_gt=$(awk '/^logits digest/ {print $3}' "$out/card-gt.log")
            note PASS "card: edition 3 synthetic model matches the CPU at every layer and in the logits, step and prefill ($card_gt)"
        else
            note FAIL "card: edition 3 synthetic model differs (logs: $out/card-gt.log, $out/card-gt-prefill.log)"
        fi
        if check_card_mod "$out/card-mod.log" && check_card_mod "$out/card-mod-prefill.log" --prefill --batch 33 &&
           check_card_scales "$out/card-mod-scales.log" && check_card_scales "$out/card-mod-scales-prefill.log" --prefill --batch 33 &&
           check_card_mod_refused "$out/card-mod-splice.log" "a splice mod (L-9) has no card kernels yet" "$mx/in.mod.dpf"; then
            note PASS "card: a patch mod and a scales mod match the CPU at every layer and in the logits, step and prefill; a splice mod is refused by name"
        else
            note FAIL "card: mods (logs: $out/card-mod*.log)"
        fi
        if [ -n "$mtp_logits" ]; then
            if check_card_mtp "$out/card-mtp.log" "$mtp_logits" "$mtp_d3" --mtp 3 &&
               check_card_mtp "$out/card-mtp-oracle.log" "$mtp_logits" "$mtp_d3o" --mtp 3 --oracle "$out/mtp-oracle.ids" --prefill --batch 7 --short 8 --short-kinds 127 --grid --check ref &&
               grep -q "^check: the card's bytes equal the CPU's" "$out/card-mtp-oracle.log"; then
                card_mtp=$mtp_logits
                note PASS "card: MTP synthetic model, the drafts' logits and the tokens equal the CPU's (D 3: the block's drafts; drafts kept and rolled back, prefill)"
            else
                note FAIL "card: MTP synthetic model differs (logs: $out/card-mtp.log, $out/card-mtp-oracle.log)"
            fi
        fi
        if [ -n "$smp_logits" ]; then
            if check_card_mtp "$out/card-smp.log" "$smp_logits" "$smp_d3" $smp --mtp 3 &&
               check_card_mtp "$out/card-smp-oracle.log" "$smp_logits" "$smp_d3o" $smp --mtp 3 --oracle "$out/smp-oracle.ids" --prefill --batch 7 --check ref &&
               grep -q "^check: the card's bytes equal the CPU's" "$out/card-smp-oracle.log"; then
                card_smp=$smp_logits
                note PASS "card: sampling, the drafts' logits and the drawn tokens equal the CPU's (D 3: the block's drafts; drafts kept and rolled back, prefill)"
            else
                note FAIL "card: sampling differs (logs: $out/card-smp.log, $out/card-smp-oracle.log)"
            fi
        fi
        if [ -n "$pic_logits" ]; then
            card_bin "$out/m2pic-card" "$here/src/m2pic.c"
            ok=1; ps="$here/fixtures/pic.script"
            for run in "" "--prefill" "--mtp" "--stash 3" "--stash 7 --prefill --mtp" "--gen 12 0" "--mtp --gen 12 3" "--mtp --prefill --gen 12 7"; do
                case "$run" in *--gen*) want=$(pin tiny_pic_gen) ;; *) want=$pic_logits ;; esac
                # shellcheck disable=SC2086
                "$out/m2pic-card" --card "$mod_file" $run --script "$ps" "$mtpf" "$tiny" > "$out/card-pic.log" 2>&1 || ok=0
                d=$(awk '/logits digest/ {print $NF}' "$out/card-pic.log")
                [ "$d" = "$want" ] && ! grep -q DIFFER "$out/card-pic.log" || { tail -3 "$out/card-pic.log"; note FAIL "card: picture cells, $run, gave $d"; ok=0; }
            done
            card_bin "$out/runpic-card" "$here/src/runpic.c" "$here/src/df_run.c"
            "$out/runpic-card" --target "$mod_file" "$tiny" > "$out/card-runpic.log" 2>&1 || { grep '^FAIL' "$out/card-runpic.log" || tail -3 "$out/card-runpic.log"; note FAIL "card: pictures in the run layer (log: $out/card-runpic.log)"; ok=0; }
            [ $ok = 1 ] && note PASS "card: picture cells equal the CPU's (steps, layer by layer, MTP, stash, greedy with D 0, 3, 7; the run layer's reuse and stash)"
        fi
        if [ "$card_be" = cuda ]; then
            $cc $base $fl $omp -DDF_CUDA "$here/src/gtcal.c" "$here/src/df_card.c" $fwd $extra $dl -lm -o "$out/gtcal"
            if check_card_taps "$out/card-taps.log" 0,3,5 7 "$tiny" &&
               check_card_taps "$out/card-taps-gt.log" 1,2,7 32 "$gtf" "$tiny" &&
               { [ -z "$mtp_logits" ] || check_card_taps "$out/card-taps-mtp.log" 8 7 "$mtpf" "$tiny"; }; then
                note PASS "card: converter taps (gtcal tap-card) equal the CPU's, edition 2, edition 3 and the MTP block"
            else
                note FAIL "card: converter taps differ (logs: $out/card-taps*.log)"
            fi
        fi
    else
        note SKIP "card: synthetic model not run (no tiny.gguf)"
    fi
    if [ -n "${VISION:-}" ] && [ "$vis_sha" = "$(pin vis_file)" ]; then
        if [ "$card_be" = cuda ]; then
            $cc $base $fl $omp -DDF_CUDA "$here/src/vis.c" "$here/src/df_vis.c" "$here/src/df_vis_card.c" "$here/src/df_img.c" \
                "$here/src/df_gguf.c" "$here/src/df_math.c" "$here/src/df_trig.c" $core $extra -ldl -lm -o "$out/vis-card"
            vis_mod=$here/ptx/df_vis.ptx
        else
            $cc $base $fl $omp -DDF_METAL "$here/src/vis.c" "$here/src/df_vis.c" "$here/src/df_vis_metal.m" "$here/src/df_img.c" \
                "$here/src/df_gguf.c" "$here/src/df_math.c" "$here/src/df_trig.c" $core $extra -fobjc-arc -framework Foundation -framework Metal -lm -o "$out/vis-card"
            vis_mod=$here/src/df_vis.metal
        fi
        "$out/vis-card" --threads "$threads" --card "$vis_mod" "$VISION" "$here/fixtures/vis.png" > "$out/vis-card.txt" 2>&1 || true
        d=$(awk '/card digest/ {print $7}' "$out/vis-card.txt")
        if [ "$d" = "$(pin vis_rows)" ] && grep -q "^card against .*: same bytes" "$out/vis-card.txt"; then
            note PASS "card: vision tower ($device): 30 rows of fixtures/vis.png equal the CPU's and the pin"
        else cat "$out/vis-card.txt"; note FAIL "card: vision tower gave $d, pinned $(pin vis_rows)"; fi
    fi
else
    note SKIP "card: no supported GPU on this machine (or CARD=0)"
fi

# ---- 4. real model ----
model_sha=""; table_sha=""; model_logits=""; model_card=""; tok_ids=""; tok_bytes=""
if [ $# -ge 2 ]; then
    echo "hashing $1 and $2 (27 to 42 GB; minutes)"
    model_sha=$(sum "$1"); table_sha=$(sum "$2"); want=""
    if [ "$model_sha" = "$(pin model_file)" ] && [ "$table_sha" = "$(pin table_file)" ]; then want=model_logits
    elif [ "$model_sha" = "$(pin gt_model_file)" ] && [ "$table_sha" = "$(pin gt_table_file)" ]; then want=gt_model_logits
    fi
    if [ -z "$want" ]; then
        note FAIL "model files are not a pinned pair: $model_sha, $table_sha"
    else
        # text in: the ids of every case of fixtures/tok.cases (control tokens off, then on), and the bytes of every token
        build_tok
        [ "$(sum "$here/fixtures/tok.cases")" = "$(pin tok_cases)" ] || note FAIL "fixtures/tok.cases is not the pinned file"
        { "$out/tok" "$1" cases "$here/fixtures/tok.cases" 0 0 && "$out/tok" "$1" cases "$here/fixtures/tok.cases" 0 1; } > "$out/tok-ids.txt" || note FAIL "tokenizer refused the model file"
        "$out/tok" "$1" pieces 1 > "$out/tok-bytes.txt" || true
        tok_ids=$(sum "$out/tok-ids.txt"); tok_bytes=$(sum "$out/tok-bytes.txt")
        if [ -z "$(pin tok_ids)" ]; then note SKIP "tokenizer: no pinned digest yet; this run gave ids $tok_ids, bytes $tok_bytes"
        elif [ "$tok_ids" = "$(pin tok_ids)" ] && [ "$tok_bytes" = "$(pin tok_bytes)" ]; then note PASS "tokenizer: $(wc -l < "$out/tok-ids.txt" | tr -d ' ') text encodings (every case with control tokens off, then on) and $(wc -l < "$out/tok-bytes.txt" | tr -d ' ') tokens to bytes equal the pinned digests"
        else note FAIL "tokenizer gave ids $tok_ids, bytes $tok_bytes; pinned $(pin tok_ids), $(pin tok_bytes)"; fi
        # the chat layout: the pinned question through ask.sh gives the ids of the model file's template rendered by jinja2 and tokenized by stock
        ask_ids=$(OUT="$out/ask" CC=$cc sh "$here/ask.sh" -p "$1" "$(cat "$here/fixtures/model.txt")" 2>/dev/null || true)
        [ "$ask_ids" = "$(cat "$here/fixtures/ask.ids")" ] && note PASS "chat layout: the pinned question gives the pinned $(wc -w < "$here/fixtures/ask.ids" | tr -d ' ') prompt ids" ||
            note FAIL "chat layout: ask.sh -p gave '$ask_ids'"
        model_logits=$("$out/m2" --backend $be --threads $threads --ids "$here/fixtures/model.ids" --greedy 27 "$1" "$2" | tee "$out/model-cpu.log" | awk '/^logits digest/ {print $3}')
        if [ -z "$(pin $want)" ]; then note SKIP "real model on the CPU ($be): no pinned edition 2 digest yet; this run gave $model_logits"
        elif [ "$model_logits" = "$(pin $want)" ]; then note PASS "real model on the CPU ($be): logits digest $model_logits"
        else note FAIL "real model on the CPU gave $model_logits, pinned $(pin $want)"; fi
        if [ "$card" = 1 ] && [ -n "$card_be" ]; then
            "$out/m3" $kern_arg "$kern_file" --ids "$here/fixtures/model.ids" --prefill --batch 33 --greedy 27 "$1" "$2" > "$out/model-card.log" 2>&1 ||
                note FAIL "real model on the card failed (log: $out/model-card.log)"
            model_card=$(awk '/^logits digest/ {print $3}' "$out/model-card.log")
            [ -n "$device" ] || device=$(awk '/^device / {sub(/^device /, ""); sub(/, ptx .*/, ""); print; exit}' "$out/model-card.log" | tr -d '"\\')
            if [ -n "$model_card" ] && [ "$model_card" = "$model_logits" ] && [ -z "$(pin $want)" ]; then
                note SKIP "real model on the card ($device): equal to this machine's CPU ($model_card), no pinned edition 2 digest yet; $(grep '^card time' "$out/model-card.log")"
            elif [ -n "$model_card" ] && [ "$model_card" = "$(pin $want)" ]; then note PASS "real model on the card ($device): logits digest $model_card; $(grep '^card time' "$out/model-card.log")"
            else tail -5 "$out/model-card.log"; note FAIL "real model on the card gave $model_card; the CPU gave $model_logits, pinned $(pin $want)"; fi
        fi
    fi
elif [ $# -eq 1 ]; then
    note FAIL "the real model is two files: MODEL.gguf and its n-gram table"
fi

# ---- receipt ----
[ $fail = 0 ] && res=PASS || res=FAIL
commit=$(git -C "$here" rev-parse HEAD 2>/dev/null || cat "$here/COMMIT" 2>/dev/null || echo "")   # an archive of the tree may carry its commit in a file COMMIT
{
    printf '{\n "format": "datum-receipt-1",\n "result": "%s",\n "source_commit": "%s",\n' "$res" "$commit"
    printf ' "machine": {"os": "%s", "arch": "%s", "compiler": "%s", "backend": "%s", "threads": %s},\n' "$os" "$arch" "$ccv" "$be" "$threads"
    printf ' "kernels": {'; awk '{printf "%s\"%s\": \"%s\"", (NR > 1 ? ", " : ""), $1, $2}' "$out/kernels.txt"; printf '},\n'
    printf ' "synthetic": {"file_sha256": "%s", "logits": "%s"},\n' "$tiny_sha" "$tiny_logits"
    printf ' "edition3": {"synthetic_logits": "%s", "synthetic_e2_logits": "%s", "synthetic_e4_logits": "%s", "refusals": %s},\n' "$gt_logits" "$gt_e2_logits" "$gt_e4_logits" "$gt_refused"
    printf ' "mtp": {"synthetic_logits": "%s", "sample_logits": "%s"},\n' "$mtp_logits" "$smp_logits"
    printf ' "mods": {"splice_logits": "%s", "patch_logits": "%s", "both_logits": "%s", "refusals": %s},\n' "$mod_in" "$mod_patch" "$mod_mix" "$mod_refused"
    printf ' "pictures": {"synthetic_logits": "%s"},\n' "$pic_logits"
    printf ' "card": {"device": "%s", "backend": "%s", "ptx_sha256": "%s", "ptx80_sha256": "%s", "metal_sha256": "%s", "tensor_module": "%s", "synthetic_logits": "%s", "synthetic_grid_root": "%s", "prefill_grid_root": "%s", "synthetic_gt_logits": "%s", "synthetic_mtp_logits": "%s", "sample_logits": "%s", "model_logits": "%s"},\n' "$device" "$card_be" "$ptx_sha" "$ptx80_sha" "$metal_sha" "$tensor" "$card_logits" "$card_root" "$prefill_root" "$card_gt" "$card_mtp" "$card_smp" "$model_card"
    printf ' "vision": {"pixels": "%s", "file_sha256": "%s", "rows": "%s"},\n' "$vis_px" "$vis_sha" "$vis_rows"
    printf ' "tokenizer": {"cases_sha256": "%s", "ids": "%s", "bytes": "%s"},\n' "$(pin tok_cases)" "$tok_ids" "$tok_bytes"
    printf ' "model": {"file_sha256": "%s", "table_sha256": "%s", "logits": "%s"}\n}\n' "$model_sha" "$table_sha" "$model_logits"
} > "$out/receipt.json"
echo "receipt $out/receipt.json"
echo "$res"
[ $fail = 0 ]
