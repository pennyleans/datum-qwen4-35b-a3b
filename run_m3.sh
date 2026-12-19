#!/bin/sh
# M3 check: the card forward pass against the CPU pass, on the small synthetic model of run_m2.sh.
# 1. host emulation: the device kernels compiled for the CPU give the CPU pass's bytes at every
#    (position, layer) and in the logits (needs a C++ compiler; no card)
# 2. card: the committed PTX on this machine's NVIDIA card gives the same (skipped when the driver
#    library is absent; CARD=0 skips it, CARD=1 requires it)
# Both also feed the prompt layer by layer, several positions in a launch (--prefill), at more than
# one pass size, with the tensor-core kernels (--tensor 1; on a card from sm_80 on) and without: the
# same bytes at every (position, layer), so the same grid root.
# usage: sh run_m3.sh [M2OUT] [OUT]    M2OUT is the output directory of run_m2.sh (tiny.gguf, ids.txt)
# With a real model: build as below and run  m3 --ptx ptx/df_fwd.ptx --ids IDS --grid --check avx2 MODEL.gguf [TABLE]
# Edition 2 uses the bundled packed modules. PACKED=1 rebuilds them with clang
# in OUT/packed and runs extra attention checks.
# WIDE=1 also runs these checks with the bundled modules, without a PTX rebuild.
# The card tests put the matching m3 beside them. PACKED_DIR points to that directory.
# PACKED_QSA=1 builds the packed attention value kernels and their matching host in OUT.
set -eu
# passes of at most 8 positions name --short 8 --short-kinds 127, so every _t kernel stays tested
# (by default only the Q4_K and Q6_K ones run)
short_of() { if [ "$1" -le 8 ]; then echo "--short 8 --short-kinds 127"; fi; }
here=$(cd "$(dirname "$0")" && pwd)
m2=${1:-${TMPDIR:-/tmp}/datum-m2}
if [ "${ED:-2}" != 2 ]; then echo "The card runs edition 2 only." >&2; exit 2; fi
ef=; px=$here/ptx
out=${2:-${TMPDIR:-/tmp}/datum-m3}
mkdir -p "$out"
[ -f "$m2/tiny.gguf" ] && [ -f "$m2/ids.txt" ] || { echo "run run_m2.sh first: $m2/tiny.gguf and ids.txt are missing"; exit 2; }
packed=${PACKED_QSA:-0}
option=-DDF_PACKED_QSA
if [ "${PACKED:-0}" = 1 ]; then
    packed=1
    option=-DDF_PACKED
fi
# The 64-cell model runs every time: the fixtures keep at most 11 cells, so only it gives the step's
# attention chains (lane or warp q: cells q, q + 32, ...) more than one term.
test_packed=1
if [ "$test_packed" = 1 ]; then
    # At 68 tokens selection starts. Through 71 the open pool has every possible length.
    python3 "$here/tools/make_tiny.py" "$out/top64.gguf" 1 top64 > /dev/null
    awk '{for (i=1; i<=NF; i++) {print $i; if (++n == 71) exit}} END {if (n != 71) exit 1}' "$m2/ids.txt" > "$out/top64.ids"
fi
if [ "$packed" = 1 ]; then
    ef=$option
    px=$out/ptx-packed
    if [ "$option" = -DDF_PACKED ]; then
        px=$out/packed
    fi
    mkdir -p "$px"
    DF_FLAGS="$ef" sh "$here/build_ptx.sh" "$px"
fi
if command -v python3 >/dev/null 2>&1; then
    for module in df_fwd df_fwd80; do
        r=$(python3 "$here/tools/check_ptx.py" "$px/$module.ptx") || { echo "$r"; echo "FAIL: $module.ptx breaks the law"; exit 1; }
        echo "$r" | tail -1
    done
fi
cc=${CC:-gcc}; cxx=${CXX:-g++}
fl="-std=c17 -ffp-contract=off -Wall -Wextra -O2 -DDF_CUDA $ef -I$here/src"
src="$here/src/m3.c $here/src/df_card.c $here/src/df_model.c $here/src/df_mod.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
set -- "$m2"/m2-*-O2-base
want=$("$1" --ids "$m2/ids.txt" "$m2/tiny.gguf" 2>/dev/null | awk '/^logits digest/ {print $3; exit}' || true)
# the same against the pins of the edition 3 synthetic model (DIGESTS: tiny_gt_logits, tiny_gt_root)
judge_gt() { # label, log
    grep -q "^check: the card's bytes equal the CPU's" "$2" || { cat "$2"; echo "FAIL: $1 differs from the CPU pass"; exit 1; }
    d=$(awk '/^logits digest/ {print $3}' "$2"); r=$(awk '/^grid root/ {print $3}' "$2")
    [ "$d" = "$(awk '$1 == "tiny_gt_logits" {print $2}' "$here/DIGESTS")" ] || { echo "FAIL: $1 digest $d, not the pinned tiny_gt_logits"; exit 1; }
    [ "$r" = "$(awk '$1 == "tiny_gt_root" {print $2}' "$here/DIGESTS")" ] || { echo "FAIL: $1 grid root $r, not the pinned tiny_gt_root"; exit 1; }
    echo "PASS: $1"
}
judge() { # label, log
    grep -q "^check: the card's bytes equal the CPU's" "$2" || { cat "$2"; echo "FAIL: $1 differs from the CPU pass"; exit 1; }
    d=$(awk '/^logits digest/ {print $3}' "$2")
    [ -z "$want" ] || [ "$d" = "$want" ] || { echo "FAIL: $1 digest $d, run_m2.sh gave $want"; exit 1; }
    r=$(awk '/^grid root/ {print $3}' "$2")
    [ -n "$root" ] || root=$r
    [ "$r" = "$root" ] || { echo "FAIL: $1 grid root $r, the first run gave $root"; exit 1; }
    echo "PASS: $1 equals the CPU pass at every (position, layer); logits digest $d"
    grep -E "^state digest|^grid root" "$2"
}
root=
# A run with recorded graphs (no per-layer trace): the logits against the CPU and the pin, every step from a graph.
judge_graph() { # label, log, pinned logits digest
    grep -q "^check: the card's bytes equal the CPU's" "$2" || { cat "$2"; echo "FAIL: $1 differs from the CPU pass"; exit 1; }
    d=$(awk '/^logits digest/ {print $3}' "$2")
    [ -z "$3" ] || [ "$d" = "$3" ] || { echo "FAIL: $1 digest $d, not $3"; exit 1; }
    awk '/steps ran as one recorded graph/ {for (i = 2; i < NF; i++) if ($i == "of") {a = $(i - 1); b = $(i + 1)}} END {exit !(a != "" && a == b)}' "$2" || { cat "$2"; echo "FAIL: $1 queued some steps launch by launch"; exit 1; }
    echo "PASS: $1 equals the CPU pass on the logits of every position; logits digest $d"
}

check_packed() (
    root=; want=
    for n in 0 7 33 64; do
        opts=
        [ "$n" = 0 ] || opts="--prefill --batch $n"
        log=$out/$1-top64-$n.log
        "$2" --ptx "$3" --ids "$out/top64.ids" --grid --check ref $opts "$out/top64.gguf" > "$log" 2>&1 || { cat "$log"; exit 1; }
        judge "$1, 64 kept cells, batch $n" "$log"
    done
    # Omit early logits but still check the state at every position.
    log=$out/$1-top64-last.log
    "$2" --ptx "$3" --ids "$out/top64.ids" --grid --check ref --prefill --batch 33 --last "$out/top64.gguf" > "$log" 2>&1 || { cat "$log"; exit 1; }
    judge "$1, 64 kept cells, last logits" "$log"
)

if command -v "$cxx" >/dev/null 2>&1; then
    set -- "$out/emu-kern.o"
    for f in $src; do
        obj="$out/emu-$(basename "$f" .c).o"
        $cc $fl -DDF_EMU -c "$f" -o "$obj"
        set -- "$@" "$obj"
    done
    $cxx -std=c++17 -O2 -ffp-contract=off $ef -I"$here/src" -c "$here/src/df_emu.cpp" -o "$out/emu-kern.o"
    build_emu() {
        bin=$1; width=$2; shift 2
        $cxx -std=c++17 -O2 -ffp-contract=off $ef $width -I"$here/src" "$here/src/df_fwd_emu.cpp" "$@" -lm -o "$bin"
    }
    build_emu "$out/m3-emu" "" "$@"
    "$out/m3-emu" --ptx none --ids "$m2/ids.txt" --grid --check ref "$m2/tiny.gguf" > "$out/emu.log" 2>&1 || true
    judge "host emulation" "$out/emu.log"
    for f in 0 1 2 4 7; do
        "$out/m3-emu" --ptx none --ids "$m2/ids.txt" --grid --check ref --fuse $f "$m2/tiny.gguf" > "$out/emu-fuse-$f.log" 2>&1 || true
        judge "host emulation, --fuse $f" "$out/emu-fuse-$f.log"
    done
    for b in 7-1 33-1 64-1 7-0 64-0; do
        n=${b%-*}; tc=${b#*-}
        "$out/m3-emu" --ptx none --ids "$m2/ids.txt" --grid --check ref --prefill --batch $n --tensor $tc --mma-min 1 $(short_of $n) "$m2/tiny.gguf" > "$out/emu-prefill-$b.log" 2>&1 || true
        judge "host emulation, prefill with $n positions in a pass, --tensor $tc" "$out/emu-prefill-$b.log"
    done
    # edition 3 (fixtures/tiny_gt.gguf in front of the synthetic model): GT rows on the tensor cores in a pass, and
    # in a step the H_64 turns with and without their codes in the same launch (--fuse 8)
    for f in 0 5 8 13; do
        "$out/m3-emu" --ptx none --ids "$here/fixtures/tiny.ids" --grid --check ref --fuse $f "$here/fixtures/tiny_gt.gguf" "$here/fixtures/tiny.gguf" > "$out/emu-gt-fuse-$f.log" 2>&1 || true
        judge_gt "host emulation, edition 3, --fuse $f" "$out/emu-gt-fuse-$f.log"
    done
    # edition 3 with the expert banks checked as they go up (datum's load, --host-release 2): the pinned
    # logits, and every L-8b refusal of fixtures/tiny_gt.refuse with its reason; DF_EMU_SPAN=1000 cuts each
    # bank into spans of a few blocks, so the next span is read while the last is checked
    echo 1 > "$out/one.ids"
    for span in "" 1000; do
        DF_EMU_SPAN=$span "$out/m3-emu" --ptx none --ids "$here/fixtures/tiny.ids" --host-release 2 "$here/fixtures/tiny_gt.gguf" "$here/fixtures/tiny.gguf" > "$out/emu-gt-hrel2.log" 2>&1 || true
        want=$(awk '$1 == "tiny_gt_logits" {print $2}' "$here/DIGESTS")
        [ "$(awk '/^logits digest/ {print $3}' "$out/emu-gt-hrel2.log")" = "$want" ] || { cat "$out/emu-gt-hrel2.log"; echo "FAIL: host emulation, edition 3, banks checked on upload, DF_EMU_SPAN=$span"; exit 1; }
        n_ref=0
        while read -r name off bytes reason; do
            cp "$here/fixtures/tiny_gt.gguf" "$out/refuse.gguf"; i=0
            for v in $(echo "$bytes" | tr ',' ' '); do
                printf "\\$(printf '%03o' "$v")" | dd of="$out/refuse.gguf" bs=1 seek=$((off + i)) conv=notrunc 2>/dev/null; i=$((i + 1))
            done
            if DF_EMU_SPAN=$span "$out/m3-emu" --ptx none --ids "$out/one.ids" --host-release 2 "$out/refuse.gguf" "$here/fixtures/tiny.gguf" > /dev/null 2> "$out/refuse.err" ||
               ! grep -Fq "$reason" "$out/refuse.err"; then
                echo "FAIL: host emulation, banks checked on upload, DF_EMU_SPAN=$span: $name not refused with '$reason': $(head -1 "$out/refuse.err")"; exit 1
            fi
            n_ref=$((n_ref + 1))
        done < "$here/fixtures/tiny_gt.refuse"
        echo "PASS: host emulation, edition 3, banks checked on upload, DF_EMU_SPAN=$span: pinned logits, $n_ref refusals with their reasons"
    done
    for b in 7-1 33-1 33-0; do
        n=${b%-*}; tc=${b#*-}
        "$out/m3-emu" --ptx none --ids "$here/fixtures/tiny.ids" --grid --check ref --prefill --batch $n --tensor $tc --mma-min 1 $(short_of $n) "$here/fixtures/tiny_gt.gguf" "$here/fixtures/tiny.gguf" > "$out/emu-gt-prefill-$b.log" 2>&1 || true
        judge_gt "host emulation, edition 3, prefill with $n positions in a pass, --tensor $tc" "$out/emu-gt-prefill-$b.log"
    done
    # recorded graphs replayed in order, then each group back to front (DF_EMU_REV=1): a launch that reads
    # the output of another launch of its group fails the second
    for rev in 0 1; do
        DF_EMU_REV=$rev "$out/m3-emu" --ptx none --ids "$m2/ids.txt" --graph --check ref "$m2/tiny.gguf" > "$out/emu-graph-$rev.log" 2>&1 || true
        judge_graph "host emulation, recorded graphs, DF_EMU_REV=$rev" "$out/emu-graph-$rev.log" "$want"
        DF_EMU_REV=$rev "$out/m3-emu" --ptx none --ids "$here/fixtures/tiny.ids" --graph --check ref "$here/fixtures/tiny_gt.gguf" "$here/fixtures/tiny.gguf" > "$out/emu-gt-graph-$rev.log" 2>&1 || true
        judge_graph "host emulation, edition 3, recorded graphs, DF_EMU_REV=$rev" "$out/emu-gt-graph-$rev.log" "$(awk '$1 == "tiny_gt_logits" {print $2}' "$here/DIGESTS")"
    done
    # MTP with the picks on the card (fixtures/tiny_mtp.gguf in front of the synthetic model, 40 greedy tokens):
    # the trunk pass and the commit of every draft count replay their own recorded graphs, in order and back to
    # front; the picks equal those of plain steps (D 7 is the largest trunk pass, DF_MTP_MAX + 1 positions)
    awk '{for (i = 1; i <= NF; i++) {print $i; if (++n == 20) exit}}' "$here/fixtures/tiny.ids" > "$out/mtp.ids"
    mtp_run() { # DF_EMU_REV, log, flags
        rev=$1; log=$2; shift 2
        DF_EMU_REV=$rev "$out/m3-emu" --ptx none --ids "$out/mtp.ids" --greedy 40 --pick-card "$@" "$here/fixtures/tiny_mtp.gguf" "$here/fixtures/tiny.gguf" > "$log" 2>&1 || true
        awk '/^ids digest/ {print $3}' "$log"
    }
    plain=$(mtp_run 0 "$out/emu-mtp-plain.log")
    [ -n "$plain" ] || { cat "$out/emu-mtp-plain.log"; echo "FAIL: host emulation, MTP synthetic model, plain steps gave no ids digest"; exit 1; }
    for leg in 3-0 3-1 7-0; do     # D 7 in order only (about 90 s a run on the emulator)
        d=${leg%-*}; rev=${leg#*-}
        got=$(mtp_run $rev "$out/emu-mtp-$d-$rev.log" --mtp $d --graph)
        [ "$got" = "$plain" ] || { echo "FAIL: host emulation, MTP $d with recorded graphs and card picks, DF_EMU_REV=$rev, ids digest $got, plain steps $plain"; exit 1; }
        echo "PASS: host emulation, MTP $d with recorded graphs and card picks, DF_EMU_REV=$rev: the plain steps' picks (ids digest $got)"
    done
    # mods (L-9): fixtures/patch.mod.dpf patches experts of tiny_gt.gguf and tiny.gguf at load; the card takes the patched
    # bytes and gives the CPU's (DIGESTS: mod_patch_logits, mod_patch_root). A splice mod is refused by name until its kernels land.
    for b in s-0 s-13 p-33-1; do
        case $b in s-*) a="--fuse ${b#s-}" ;; *) a="--prefill --batch $(echo "$b" | cut -d- -f2) --tensor ${b##*-}" ;; esac
        "$out/m3-emu" --ptx none --ids "$here/fixtures/tiny.ids" --grid --check ref $a "$here/fixtures/patch.mod.dpf" "$here/fixtures/tiny_gt.gguf" "$here/fixtures/tiny.gguf" > "$out/emu-mod-$b.log" 2>&1 || true
        grep -q "^check: the card's bytes equal the CPU's" "$out/emu-mod-$b.log" || { cat "$out/emu-mod-$b.log"; echo "FAIL: host emulation, patch mod ($a) differs from the CPU pass"; exit 1; }
        [ "$(awk '/^logits digest/ {print $3}' "$out/emu-mod-$b.log")" = "$(awk '$1 == "mod_patch_logits" {print $2}' "$here/DIGESTS")" ] &&
            [ "$(awk '/^grid root/ {print $3}' "$out/emu-mod-$b.log")" = "$(awk '$1 == "mod_patch_root" {print $2}' "$here/DIGESTS")" ] ||
            { echo "FAIL: host emulation, patch mod ($a) is not the pinned mod_patch_logits and mod_patch_root"; exit 1; }
        echo "PASS: host emulation, patch mod ($a)"
    done
    # scales (L-9): fixtures/scales.mod.dpf gives new block scales for whole experts; the card uploads a copy of each
    # bank with them written in and gives the CPU's bytes (DIGESTS: mod_scales_logits)
    for b in s-0 s-13 p-33-1 p-7-0; do
        case $b in s-*) a="--fuse ${b#s-}" ;; *) a="--prefill --batch $(echo "$b" | cut -d- -f2) --tensor ${b##*-}" ;; esac
        "$out/m3-emu" --ptx none --ids "$here/fixtures/tiny.ids" --grid --check ref $a "$here/fixtures/scales.mod.dpf" "$here/fixtures/tiny_gt.gguf" "$here/fixtures/tiny.gguf" > "$out/emu-scales-$b.log" 2>&1 || true
        grep -q "^check: the card's bytes equal the CPU's" "$out/emu-scales-$b.log" || { cat "$out/emu-scales-$b.log"; echo "FAIL: host emulation, scales mod ($a) differs from the CPU pass"; exit 1; }
        [ "$(awk '/^logits digest/ {print $3}' "$out/emu-scales-$b.log")" = "$(awk '$1 == "mod_scales_logits" {print $2}' "$here/DIGESTS")" ] ||
            { echo "FAIL: host emulation, scales mod ($a) is not the pinned mod_scales_logits"; exit 1; }
        echo "PASS: host emulation, scales mod ($a)"
    done
    "$out/m3-emu" --ptx none --ids "$here/fixtures/tiny.ids" --check ref "$here/fixtures/in.mod.dpf" "$here/fixtures/tiny_gt.gguf" "$here/fixtures/tiny.gguf" > "$out/emu-mod-splice.log" 2>&1 &&
        { echo "FAIL: host emulation ran a splice mod"; exit 1; }
    grep -q "a splice mod (L-9) has no card kernels yet" "$out/emu-mod-splice.log" || { cat "$out/emu-mod-splice.log"; echo "FAIL: host emulation, splice mod not refused by name"; exit 1; }
    echo "PASS: host emulation refuses a splice mod by name"
    # sampling (L-7, draft): 40 tokens drawn after 20 prompt ids with the MTP block's drafts (D 3), then with the drawn
    # tokens as drafts, every fifth one wrong, in passes of 7: the CPU's bytes at every position (DIGESTS: tiny_mtp_sample_logits)
    smp="--temp 0.6 --top-k 20 --top-p 0.95 --seed 7"
    awk '{for (i = 1; i <= NF; i++) {print $i; if (++n == 20) exit}}' "$here/fixtures/tiny.ids" > "$out/smp.ids"
    "$out/m3-emu" --ptx none --ids "$out/smp.ids" --greedy 40 $smp --mtp 3 --check ref "$here/fixtures/tiny_mtp.gguf" "$here/fixtures/tiny.gguf" > "$out/emu-smp.log" 2>&1 || true
    awk '/^pos / {print $7}' "$out/emu-smp.log" > "$out/smp-oracle.ids"
    "$out/m3-emu" --ptx none --ids "$out/smp.ids" --greedy 40 $smp --mtp 3 --oracle "$out/smp-oracle.ids" --prefill --batch 7 --check ref "$here/fixtures/tiny_mtp.gguf" "$here/fixtures/tiny.gguf" > "$out/emu-smp-oracle.log" 2>&1 || true
    for l in emu-smp emu-smp-oracle; do
        grep -q "^check: the card's bytes equal the CPU's" "$out/$l.log" &&
            [ "$(awk '/^logits digest/ {print $3}' "$out/$l.log")" = "$(awk '$1 == "tiny_mtp_sample_logits" {print $2}' "$here/DIGESTS")" ] ||
            { cat "$out/$l.log"; echo "FAIL: host emulation, sampling ($l) differs from the CPU pass or the pin"; exit 1; }
    done
    echo "PASS: host emulation, sampling with drafts (D 3; drawn drafts kept and rolled back, passes of 7)"
    # --place 1 (the default; the legs above name no layout): the experts' gate and up tensors place by place on the card; --place 0: block by block
    "$out/m3-emu" --ptx none --ids "$m2/ids.txt" --grid --check ref --place 0 "$m2/tiny.gguf" > "$out/emu-place.log" 2>&1 || true
    judge "host emulation, --place 0" "$out/emu-place.log"
    "$out/m3-emu" --ptx none --ids "$m2/ids.txt" --grid --check ref --place 0 --prefill --batch 33 --tensor 1 --mma-min 1 "$m2/tiny.gguf" > "$out/emu-place-33.log" 2>&1 || true
    judge "host emulation, --place 0, prefill with 33 positions in a pass, --tensor 1" "$out/emu-place-33.log"
    if [ "$test_packed" = 1 ]; then check_packed emu "$out/m3-emu" none; fi
    # WIDE=1: also a model with the real widths (2048 wide, 16 heads of 256 on 2 key heads) that keeps
    # 8 cells, so a short prompt reaches what the small model's shape does not (about 2 minutes)
    if [ "${WIDE:-0}" = 1 ]; then
        python3 "$here/tools/make_tiny.py" "$out/wide8.gguf" 1 wide top8 > /dev/null
        head -c 224 "$m2/ids.txt" > "$out/wide.ids"
        root0=$root; want0=$want; root=; want=
        head -c 32 "$m2/ids.txt" > "$out/wide-step.ids"
        "$out/m3-emu" --ptx none --ids "$out/wide-step.ids" --grid --check ref --fuse 7 "$out/wide8.gguf" > "$out/emu-wide-step.log" 2>&1 || true
        judge "host emulation, real widths, steps, --fuse 7" "$out/emu-wide-step.log"
        root=; want=
        for b in 33-1 7-0; do
            "$out/m3-emu" --ptx none --ids "$out/wide.ids" --grid --check ref --prefill --batch ${b%-*} --tensor ${b#*-} --mma-min 1 $(short_of ${b%-*}) "$out/wide8.gguf" > "$out/emu-wide-$b.log" 2>&1 || true
            judge "host emulation, real widths, prefill with ${b%-*} positions in a pass, --tensor ${b#*-}" "$out/emu-wide-$b.log"
        done
        "$out/m3-emu" --ptx none --ids "$out/wide.ids" --grid --check ref --place 0 --prefill --batch 33 --tensor 1 --mma-min 1 "$out/wide8.gguf" > "$out/emu-wide-place.log" 2>&1 || true
        judge "host emulation, real widths, --place 0, prefill with 33 positions in a pass, --tensor 1" "$out/emu-wide-place.log"
        root=; want=
        "$out/m3-emu" --ptx none --ids "$out/wide-step.ids" --grid --check ref --place 0 "$out/wide8.gguf" > "$out/emu-wide-place-step.log" 2>&1 || true
        judge "host emulation, real widths, --place 0, steps" "$out/emu-wide-place-step.log"
        # edition 3 at the real widths: GT1_XS and GT2_XS experts take the packed kernels of a pass
        # (k_ff_pack_gt_m, k_ffx_gt_packed_m, k_ffd_gt_packed_m), which the small model's widths never reach
        rm -rf "$out/widegt" "$out/widegtm"
        python3 "$here/tools/make_tiny_gt.py" "$out/widegt" "$out/wide8.gguf" wide & p1=$!
        python3 "$here/tools/make_tiny_gt.py" "$out/widegtm" "$out/wide8.gguf" wide mixed & p2=$!
        wait $p1 && wait $p2 || { echo "FAIL: tools/make_tiny_gt.py wide"; exit 1; }
        root=; want=
        for b in 33-1 7-1 64-1; do
            "$out/m3-emu" --ptx none --ids "$out/wide.ids" --grid --check ref --prefill --batch ${b%-*} --tensor ${b#*-} --mma-min 1 $(short_of ${b%-*}) "$out/widegt/tiny_gt.gguf" "$out/wide8.gguf" > "$out/emu-widegt-$b.log" 2>&1 || true
            judge "host emulation, real widths, edition 3 experts, prefill with ${b%-*} positions in a pass, --tensor ${b#*-}" "$out/emu-widegt-$b.log"
        done
        gtroot=$root; root=
        # 128 positions in passes of 64: 512 (position, pick) pairs over 16 experts a pass, so expert groups
        # fill all 32 columns and some experts take a second group
        awk '{for (i=1; i<=NF; i++) {print $i; if (++n == 128) exit}} END {if (n != 128) exit 1}' "$m2/ids.txt" > "$out/wide128.ids"
        "$out/m3-emu" --ptx none --ids "$out/wide128.ids" --grid --check ref --prefill --batch 64 --tensor 1 --mma-min 1 "$out/widegt/tiny_gt.gguf" "$out/wide8.gguf" > "$out/emu-widegt-128.log" 2>&1 || true
        judge "host emulation, real widths, edition 3 experts, 128 positions in passes of 64, --tensor 1" "$out/emu-widegt-128.log"
        root=
        for b in 33-1 33-0; do
            "$out/m3-emu" --ptx none --ids "$out/wide.ids" --grid --check ref --prefill --batch ${b%-*} --tensor ${b#*-} --mma-min 1 $(short_of ${b%-*}) "$out/widegtm/tiny_gt.gguf" "$out/wide8.gguf" > "$out/emu-widegtm-$b.log" 2>&1 || true
            judge "host emulation, real widths, edition 3 experts mixed with IQ4_XS and Q8_0, prefill with ${b%-*} positions in a pass, --tensor ${b#*-}" "$out/emu-widegtm-$b.log"
        done
        # the experts' down matrices as K types (the real file's), in both layouts of gate and up
        python3 "$here/tools/make_tiny.py" "$out/wideqk.gguf" 1 wide top8 downqk > /dev/null
        # With 33 positions the second warp finishes its columns early.
        # The first warp still needs its rows in every subsequent round.
        root=; want=
        awk '{for (i=1; i<=NF; i++) {print $i; if (++n == 33) exit}} END {if (n != 33) exit 1}' "$m2/ids.txt" > "$out/partial.ids"
        for mg in 1 2; do
            build_emu "$out/m3-emu-$mg" "-DDF_MG=$mg" "$@"
            log=$out/emu-mg$mg.log
            "$out/m3-emu-$mg" --ptx none --ids "$out/partial.ids" --grid --check ref --prefill --batch 33 --tensor 1 --mma-min 1 "$out/wideqk.gguf" > "$log" 2>&1 || { cat "$log"; exit 1; }
            judge "host emulation, real widths, 33 positions, DF_MG=$mg" "$log"
        done
        for mg in 1 2; do
            root=$gtroot; log=$out/emu-widegt-mg$mg.log
            "$out/m3-emu-$mg" --ptx none --ids "$out/wide.ids" --grid --check ref --prefill --batch 33 --tensor 1 --mma-min 1 "$out/widegt/tiny_gt.gguf" "$out/wide8.gguf" > "$log" 2>&1 || true
            judge "host emulation, real widths, edition 3 experts, 33 positions, DF_MG=$mg" "$log"
        done
        for pl in 0 1; do
            root=; want=
            "$out/m3-emu" --ptx none --ids "$out/wide-step.ids" --grid --check ref --place $pl "$out/wideqk.gguf" > "$out/emu-wideqk-step-$pl.log" 2>&1 || true
            judge "host emulation, real widths, K-type expert down, --place $pl, steps" "$out/emu-wideqk-step-$pl.log"
            root=; want=
            "$out/m3-emu" --ptx none --ids "$out/wide.ids" --grid --check ref --place $pl --prefill --batch 33 --tensor 1 --mma-min 1 "$out/wideqk.gguf" > "$out/emu-wideqk-$pl.log" 2>&1 || true
            judge "host emulation, real widths, K-type expert down, --place $pl, prefill with 33 positions in a pass, --tensor 1" "$out/emu-wideqk-$pl.log"
        done
        root=$root0; want=$want0
    fi
else
    echo "SKIP: host emulation needs a C++ compiler"
fi

card=${CARD:-auto}
if [ "$card" = auto ]; then
    card=0
    for l in /usr/lib/wsl/lib/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1; do [ -e "$l" ] && card=1; done
fi
if [ "$card" = 1 ]; then
    m3=$out/m3
    if [ "$option" = -DDF_PACKED ]; then m3=$px/m3; fi
    $cc $fl $src -ldl -lm -o "$m3"
    if [ "$test_packed" = 1 ]; then check_packed card "$m3" "$px/df_fwd.ptx"; fi
    "$m3" --ptx "$px/df_fwd.ptx" --ids "$m2/ids.txt" --grid --check ref "$m2/tiny.gguf" > "$out/card.log" 2>&1 || true
    judge "card" "$out/card.log"
    grep -E "^device|^card time|^launches" "$out/card.log"
    for b in 1-1 7-1 33-1 64-1 7-0 64-0; do
        n=${b%-*}; tc=${b#*-}
        "$m3" --ptx "$px/df_fwd.ptx" --ids "$m2/ids.txt" --grid --check ref --prefill --batch $n --tensor $tc --mma-min 1 $(short_of $n) "$m2/tiny.gguf" > "$out/card-prefill-$b.log" 2>&1 || true
        judge "card, prefill with $n positions in a pass, --tensor $tc" "$out/card-prefill-$b.log"
    done
    grep -E "^tensor-core" "$out/card-prefill-64-1.log"
    # the same step recorded as a graph and replayed (no per-layer trace): the logits against the CPU
    "$m3" --ptx "$px/df_fwd.ptx" --ids "$m2/ids.txt" --check ref "$m2/tiny.gguf" > "$out/graph.log" 2>&1 || true
    grep -q "^check: the card's bytes equal the CPU's" "$out/graph.log" || { cat "$out/graph.log"; echo "FAIL: the graph path differs from the CPU pass"; exit 1; }
    d=$(awk '/^logits digest/ {print $3}' "$out/graph.log")
    [ -z "$want" ] || [ "$d" = "$want" ] || { echo "FAIL: graph path digest $d, run_m2.sh gave $want"; exit 1; }
    echo "PASS: graph path equals the CPU pass on the logits of every position; logits digest $d"
    grep -E "^card time|^launches|^graph" "$out/graph.log"
else
    if [ "$test_packed" = 1 ] && ! command -v "$cxx" >/dev/null 2>&1; then
        echo "FAIL: packed attention needs a card or a C++ compiler for emulation"
        exit 1
    fi
    echo "SKIP: no NVIDIA driver library on this machine"
fi
