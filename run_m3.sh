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
# ED=3: the edition 3 draft (host, kernels and emulation built with -DDF_ED3, modules of ptx/e3)
# With a real model: build as below and run  m3 --ptx ptx/df_fwd.ptx --ids IDS --grid --check avx2 MODEL.gguf [TABLE]
# Edition 2 uses the bundled packed modules. PACKED=1 rebuilds them with clang
# in OUT/packed (OUT/packed-e3 for ED=3) and runs extra attention checks.
# WIDE=1 also runs these checks on bundled edition 2 without a PTX rebuild.
# The card tests put the matching m3 beside them. PACKED_DIR points to that directory.
# PACKED_QSA=1 builds the packed attention value kernels and their matching host in OUT.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
m2=${1:-${TMPDIR:-/tmp}/datum-m2}
ed=${ED:-2}; ef=; px=$here/ptx; e3=
[ "$ed" = 3 ] && { ef=-DDF_ED3; px=$here/ptx/e3; e3="--edition 3"; }
out=${2:-${TMPDIR:-/tmp}/datum-m3$ef}
mkdir -p "$out"
[ -f "$m2/tiny.gguf" ] && [ -f "$m2/ids.txt" ] || { echo "run run_m2.sh first: $m2/tiny.gguf and ids.txt are missing"; exit 2; }
packed=${PACKED_QSA:-0}
option=-DDF_PACKED_QSA
if [ "${PACKED:-0}" = 1 ]; then
    packed=1
    option=-DDF_PACKED
fi
test_packed=$packed
if [ "$ed" = 2 ] && [ "${WIDE:-0}" = 1 ]; then test_packed=1; fi
if [ "$test_packed" = 1 ]; then
    # At 68 tokens selection starts. Through 71 the open pool has every possible length.
    python3 "$here/tools/make_tiny.py" "$out/top64.gguf" 1 top64 > /dev/null
    awk '{for (i=1; i<=NF; i++) {print $i; if (++n == 71) exit}} END {if (n != 71) exit 1}' "$m2/ids.txt" > "$out/top64.ids"
fi
if [ "$packed" = 1 ]; then
    ef="$ef $option"
    px=$out/ptx-packed
    if [ "$option" = -DDF_PACKED ]; then
        px=$out/packed
        if [ "$ed" = 3 ]; then px=$out/packed-e3; fi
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
src="$here/src/m3.c $here/src/df_card.c $here/src/df_model.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
set -- "$m2"/m2-*-O2-base
want=$("$1" $e3 --ids "$m2/ids.txt" "$m2/tiny.gguf" 2>/dev/null | awk '/^logits digest/ {print $3; exit}' || true)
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
        "$out/m3-emu" --ptx none --ids "$m2/ids.txt" --grid --check ref --prefill --batch $n --tensor $tc "$m2/tiny.gguf" > "$out/emu-prefill-$b.log" 2>&1 || true
        judge "host emulation, prefill with $n positions in a pass, --tensor $tc" "$out/emu-prefill-$b.log"
    done
    # --place 1 (the default; the legs above name no layout): the experts' gate and up tensors place by place on the card; --place 0: block by block
    "$out/m3-emu" --ptx none --ids "$m2/ids.txt" --grid --check ref --place 0 "$m2/tiny.gguf" > "$out/emu-place.log" 2>&1 || true
    judge "host emulation, --place 0" "$out/emu-place.log"
    "$out/m3-emu" --ptx none --ids "$m2/ids.txt" --grid --check ref --place 0 --prefill --batch 33 --tensor 1 "$m2/tiny.gguf" > "$out/emu-place-33.log" 2>&1 || true
    judge "host emulation, --place 0, prefill with 33 positions in a pass, --tensor 1" "$out/emu-place-33.log"
    if [ "$ed" = 3 ]; then
        # At 33 positions the second warp runs out of columns after one round.
        # At 64 both live warps need the idle warps to stage rows in later rounds.
        for mg in 2 1; do
            build_emu "$out/m3-emu-$mg" "-DDF_MG=$mg" "$@"
            for n in 33 64; do
                log="$out/emu-mg$mg-$n.log"
                "$out/m3-emu-$mg" --ptx none --ids "$m2/ids.txt" --grid --check ref --prefill --batch "$n" --tensor 1 "$m2/tiny.gguf" > "$log" 2>&1 || { cat "$log"; exit 1; }
                judge "host emulation, DF_MG=$mg, prefill with $n positions in a pass, --tensor 1" "$log"
            done
        done
    fi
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
            "$out/m3-emu" --ptx none --ids "$out/wide.ids" --grid --check ref --prefill --batch ${b%-*} --tensor ${b#*-} "$out/wide8.gguf" > "$out/emu-wide-$b.log" 2>&1 || true
            judge "host emulation, real widths, prefill with ${b%-*} positions in a pass, --tensor ${b#*-}" "$out/emu-wide-$b.log"
        done
        "$out/m3-emu" --ptx none --ids "$out/wide.ids" --grid --check ref --place 0 --prefill --batch 33 --tensor 1 "$out/wide8.gguf" > "$out/emu-wide-place.log" 2>&1 || true
        judge "host emulation, real widths, --place 0, prefill with 33 positions in a pass, --tensor 1" "$out/emu-wide-place.log"
        root=; want=
        "$out/m3-emu" --ptx none --ids "$out/wide-step.ids" --grid --check ref --place 0 "$out/wide8.gguf" > "$out/emu-wide-place-step.log" 2>&1 || true
        judge "host emulation, real widths, --place 0, steps" "$out/emu-wide-place-step.log"
        # the experts' down matrices as K types (the real file's), in both layouts of gate and up
        python3 "$here/tools/make_tiny.py" "$out/wideqk.gguf" 1 wide top8 downqk > /dev/null
        for pl in 0 1; do
            root=; want=
            "$out/m3-emu" --ptx none --ids "$out/wide-step.ids" --grid --check ref --place $pl "$out/wideqk.gguf" > "$out/emu-wideqk-step-$pl.log" 2>&1 || true
            judge "host emulation, real widths, K-type expert down, --place $pl, steps" "$out/emu-wideqk-step-$pl.log"
            root=; want=
            "$out/m3-emu" --ptx none --ids "$out/wide.ids" --grid --check ref --place $pl --prefill --batch 33 --tensor 1 "$out/wideqk.gguf" > "$out/emu-wideqk-$pl.log" 2>&1 || true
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
        "$m3" --ptx "$px/df_fwd.ptx" --ids "$m2/ids.txt" --grid --check ref --prefill --batch $n --tensor $tc "$m2/tiny.gguf" > "$out/card-prefill-$b.log" 2>&1 || true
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
