#!/bin/sh
# Private Linux CUDA runner with the frozen GT1 expert placement. Leave shipped PTX alone.
set -eu
mkdir -p "$1"
out=$(cd "$1" && pwd)
here=$(cd "$(dirname "$0")/../.." && pwd)
cd "$here"
. tools/cc.sh
python3 - "$out/tier_layout.h" <<'PY'
from pathlib import Path
import hashlib,sys
data=Path("tools/successor/receipts/activation/warm.layout").read_bytes()
if hashlib.sha256(data).hexdigest()!="463cbb49841d95d56e88b0a3dc998f924e488fb3036b3e295f223e06838b8262":
    raise ValueError("unexpected expert layout")
Path(sys.argv[1]).write_text("static const unsigned char df_tier_layout[10320]={\n"+
     "".join(",".join(map(str,data[i:i+32]))+",\n" for i in range(0,len(data),32))+"};\n")
PY
opts=
if [ "${DF_TIER_PIPE:-0}" = 1 ]; then opts=-DDF_TIER_PIPE; fi
if [ "${DF_TIER_STEP:-0}" = 1 ]; then opts="-DDF_TIER_PIPE -DDF_TIER_STEP"; fi
if [ "${DF_TIER_RESOLVE:-0}" = 1 ]; then opts="-DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE"; fi
if [ "${DF_TIER_ROUTE:-0}" = 1 ]; then opts="-DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE -DDF_TIER_ROUTE"; fi
if [ "${DF_TIER_GROUP:-0}" = 1 ]; then opts="-DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE -DDF_TIER_GROUP"; fi
case "${DF_TIER_DIRECT:-0}" in
    0) ;;
    64|128|256) opts="-DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE -DDF_TIER_DIRECT=$DF_TIER_DIRECT" ;;
    *) echo "unexpected GT1 block size" >&2; exit 2 ;;
esac
if [ "${DF_TIER_HIT:-0}" = 1 ]; then
    if [ "${DF_TIER_DIRECT:-0}" = 0 ]; then opts="-DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE"; fi
    opts="$opts -DDF_TIER_HIT"
fi
case "${DF_TIER_COLS:-0}" in
    0) ;;
    8|16|32) opts="-DDF_TIER_PIPE $opts -DDF_TIER_COLS=$DF_TIER_COLS" ;;
    *) echo "expected 8, 16 or 32 columns" >&2; exit 2 ;;
esac
if [ "${DF_TIER_SPLIT:-0}" = 1 ]; then opts="$opts -DDF_TIER_SPLIT"; fi
if [ "${DF_QSA_RADIX:-0}" = 1 ]; then opts="$opts -DDF_QSA_RADIX"; fi
if [ "${DF_QSA_COMPACT:-0}" = 1 ]; then opts="$opts -DDF_QSA_RADIX -DDF_QSA_COMPACT"; fi
if [ "${DF_QSA_JOINT:-0}" = 1 ]; then
    if [ "${DF_QSA_RIGHTSIZE:-0}" = 0 ]; then echo "joint scores require a packed dot launch" >&2; exit 2; fi
    opts="$opts -DDF_QSA_JOINT"
fi
case "${DF_QSA_RIGHTSIZE:-0}" in
    0) ;;
    1|2) opts="$opts -DDF_QSA_RIGHTSIZE=$DF_QSA_RIGHTSIZE" ;;
    *) echo "expected prefill (1) or both phases (2)" >&2; exit 2 ;;
esac
if [ "${DF_TIER_NIBBLE:-0}" = 1 ]; then
    case "${DF_TIER_DIRECT:-0}" in
        0) echo "paired trit planes require direct projections" >&2; exit 2 ;;
    esac
    opts="$opts -DDF_TIER_NIBBLE"
fi
"$cc" $opts -std=c17 -O3 -ffp-contract=off -Wall -Wextra -Isrc -I"$out" -DDF_EXPERT_TIER -DDF_CUDA -fopenmp \
    tools/successor/probe.c src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c \
    src/df_ref.c src/sha256.c src/df_card.c -ldl -lm -o "$out/tier"
mkdir -p "$out/ptx"
DF_FLAGS="-DDF_KV=8 -DDF_EXPERT_TIER $opts" sh build_ptx.sh "$out/ptx"
