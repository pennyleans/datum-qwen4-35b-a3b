#!/bin/sh
# DG-2 (spec 6): the routed experts of every layer and of the MTP block in edition 3 (GT1_XS gate and up,
# GT2_XS down; Lite: GT1_XS down, except blk.0 and blk.1), from the upstream BF16 weights, with Grams tapped
# from the stock model on the card over the 524,288 calibration ids; then the two one-file models, the
# n-gram table, and the logits of the check prompt in steps, in a pass and with MTP drafts, on the
# CPU and on the card (G2's runs).
# usage: sh tools/dg2.sh MODEL.gguf TABLE.gguf_file WORK
# Environment: THREADS, CC, PY (python3 with numpy), REV (upstream revision, default main), GROUP (layers per
#   tap pass, default 1; each takes about 9 GB of RAM), BATCH (positions per card pass, default 64), POLISH
#   (sweeps, default 2), SEQ (ids per calibration sequence, default 2048), LAYERS (comma list, default every layer of MODEL with the MTP block), CPU=1 (taps on
#   the CPU, token by token: days for 40 layers), PROMPT (ids of the check prompt, default fixtures/model.ids), UPSTREAM (a local copy of the checkpoint instead of the Hub),
#   GATE_UP (gt1: gate and up GT1_XS, the default; gt2: both GT2_XS; up2: up alone GT2_XS),
#   ENGRAM (the n-gram table the models ship with: gt1 GT1_E128, the default; gt2 GT2_E128; gt4 GT4_E128; stock keeps TABLE as it is).
#   LITE=0 packs and checks Datum-GT alone, with no Lite (when only some layers have new overlays).
#   STOP=layers ends the run after the overlays of LAYERS (a shard: tools/dg2_box.sh); collect every shard's
#   WORK/dg2/layers/blk.L.* into one WORK/dg2/layers and run this again there to pack and check.
# WORK may be G0's: the calibration ids, the source hash and G0's GT1 or GT2 table are reused. A step whose output
# exists is skipped, so a stopped run resumes. Writes WORK/dg2/receipt.json.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 3 ] || { echo "usage: sh tools/dg2.sh MODEL.gguf TABLE.gguf_file WORK" >&2; exit 2; }
model=$1; table=$2; work=$3
case ${ENGRAM:=gt1} in gt1) tt=1003 ;; gt2) tt=1004 ;; gt4) tt=1005 ;; stock) tt= ;; *) echo "ENGRAM is gt1, gt2, gt4 or stock" >&2; exit 2 ;; esac
PY=${PY:-python3}; rev=${REV:-main}; seq=${SEQ:-2048}; prompt=${PROMPT:-$here/fixtures/model.ids}; group=${GROUP:-1}; batch=${BATCH:-64}; polish=${POLISH:-2}
mkdir -p "$work/build" "$work/dg2/layers"
[ -f "$work/dg2/started" ] || date +%s > "$work/dg2/started"
out=$work/build
. "$here/tools/cc.sh"
threads=${THREADS:-$( (getconf _NPROCESSORS_ONLN || sysctl -n hw.ncpu || echo 1) 2>/dev/null | head -1)}
stamp() { echo "$(date -u +%H:%M:%SZ) $*"; }
# ---- build: the CPU forward pass, the card forward pass, the tap harness with the card, the tokenizer ----
be=ref; fl=""; extra=""
case $(uname -m) in
    x86_64|amd64) grep -qw avx2 /proc/cpuinfo 2>/dev/null && { be=avx2; fl="-mavx2 -mfma -DDF_AVX2"; extra="$here/src/df_avx2.c"; } ;;
    aarch64|arm64) be=neon; fl="-DDF_NEON"; extra="$here/src/df_neon.c" ;;
esac
base="-std=c17 -ffp-contract=off -O2 -I$here/src"
fwd="$here/src/df_model.c $here/src/df_mod.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
ptx=$here/ptx/df_fwd.ptx
$cc $base $fl -fopenmp "$here/src/m2.c" $fwd $extra -lm -o "$out/m2"
if [ "${CPU:-0}" = 1 ]; then
    $cc $base $fl -fopenmp "$here/src/gtcal.c" $fwd $extra -lm -o "$out/gtcal"
    set --
else
    $cc $base $fl -fopenmp -DDF_CUDA "$here/src/gtcal.c" "$here/src/df_card.c" $fwd $extra -ldl -lm -o "$out/gtcal"
    $cc $base $fl -fopenmp -DDF_CUDA "$here/src/m3.c" "$here/src/df_card.c" $fwd $extra -ldl -lm -o "$out/m3"
    set -- --ptx "$ptx" --batch "$batch"
fi
[ -z "${UPSTREAM:-}" ] || set -- "$@" --upstream "$UPSTREAM"
build_tok
stamp "built ($be, $threads threads, $($cc --version | head -1))"
# ---- calibration ids (6.2 rule 5), the source hash, the layers ----
[ -f "$work/corpus/calib.ids" ] || $PY "$here/tools/gt_corpus.py" --model "$model" --tok "$out/tok" --out "$work/corpus"
[ -f "$work/source.sha256" ] || sha256sum "$model" | awk '{print $1}' > "$work/source.sha256"
src=$(cat "$work/source.sha256")
layers=${LAYERS:-$($PY -c "import sys; sys.path.insert(0, '$here/tools'); import gguf_lite as G
kv = {k: v for k, _, v in G.read(sys.argv[1])[0]}
print(','.join(map(str, range(kv[kv['general.architecture'] + '.block_count']))))" "$model")}
stamp "calibration ids ready; source $src; layers $layers"
# ---- the overlays: one per layer, in tap passes of GROUP layers (the MTP block alone) ----
$PY "$here/tools/quant_gt.py" layers --layers "$layers" --ids "$work/corpus/calib.ids" --model "$model" --table "$table" \
    --gtcal "$out/gtcal" --out "$work/dg2/layers" --threads "$threads" --rev "$rev" --source-sha256 "$src" --seq "$seq" \
    --group "$group" --lite --polish "$polish" --gate-up "${GATE_UP:-gt1}" "$@"
[ "${STOP:-}" != layers ] || { stamp "overlays of $layers done (STOP=layers)"; exit 0; }
# ---- the one-file models and the table ----
e=$work/dg2/engram    # the runs below are kept and reused, so one WORK/dg2 holds one table choice
[ -f "$e" ] || ! ls "$work/dg2/"*.txt > /dev/null 2>&1 || echo gt1 > "$e"    # runs from before ENGRAM used GT1_E128
[ ! -f "$e" ] || [ "$(cat "$e")" = "$ENGRAM" ] || { echo "refused: WORK/dg2 has runs with ENGRAM=$(cat "$e"); move WORK/dg2/*.txt and $e away first" >&2; exit 2; }
echo "$ENGRAM" > "$e"
gt=$work/dg2/Qwen4-35B-A3B-Datum-GT.gguf; lite=$work/dg2/Qwen4-35B-A3B-Datum-GT-Lite.gguf
[ "${LITE:-1}" != 0 ] || lite=
if [ -z "$tt" ]; then tgt=$table; else tgt=$work/dg2/Qwen4-35B-A3B-engram-$(echo "$ENGRAM" | tr a-z A-Z).gguf_file; fi
[ -f "$gt" ] || { stamp "pack $gt"; $PY "$here/tools/quant_gt.py" pack --model "$model" --overlays "$work/dg2/layers" --out "$gt.part" --source-sha256 "$src" && mv "$gt.part" "$gt"; }
[ -z "$lite" ] || [ -f "$lite" ] || { stamp "pack $lite"; $PY "$here/tools/quant_gt.py" pack --model "$model" --overlays "$work/dg2/layers" --lite --out "$lite.part" --source-sha256 "$src" && mv "$lite.part" "$lite"; }
if [ ! -f "$tgt" ]; then
    g=$work/g0/table.$ENGRAM.gguf
    if [ -f "$g" ]; then ln "$g" "$tgt" 2>/dev/null || cp "$g" "$tgt"
    else stamp "table: convert ($ENGRAM)"; $PY "$here/tools/quant_gt.py" table --type "$tt" --gtcal "$out/gtcal" --threads "$threads" --model "$model" --table "$table" --out "$tgt.part" --source-sha256 "$src" && mv "$tgt.part" "$tgt"; fi
fi
# ---- the check prompt (5 ids, 27 greedy tokens), G2's runs: steps and MTP drafts (D 3) on the CPU, a pass of 33 and MTP on the card ----
run() {     # name, then the command; its output is WORK/dg2/NAME.txt once it succeeds
    r=$work/dg2/$1.txt; shift
    [ -f "$r" ] || { "$@" > "$r.part" 2>&1 && mv "$r.part" "$r"; } || stamp "refused: $r.part"
}
for f in "$gt" ${lite:+"$lite"}; do
    n=$(basename "$f" .gguf)
    run "$n.cpu" "$out/m2" --backend $be --threads "$threads" --ids "$prompt" --greedy 27 "$f" "$tgt"
    run "$n.cpu-mtp3" "$out/m2" --backend $be --threads "$threads" --ids "$prompt" --greedy 27 --mtp 3 "$f" "$tgt"
    [ "${CPU:-0}" = 1 ] && continue
    run "$n.card" "$out/m3" --ptx "$ptx" --ids "$prompt" --prefill --batch 33 --greedy 27 "$f" "$tgt"
    run "$n.card-mtp3" "$out/m3" --ptx "$ptx" --ids "$prompt" --greedy 27 --mtp 3 "$f" "$tgt"
done
# ---- receipt ----
for f in "$gt" ${lite:+"$lite"} "$tgt"; do     # a hash is written only once it is whole: a missing file refuses the receipt
    h=$work/dg2/$(basename "$f").sha256; [ -s "$h" ] && continue
    s=$(sha256sum "$f") || { echo "refused: no $f to hash" >&2; exit 1; }
    echo "${s%% *}" > "$h"
done
$PY - "$work" "$here" "$layers" "$(( $(date +%s) - $(cat "$work/dg2/started") ))" "$(basename "$prompt")" "$tgt" "$ENGRAM" <<'EOF'
import json, os, subprocess, sys
work, here, layers, wall, prompt, tgt, engram = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7]
d = os.path.join(work, "dg2")
def digest(p):
    if not os.path.exists(p): return None
    return next((l.split()[2] for l in open(p) if l.startswith("logits digest")), None)
files = {}
for p in [os.path.join(d, "Qwen4-35B-A3B-Datum-GT.gguf")] + [os.path.join(d, "Qwen4-35B-A3B-Datum-GT-Lite.gguf")] * (os.environ.get("LITE", "1") != "0") + [tgt]:
    n = os.path.basename(p)
    files[n] = dict(bytes=os.path.getsize(p), sha256=open(os.path.join(d, n + ".sha256")).read().strip())
    if p != tgt:
        runs = {r: digest(os.path.join(d, f"{n[:-5]}.{r}.txt")) for r in ("cpu", "cpu-mtp3", "card", "card-mtp3")}
        got = {v for v in runs.values() if v}
        files[n].update(logits=runs, runs_equal=len(got) == 1)
L = {l: json.load(open(os.path.join(d, "layers", f"blk.{l}.json"))) for l in layers}
short = lambda r: {k: round(r[k], 6) for k in ("gptq0_rel", "gptq_rel", "rtn_rel", "stock_rel")}
# a shard of layers may come from another machine: they must share the calibration ids, the stock file, the
# upstream revision and the settings; the BLAS may differ and is named
corpus_sha = json.load(open(os.path.join(work, "corpus", "corpus.json")))["calib_ids_sha256"]
same = {(r["calibration"]["ids_sha256"], r["source_sha256"], r["upstream"], r["calibration"]["seq"], r["polish_sweeps"]) for r in L.values()}
rep = dict(unit="DG-2", commit=subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           source_sha256=open(os.path.join(work, "source.sha256")).read().strip(),
           corpus=corpus_sha, seconds_since_first_start=wall, engram=engram, files=files,
           check_prompt=f"{prompt}, 27 greedy tokens", upstream=sorted({r["upstream"] for r in L.values()}),
           linalg=sorted({r.get("linalg", "not named") for r in L.values()}), taps=sorted({r["calibration"]["taps"] for r in L.values()}),
           layers_consistent=len(same) == 1 and next(iter(same))[0] == corpus_sha,
           layers={l: dict(sha256=r["sha256"], gate_up_types=r.get("gate_up_types", "gt1"), lite_sha256=r.get("lite", {}).get("sha256"), tokens=r["calibration"]["tokens"],
                           never_routed=r["calibration"]["never_routed"], gate=short(r["gate"]), up=short(r["up"]), down=short(r["down"]),
                           lite_down=short(r["lite"]["down"]) if "lite" in r else None) for l, r in L.items()})
json.dump(rep, open(os.path.join(d, "receipt.json"), "w"), indent=1)
for n, f in files.items(): print(n, f["bytes"], f["sha256"], f.get("logits"), "equal" if f.get("runs_equal") else "")
if not rep["layers_consistent"]: print("FAIL: the layers do not share calibration ids, stock file, upstream revision and settings")
EOF
stamp "DG-2 receipt: $work/dg2/receipt.json"
