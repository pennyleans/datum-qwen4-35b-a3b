#!/bin/sh
# Gate G0 (spec 9, 9.1 rule 3): the routed experts of blk.0 alone, of blk.1 alone (GT1_XS gate and up,
# GT2_XS down) and the n-gram table as GT1_E128, each scored against the stock files on all 4,565
# positions of fixtures/p1.ids. Bars: +0.0020 nats for each layer, +0.0040 for the table.
# usage: sh tools/g0.sh MODEL.gguf TABLE.gguf_file WORK
# Environment: THREADS (default all), CC, PY (python3 with numpy), FIRST (calibration sequences, default 64),
#   REV (upstream revision of the BF16 checkpoint, default main), LAYERS (default "0 1"), IDS (the scored ids,
#   default fixtures/p1.ids).
# Each step is skipped when its output exists, so a run that stops resumes. Writes WORK/g0/receipt.json.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 3 ] || { echo "usage: sh tools/g0.sh MODEL.gguf TABLE.gguf_file WORK" >&2; exit 2; }
model=$1; table=$2; work=$3
PY=${PY:-python3}; first=${FIRST:-64}; rev=${REV:-main}; layers=${LAYERS:-0 1}; ids=${IDS:-$here/fixtures/p1.ids}
mkdir -p "$work/build" "$work/g0" "$work/scores"
out=$work/build
. "$here/tools/cc.sh"
threads=${THREADS:-$( (getconf _NPROCESSORS_ONLN || sysctl -n hw.ncpu || echo 1) 2>/dev/null | head -1)}
stamp() { echo "$(date -u +%H:%M:%SZ) $*"; }

# ---- build: the forward pass with the fastest CPU backend here, the tap harness, the tokenizer ----
be=ref; fl=""; extra=""
case $(uname -m) in
    x86_64|amd64) grep -qw avx2 /proc/cpuinfo 2>/dev/null && { be=avx2; fl="-mavx2 -mfma -DDF_AVX2"; extra="$here/src/df_avx2.c"; } ;;
    aarch64|arm64) be=neon; fl="-DDF_NEON"; extra="$here/src/df_neon.c" ;;
esac
base="-std=c17 -ffp-contract=off -O2 -I$here/src"
fwd="$here/src/df_model.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
$cc $base $fl -fopenmp "$here/src/m2.c" $fwd $extra -lm -o "$out/m2"
$cc $base $fl -fopenmp "$here/src/gtcal.c" $fwd $extra -lm -o "$out/gtcal"
build_tok
stamp "built ($be, $threads threads, $($cc --version | head -1))"

# ---- calibration ids (6.2 rule 5) and the source hash ----
[ -f "$work/corpus/calib-first.ids" ] || $PY "$here/tools/gt_corpus.py" --model "$model" --tok "$out/tok" --out "$work/corpus" --first "$first"
[ -f "$work/source.sha256" ] || sha256sum "$model" | awk '{print $1}' > "$work/source.sha256"
src=$(cat "$work/source.sha256")
stamp "calibration ids ready; source $src"

# ---- the overlays ----
for l in $layers; do
    [ -f "$work/g0/blk.$l.gt.gguf" ] && continue
    stamp "blk.$l: convert"
    $PY "$here/tools/quant_gt.py" layers --layers "$l" --ids "$work/corpus/calib-first.ids" --model "$model" --table "$table" \
        --gtcal "$out/gtcal" --out "$work/g0" --threads "$threads" --rev "$rev" --source-sha256 "$src"
done
[ -f "$work/g0/table.gt1.gguf" ] || { stamp "table: convert"; $PY "$here/tools/quant_gt.py" table --model "$model" --table "$table" --out "$work/g0/table.gt1.gguf" --source-sha256 "$src"; }

# ---- scoring: logits through a pipe, never on disk ----
vocab=$($PY -c "import sys; sys.path.insert(0, '$here/tools'); import gguf_lite as G
for p in sys.argv[1:]:
    kv = {k: v for k, _, v in G.read(p)[0]}
    if 'tokenizer.ggml.tokens' in kv: print(len(kv['tokenizer.ggml.tokens'][1])); break" "$model" "$table")
score() {
    name=$1; shift
    [ -f "$work/scores/$name.npz" ] && return 0
    stamp "score $name"
    rm -f "$work/$name"; mkfifo "$work/$name"
    "$out/m2" --backend $be --threads "$threads" --prefill --ids "$ids" --logits "$work/$name" "$@" > "$work/g0/m2-$name.txt" &
    $PY "$here/tools/nll.py" --save "$work/scores" "$ids" "$vocab" "$work/$name"
    wait $!
    rm -f "$work/$name"
    grep -E "^(logits digest|wall time)" "$work/g0/m2-$name.txt"
}
score stock "$model" "$table"
for l in $layers; do score "blk$l" "$work/g0/blk.$l.gt.gguf" "$model" "$table"; done
score table "$work/g0/table.gt1.gguf" "$model" "$table"

# ---- receipt ----
set -- "$work/scores/stock.npz"
for l in $layers; do set -- "$@" "$work/scores/blk$l.npz"; done
$PY "$here/tools/nll.py" "$ids" "$vocab" "$@" "$work/scores/table.npz" | sed "s#$work/scores/##" | tee "$work/g0/nll.txt"
$PY - "$work" "$here" "$layers" <<'EOF'
import json, os, subprocess, sys
import numpy as np
work, here, layers = sys.argv[1], sys.argv[2], sys.argv[3].split()
s = lambda n: np.load(os.path.join(work, "scores", n + ".npz"))["nll"]
base = s("stock"); rows = []
for name, bar in [(f"blk{l}", 0.0020) for l in layers] + [("table", 0.0040)]:
    d = s(name) - base; m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))
    verdict = "pass" if m <= bar else "miss"
    if se > bar: verdict += ", not resolved (standard error above the bar)"
    digest = next(l.split()[2] for l in open(os.path.join(work, "g0", f"m2-{name}.txt")) if l.startswith("logits digest"))
    rows.append(dict(run=name, bar=bar, delta=m, se=se, verdict=verdict, logits_digest=digest))
rep = dict(gate="G0", commit=subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           positions=int(base.size), stock_nll=float(base.mean()),
           stock_digest=next(l.split()[2] for l in open(os.path.join(work, "g0", "m2-stock.txt")) if l.startswith("logits digest")),
           source_sha256=open(os.path.join(work, "source.sha256")).read().strip(),
           corpus=json.load(open(os.path.join(work, "corpus", "corpus.json")))["calib_first_ids_sha256"],
           layers={l: json.load(open(os.path.join(work, "g0", f"blk.{l}.json"))) for l in layers}, runs=rows)
json.dump(rep, open(os.path.join(work, "g0", "receipt.json"), "w"), indent=1)
for r in rows: print(f"{r['run']}: {r['delta']:+.4f} nats (standard error {r['se']:.4f}), bar +{r['bar']:.4f}: {r['verdict']}")
EOF
stamp "G0 receipt: $work/g0/receipt.json"
