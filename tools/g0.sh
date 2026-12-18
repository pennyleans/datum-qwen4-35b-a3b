#!/bin/sh
# Gate G0 (spec 9, 9.1 rule 3): the routed experts of blk.0 alone, of blk.1 alone (GT1_XS gate and up,
# GT2_XS down) and the n-gram table as GT1_E128, each scored against the stock files on all 4,565
# positions of fixtures/p1.ids. Bars: +0.0020 nats for each layer, +0.0040 for the table.
# usage: sh tools/g0.sh MODEL.gguf TABLE.gguf_file WORK
# Environment: THREADS (default all), CC, PY (python3 with numpy), FIRST (calibration sequences, default 64),
#   REV (upstream revision of the BF16 checkpoint, default main), LAYERS (default "0 1"), IDS (the scored ids,
#   default fixtures/p1.ids), HELDOUT (N: score instead N sequences of 2,048 ids of the pinned held-out text of
#   tools/g0_heldout.json, files no calibration manifest holds, each sequence alone (from position 0); 9.1 rule 3, Q-7),
#   CARD (1: score with the card's forward pass, whose logits equal the CPU's; else the CPU's), GT2_TABLE (1: also
#   the n-gram table as GT2_E128, run "table2", same bar as the GT1_E128 table), GT4_TABLE (1: the same as
#   GT4_E128, run "table4"), TABLES ("NAME=FILE ...": more
#   n-gram table overlays to score, same bar; tools/ple_probe.py mix writes such probes).
# Each step is skipped when its output exists, so a run that stops resumes. Writes WORK/g0/receipt.json, or
# with HELDOUT WORK/g0/heldout/receipt.json.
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
fwd="$here/src/df_model.c $here/src/df_mod.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
$cc $base $fl -fopenmp "$here/src/m2.c" $fwd $extra -lm -o "$out/m2"
$cc $base $fl -fopenmp "$here/src/gtcal.c" $fwd $extra -lm -o "$out/gtcal"
ptx=$here/ptx/df_fwd.ptx
[ "${CARD:-0}" != 1 ] || { $cc $base $fl -fopenmp -DDF_CUDA "$here/src/m3.c" "$here/src/df_card.c" $fwd $extra -ldl -lm -o "$out/m3"; be=card; }
build_tok
stamp "built ($be, $threads threads, $($cc --version | head -1))"

# ---- calibration ids (6.2 rule 5) and the source hash ----
[ -f "$work/corpus/calib-first.ids" ] || $PY "$here/tools/gt_corpus.py" --model "$model" --tok "$out/tok" --out "$work/corpus" --first "$first"
[ -f "$work/source.sha256" ] || sha256sum "$model" | awk '{print $1}' > "$work/source.sha256"
src=$(cat "$work/source.sha256")
stamp "calibration ids ready; source $src"
# ---- the scored text: p1.ids, or the held-out sequences (no file of either calibration manifest) ----
run=p1; sc=$work/scores; rd=$work/g0
if [ "${HELDOUT:-0}" != 0 ]; then
    run=heldout; sc=$work/scores-heldout; rd=$work/g0/heldout; ids=$work/heldout/calib.ids
    $PY - "$here/tools/gt_corpus.json" "$here/tools/g0_heldout.json" <<'EOF'
import json, sys
a, b = ({(s["repo"], f["path"]) for s in json.load(open(p)) for f in s["files"]} for p in sys.argv[1:])
if a & b: sys.exit(f"refused: the held-out text shares files with the calibration manifest: {sorted(a & b)[:5]}")
EOF
    [ -f "$ids" ] || $PY "$here/tools/gt_corpus.py" --model "$model" --tok "$out/tok" --out "$work/heldout" \
        --manifest "$here/tools/g0_heldout.json" --n "$HELDOUT" --first "$HELDOUT"
    [ "$(wc -l < "$ids")" -eq "$HELDOUT" ] || { echo "refused: $ids holds $(wc -l < "$ids") sequences, not HELDOUT=$HELDOUT" >&2; exit 1; }
    stamp "held-out text ready: $HELDOUT sequences"
fi
mkdir -p "$sc" "$rd"

# ---- the overlays ----
for l in $layers; do
    [ -f "$work/g0/blk.$l.gt.gguf" ] && continue
    stamp "blk.$l: convert"
    $PY "$here/tools/quant_gt.py" layers --layers "$l" --ids "$work/corpus/calib-first.ids" --model "$model" --table "$table" \
        --gtcal "$out/gtcal" --out "$work/g0" --threads "$threads" --rev "$rev" --source-sha256 "$src"
done
[ -f "$work/g0/table.gt1.gguf" ] || [ -f "$sc/table.npz" ] || { stamp "table: convert"; $PY "$here/tools/quant_gt.py" table --gtcal "$out/gtcal" --threads "$threads" --model "$model" --table "$table" --out "$work/g0/table.gt1.gguf.part" --source-sha256 "$src"; mv "$work/g0/table.gt1.gguf.part" "$work/g0/table.gt1.gguf"; }
[ "${GT2_TABLE:-0}" != 1 ] || [ -f "$work/g0/table.gt2.gguf" ] || [ -f "$sc/table2.npz" ] || { stamp "table as GT2_E128: convert"
    $PY "$here/tools/quant_gt.py" table --type 1004 --gtcal "$out/gtcal" --threads "$threads" --model "$model" --table "$table" --out "$work/g0/table.gt2.gguf.part" --source-sha256 "$src"; mv "$work/g0/table.gt2.gguf.part" "$work/g0/table.gt2.gguf"; }
[ "${GT4_TABLE:-0}" != 1 ] || [ -f "$work/g0/table.gt4.gguf" ] || [ -f "$sc/table4.npz" ] || { stamp "table as GT4_E128: convert"
    $PY "$here/tools/quant_gt.py" table --type 1005 --gtcal "$out/gtcal" --threads "$threads" --model "$model" --table "$table" --out "$work/g0/table.gt4.gguf.part" --source-sha256 "$src"; mv "$work/g0/table.gt4.gguf.part" "$work/g0/table.gt4.gguf"; }

# ---- scoring: logits through a pipe, never on disk ----
vocab=$($PY -c "import sys; sys.path.insert(0, '$here/tools'); import gguf_lite as G
for p in sys.argv[1:]:
    kv = {k: v for k, _, v in G.read(p)[0]}
    if 'tokenizer.ggml.tokens' in kv: print(len(kv['tokenizer.ggml.tokens'][1])); break" "$model" "$table")
one() {      # one text: its logits through a pipe into per-position scores, never on disk
    f=$1; n=$2; shift 2
    rm -f "$work/$n"; mkfifo "$work/$n"
    $PY "$here/tools/nll.py" --save "$sc" "$f" "$vocab" "$work/$n" < /dev/null > /dev/null &
    q=$!; rc=0
    if [ "$be" = card ]; then "$out/m3" --ptx "$ptx" --prefill --batch 64 --ids "$f" --logits "$work/$n" "$@" < /dev/null >> "$rd/m2-$name.txt" || rc=$?
    else "$out/m2" --backend $be --threads "$threads" --prefill --ids "$f" --logits "$work/$n" "$@" < /dev/null >> "$rd/m2-$name.txt" || rc=$?
    fi
    [ "$rc" = 0 ] || kill $q 2>/dev/null || :      # a pass that refused before opening the pipe leaves the scorer waiting
    wait $q || rc=1
    rm -f "$work/$n"
    [ "$rc" = 0 ] || { echo "refused: $name, text $n: the forward pass or the scorer failed (see $rd/m2-$name.txt)" >&2; exit 1; }
}
score() {
    name=$1; shift
    [ -f "$sc/$name.npz" ] && return 0
    stamp "score $name ($run, $be)"
    : > "$rd/m2-$name.txt"
    if [ "$run" = p1 ]; then one "$ids" "$name" "$@"
    elif [ "$be" = card ]; then one "$ids" "$name" --seqs "$@"         # every sequence on one load of the weights
    else
        k=0
        while read -r q; do k=$((k + 1)); printf '%s\n' $q > "$sc/seq.ids"; one "$sc/seq.ids" "$name.$k" "$@"; done < "$ids"
        $PY - "$sc" "$name" "$k" <<'EOF'
import os, sys
import numpy as np
d, n, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
z = [np.load(os.path.join(d, f"{n}.{i}.npz")) for i in range(1, k + 1)]
np.savez(os.path.join(d, n + ".npz"), nll=np.concatenate([x["nll"] for x in z]), hit=np.concatenate([x["hit"] for x in z]))
for i in range(1, k + 1): os.remove(os.path.join(d, f"{n}.{i}.npz"))
EOF
    fi
    grep -E "^(logits digest|wall time|prefill)" "$rd/m2-$name.txt" | tail -2
}
score stock "$model" "$table"
for l in $layers; do score "blk$l" "$work/g0/blk.$l.gt.gguf" "$model" "$table"; done
score table "$work/g0/table.gt1.gguf" "$model" "$table"
[ "${GT2_TABLE:-0}" != 1 ] || score table2 "$work/g0/table.gt2.gguf" "$model" "$table"
[ "${GT4_TABLE:-0}" != 1 ] || score table4 "$work/g0/table.gt4.gguf" "$model" "$table"
extra=""
for t in ${TABLES:-}; do score "${t%%=*}" "${t#*=}" "$model" "$table"; extra="$extra ${t%%=*}"; done

# ---- receipt ----
set -- "$sc/stock.npz"
for l in $layers; do set -- "$@" "$sc/blk$l.npz"; done
set -- "$@" "$sc/table.npz"
[ ! -f "$sc/table2.npz" ] || set -- "$@" "$sc/table2.npz"
[ ! -f "$sc/table4.npz" ] || set -- "$@" "$sc/table4.npz"
for t in $extra; do set -- "$@" "$sc/$t.npz"; done
$PY "$here/tools/nll.py" "$ids" "$vocab" "$@" | sed "s#$sc/##" | tee "$rd/nll.txt"
$PY - "$work" "$here" "$layers" "$run" "$sc" "$rd" "$ids" "$be" "$extra" <<'EOF'
import hashlib, json, os, subprocess, sys
import numpy as np
work, here, layers, run, sc, rd, ids, be = sys.argv[1], sys.argv[2], sys.argv[3].split(), *sys.argv[4:9]
s = lambda n: np.load(os.path.join(sc, n + ".npz"))["nll"]
def digest(name):     # one text: its logits digest; several: the SHA-256 of their digests, one per line, in order
    d = [l.split()[2] for l in open(os.path.join(rd, f"m2-{name}.txt")) if l.startswith("logits digest")]
    return d[0] if len(d) == 1 else hashlib.sha256(("\n".join(d) + "\n").encode()).hexdigest()
base = s("stock"); rows = []
for name, bar in [(f"blk{l}", 0.0020) for l in layers] + [("table", 0.0040)] + [(t, 0.0040) for t in ("table2", "table4") if os.path.exists(os.path.join(sc, t + ".npz"))] + [(t, 0.0040) for t in sys.argv[9].split()]:
    d = s(name) - base; m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))
    verdict = "pass" if m <= bar else "miss"
    if se > bar: verdict += ", not resolved (standard error above the bar)"
    rows.append(dict(run=name, bar=bar, delta=m, se=se, verdict=verdict, logits_digest=digest(name)))
text = dict(name=run if run != "p1" else os.path.basename(ids), ids_sha256=hashlib.sha256(open(ids, "rb").read()).hexdigest(), sequences=sum(1 for _ in open(ids)) if run != "p1" else 1)
if run != "p1":
    h = json.load(open(os.path.join(work, "heldout", "corpus.json")))
    text.update(manifest_sha256=h["manifest_sha256"], sources=sorted({f"{u['repo']}@{u['commit'][:12]}:{u['path']}" for u in h["sources"]}))
rep = dict(gate="G0", commit=subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           text=text, engine=be, positions=int(base.size), stock_nll=float(base.mean()), stock_digest=digest("stock"),
           source_sha256=open(os.path.join(work, "source.sha256")).read().strip(),
           corpus=json.load(open(os.path.join(work, "corpus", "corpus.json")))["calib_first_ids_sha256"],
           layers={l: json.load(open(os.path.join(work, "g0", f"blk.{l}.json"))) for l in layers}, runs=rows)
json.dump(rep, open(os.path.join(rd, "receipt.json"), "w"), indent=1)
for r in rows: print(f"{r['run']}: {r['delta']:+.4f} nats (standard error {r['se']:.4f}), bar +{r['bar']:.4f}: {r['verdict']}")
EOF
stamp "G0 receipt: $rd/receipt.json"
