#!/bin/sh
# 00-fidelity on the card: block scales refit for LAYERS (tools/train_mod.py), then the held-out NLL of the base and
# of the base with the new mod in front, paired position by position (tools/nll.py).
# usage: sh tools/mod_fid.sh WORK MODEL.gguf TABLE.gguf_file TEACHER.gguf CALIB.ids HELDOUT.ids EVAL_DIR
#   TEACHER the stock file that holds the routed experts (or any file whose expert banks gtcal decodes);
#   CALIB one sequence a line (tools/gt_corpus.py calib.ids); HELDOUT one text a line, none of it in CALIB;
#   EVAL_DIR the eval prompts (tools/think.py prompts, dev slices and --holdout): CALIB must not hold any of them
#   (tools/mod_scrub.py), or the run stops.
# Environment: LAYERS (comma list, default 7), FIRST (calibration sequences taken from the top, default 64),
#   SEQ (2048), BATCH (taps, 64), GROUP (layers a tap pass, 4), MOD_NAME (gt1-fidelity-scales), PY (python3 with numpy), CC,
#   CPU (1: taps and scores on the CPU, THREADS, default all; the scores equal the card's), BASE_NPZ (the base's
#   per-position scores on the same held-out ids, from an earlier run, e.g. receipts/r3/heldout-nll.npz for GT1:
#   used instead of scoring the base again, since the forward pass is bit-exact on every backend).
# Each step is skipped when its output exists, so a run that stops resumes. Writes WORK/receipt.json.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 7 ] || { echo "usage: sh tools/mod_fid.sh WORK MODEL.gguf TABLE.gguf_file TEACHER.gguf CALIB.ids HELDOUT.ids EVAL_DIR" >&2; exit 2; }
work=$1; model=$2; table=$3; teacher=$4; calib=$5; held=$6; eval=$7
PY=${PY:-python3}; layers=${LAYERS:-7}; first=${FIRST:-64}; seq=${SEQ:-2048}; batch=${BATCH:-64}; group=${GROUP:-4}
name=${MOD_NAME:-gt1-fidelity-scales}      # not NAME: some shells export the machine name there
out=$work/build; sc=$work/scores
mkdir -p "$out" "$sc" "$work/mod"
. "$here/tools/cc.sh"
stamp() { echo "$(date -u +%H:%M:%SZ) $*"; }

be=ref; fl=""; extra=""
grep -qw avx2 /proc/cpuinfo 2>/dev/null && { be=avx2; fl="-mavx2 -mfma -DDF_AVX2"; extra="$here/src/df_avx2.c"; }
base="-std=c17 -ffp-contract=off -O2 -I$here/src"
fwd="$here/src/df_model.c $here/src/df_mod.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
ptx=$here/ptx/df_fwd.ptx
threads=${THREADS:-$( (getconf _NPROCESSORS_ONLN || echo 1) 2>/dev/null | head -1)}
if [ "${CPU:-0}" = 1 ]; then
    $cc $base $fl -fopenmp "$here/src/gtcal.c" $fwd $extra -lm -o "$out/gtcal"
    $cc $base $fl -fopenmp "$here/src/m2.c" $fwd $extra -lm -o "$out/m2"
    taps="--threads $threads"; where=$be
else
    $cc $base $fl -fopenmp -DDF_CUDA "$here/src/gtcal.c" "$here/src/df_card.c" $fwd $extra -ldl -lm -o "$out/gtcal"
    $cc $base $fl -fopenmp -DDF_CUDA "$here/src/m3.c" "$here/src/df_card.c" $fwd $extra -ldl -lm -o "$out/m3"
    taps="--ptx $ptx --batch $batch"; where=card
fi
stamp "built ($where, $($cc --version | head -1))"
$PY -c "import time, numpy as np
a = np.random.default_rng(0).standard_normal((2048, 2048), np.float32); a @ a; t = time.time(); [a @ a for _ in range(4)]
print(f'numpy {np.__version__}: {4 * 2 * 2048 ** 3 / (time.time() - t) / 1e9:.0f} GFLOP/s float32 (the Grams and the refit are matrix products)')"

# ---- the calibration ids, scrubbed against every eval prompt ----
[ -f "$work/calib.ids" ] || head -n "$first" "$calib" > "$work/calib.ids"
[ "$(wc -l < "$work/calib.ids")" -eq "$first" ] || { echo "refused: $calib holds fewer than FIRST=$first sequences" >&2; exit 1; }
set -- "$eval"/*.ids
[ -f "$1" ] || { echo "refused: no eval prompts (*.ids) in $eval" >&2; exit 1; }
$PY "$here/tools/mod_scrub.py" --eval "$@" --scan "$work/calib.ids" --json "$work/scrub.json" ||
    { echo "refused: the calibration ids hold eval text (see $work/scrub.json)" >&2; exit 1; }
stamp "scrub: no calibration sequence holds an eval prompt ($# eval files)"

# ---- the mod ----
[ -f "$work/mod/$name.mod.gguf" ] || $PY "$here/tools/train_mod.py" scales --layers "$layers" --ids "$work/calib.ids" \
    --model "$model" --table "$table" --gtcal "$out/gtcal" --out "$work/mod" --seq "$seq" $taps \
    --teacher "$teacher" --group "$group" --name "$name"
stamp "mod: $work/mod/$name.mod.gguf"

# ---- held-out NLL, base and mod, logits through a pipe ----
vocab=$($PY -c "import sys; sys.path.insert(0, '$here/tools'); import gguf_lite as G
for p in sys.argv[1:]:
    kv = {k: v for k, _, v in G.read(p)[0]}
    if 'tokenizer.ggml.tokens' in kv: print(len(kv['tokenizer.ggml.tokens'][1])); break" "$model" "$table")
one() {       # ids file, score name, files: logits through a pipe into per-position scores, never on disk
    f=$1; n=$2; shift 2
    p=$work/fifo/$n; mkdir -p "$work/fifo"; rm -f "$p"; mkfifo "$p"   # nll.py names the scores after the pipe: sc/$n.npz
    $PY "$here/tools/nll.py" --save "$sc" "$f" "$vocab" "$p" < /dev/null > /dev/null &
    q=$!; rc=0
    if [ "${CPU:-0}" = 1 ]; then "$out/m2" --backend "$be" --threads "$threads" --prefill --ids "$f" --logits "$p" "$@" < /dev/null >> "$work/run-$n.txt" || rc=$?
    else "$out/m3" --ptx "$ptx" --prefill --batch 64 --ids "$f" --seqs --logits "$p" "$@" < /dev/null >> "$work/run-$n.txt" || rc=$?
    fi
    [ "$rc" = 0 ] || kill $q 2>/dev/null || :
    wait $q || rc=1
    rm -f "$p"
    [ "$rc" = 0 ] || { echo "refused: $n: the forward pass or the scorer failed (see $work/run-$n.txt)" >&2; exit 1; }
}
score() {    # every held-out text from position 0: on the card in one load (--seqs), on the CPU one text a run
    nm=$1; shift          # one() sets n
    [ -f "$sc/$nm.npz" ] && return 0
    stamp "score $nm"
    if [ "${CPU:-0}" != 1 ]; then one "$held" "$nm" "$@"; return 0; fi
    k=0
    while read -r t; do k=$((k + 1)); printf '%s\n' $t > "$sc/seq.ids"; one "$sc/seq.ids" "$nm.$k" "$@"; done < "$held"
    $PY - "$sc" "$nm" "$k" <<'PYEOF'
import os, sys
import numpy as np
d, n, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
z = [np.load(os.path.join(d, f"{n}.{i}.npz")) for i in range(1, k + 1)]
np.savez(os.path.join(d, n + ".npz"), nll=np.concatenate([x["nll"] for x in z]), hit=np.concatenate([x["hit"] for x in z]))
for i in range(1, k + 1): os.remove(os.path.join(d, f"{n}.{i}.npz"))
PYEOF
}
if [ -n "${BASE_NPZ:-}" ] && [ ! -f "$sc/base.npz" ]; then cp "$BASE_NPZ" "$sc/base.npz"; stamp "base scores from $BASE_NPZ"; fi
score base "$model" "$table"
score mod "$work/mod/$name.mod.gguf" "$model" "$table"
$PY "$here/tools/nll.py" "$held" "$vocab" "$sc/base.npz" "$sc/mod.npz" | tee "$work/nll.txt"

$PY - "$work" "$name" "$model" "$table" "$teacher" "$held" "$layers" "$here" "$where" <<'EOF'
import glob, hashlib, json, os, subprocess, sys
import numpy as np
w, name, model, table, teacher, held, layers, here, where = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
b, m = (np.load(os.path.join(w, "scores", f"{k}.npz"))["nll"] for k in ("base", "mod"))
if b.size != m.size: sys.exit(f"refused: the base scores hold {b.size} positions, the mod's {m.size}")
d = m - b
rep = dict(layers=layers, scored_on=where, model=sha(model), table=sha(table), teacher=sha(teacher), calib=sha(os.path.join(w, "calib.ids")),
           heldout=sha(held), mod=sha(os.path.join(w, "mod", name + ".mod.gguf")), positions=int(b.size),
           nll_base=float(b.mean()), nll_mod=float(m.mean()), delta=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(d.size)),
           scrub=json.load(open(os.path.join(w, "scrub.json")))["hits"],
           layer_reports={os.path.basename(p): json.load(open(p)) for p in sorted(glob.glob(os.path.join(w, "mod", "blk.*.scales.json")))})
rep["source_commit"] = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump(rep, open(os.path.join(w, "receipt.json"), "w"), indent=1)
print(f"held-out NLL: base {rep['nll_base']:.6f}, mod {rep['nll_mod']:.6f}, change {rep['delta']:+.6f} (SE {rep['se']:.6f}) over {rep['positions']} positions")
EOF
