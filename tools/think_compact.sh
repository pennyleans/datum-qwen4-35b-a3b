#!/bin/sh
# 05-think-compact on the card, from the base's own thinking: training prompts (nvidia/OpenScience four-choice
# questions, scrubbed against every eval prompt), the base's thinking-on answers to them (tools/think.sh; DRAWS
# of each), the points to train at (train_think.py plan, or best when DRAWS > 1: the shortest right draw of each
# question), the records of LAYERS at those points (gtcal tap-res-card), the mod (train_think.py train) and a
# probe of Datum's own logits under it on PROBE held-out lines (train_think.py probe). With BASE_OUT, then a screen
# of the base's dev answers under the mod in one prefill each (think.sh SCREEN=1: where the mod's picks first part
# from the base's, and where it picks </think> when the base thought on), and, when the mod closes early on at least
# a tenth of them (GATE=0: always), the dev slices again with the mod in front (each answer drawn from where it
# parts from the base's), judged, graded and paired with the base's (tools/mod_ratchet.py).
# usage: sh tools/think_compact.sh WORK MODEL.dpf TABLE.dpf DATA EVAL_DIR [BASE_OUT]
#   DATA holds osci.jsonl (fetched when missing: think.py fetch-train, 48 MB) and the eval datasets (for grading);
#   EVAL_DIR the eval prompts (think.py prompts: the dev slices and --holdout), which no training prompt may hold
#   (tools/mod_scrub.py), or the run stops; BASE_OUT the base's dev answers and grades (think.sh and think.py grade).
# Environment: N (training prompts, 96), MAX (most answer ids of a training answer, 4096), DEV_MAX (8192) and
#   DEV_SEED (0): the base's dev run values, TEMPERATURE (0.6), PY (python3, standard library), TORCH (python with
#   torch and numpy), HARD=1 (the hard training slice), DRAWS (answers a question, 1; the first with seeds
#   0 .. N-1, draw d with 100000 d + n), LAYERS (the tapped and trained layers, the last trunk layer last: one,
#   A-B or a comma list, default LAYER), BATCH (taps a pass, 256), EXPERTS (a layer, 8), MAX_MB (the mod's
#   tensors, 64), STEPS (300), ALPHA (0.5), FLIPS (trits a step, 2000), EVERY (20), KL_BUDGET (0.02), PROBE
#   (held-out lines of at most 1024 ids for the probe, 6; 0: none), DEV_SLICES (the dev slices to run, e.g.
#   "gpqa-dev"; default every slice of BASE_OUT), BASE_SHA (the model file's SHA-256, else hashed by the trainer),
#   LAYER (39), CLOSE_ID (the id of </think>, else from the tokenizer), PREP=1 (stop after the scrub and the
#   layer check: no card work), GATE (1: no dev legs unless the screen finds early closes in a tenth of the base's
#   dev answers), CC, CPU=1 (taps, training and probe on the CPU).
# Each step is skipped when its output exists, so a stopped run resumes.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 5 ] || [ $# -eq 6 ] || { echo "usage: sh tools/think_compact.sh WORK MODEL.dpf TABLE.dpf DATA EVAL_DIR [BASE_OUT]" >&2; exit 2; }
work=$1; model=$2; table=$3; data=$4; eval=$5; base_out=${6:-}
PY=${PY:-python3}; TORCH=${TORCH:-$PY}; n=${N:-96}; batch=${BATCH:-256}
tb=osci-${HARD:+hard}$n           # the training slice: HARD=1 takes it from the fifth with the longest reference solutions
out=$work/build; plan=$work/plan; mod=$work/mod/05-think-compact.mod.dpf
mkdir -p "$out" "$plan" "$work/mod"
. "$here/tools/cc.sh"
stamp() { echo "$(date -u +%H:%M:%SZ) $*"; }

build_tok
base="-std=c17 -ffp-contract=off -O2 -I$here/src"
fl=""; extra=""
grep -qw avx2 /proc/cpuinfo 2>/dev/null && { fl="-mavx2 -mfma -DDF_AVX2"; extra="$here/src/df_avx2.c"; }
fwd="$here/src/df_model.c $here/src/df_mod.c $here/src/df_gguf.c $here/src/df_math.c $here/src/df_trig.c $here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c"
if [ "${CPU:-0}" = 1 ]; then
    $cc $base $fl -fopenmp "$here/src/gtcal.c" $fwd $extra -lm -o "$out/gtcal"
    tap="tap-res"; arg=${THREADS:-$( (getconf _NPROCESSORS_ONLN || echo 1) 2>/dev/null | head -1)}; ptx=""; dev=cpu
else
    $cc $base $fl -fopenmp -DDF_CUDA "$here/src/gtcal.c" "$here/src/df_card.c" $fwd $extra -ldl -lm -o "$out/gtcal"
    tap="tap-res-card"; arg=$batch; ptx=$here/ptx/df_fwd.ptx; dev=cuda
fi
close=${CLOSE_ID:-$(printf '%s' '</think>' | "$out/tok" "$model" encode --special)}
case $close in *' '*|'') echo "the model file has no single token </think>" >&2; exit 1 ;; esac
last=${LAYER:-39}      # the last trunk layer (Qwen4-35B-A3B: 40 trunk layers); the trainer refuses any other
layers=${LAYERS:-$last}; draws=${DRAWS:-1}
stamp "built (gtcal $tap, </think> = $close, last trunk layer $last, layers $layers, $draws draws a question)"
# every trained layer's routed banks must be GT1_XS or GT2_XS (the trainer moves their trits)
"$PY" -c "
import sys; sys.path.insert(0, '$here/tools'); import gguf_lite as G
spec, last, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
L = []
for part in spec.split(','):
    a, _, b = part.partition('-'); L += range(int(a), int(b or a) + 1)
if L != sorted(set(L)) or L[-1] != last: sys.exit(f'refused: LAYERS {spec} must ascend and end at the last trunk layer {last}')
ts = {}
for p in files:
    for t in G.read(p)[1]: ts.setdefault(t['name'], t['type'])
names = lambda l: ((f'blk.{l}.ffn_gate_up_exps.weight',) if f'blk.{l}.ffn_gate_up_exps.weight' in ts else (f'blk.{l}.ffn_gate_exps.weight', f'blk.{l}.ffn_up_exps.weight')) + (f'blk.{l}.ffn_down_exps.weight',)
bad = [f'{n} type {ts[n]}' for l in L for n in names(l) if n in ts and ts[n] not in (1001, 1002)]
miss = [l for l in L if f'blk.{l}.ffn_down_exps.weight' not in ts]
if bad or miss: sys.exit('refused: trained layers need GT1_XS or GT2_XS routed banks: ' + ', '.join(bad + [f'no blk.{l} banks' for l in miss]))
print('layers', ' '.join(map(str, L)), 'have GT1_XS or GT2_XS routed banks')
" "$layers" "$last" "$model" "$table"

# ---- the training prompts, scrubbed against every eval prompt ----
[ -s "$data/osci.jsonl" ] || "$PY" "$here/tools/think.py" fetch-train "$data" 48
[ -s "$work/$tb.ids" ] || "$PY" "$here/tools/think.py" prompts "$data" "$out/tok" "$model" "$work" --train "${HARD:+hard}$n"
set -- "$eval"/*.ids
[ -f "$1" ] || { echo "refused: no eval prompts (*.ids) in $eval" >&2; exit 1; }
"$PY" "$here/tools/mod_scrub.py" --eval "$@" --scan "$work/$tb.ids" --json "$work/scrub.json" ||
    { echo "refused: a training prompt holds eval text (see $work/scrub.json)" >&2; exit 1; }
stamp "scrub: no training prompt holds an eval prompt ($# eval files)"
[ "${PREP:-0}" = 1 ] && { stamp "PREP=1: stopped before the card steps"; exit 0; }

# ---- the base's answers to them (one load a set of draws; resumes after the last whole line) ----
[ "$(grep -c . "$work/$tb.answers" 2>/dev/null || echo 0)" = "$n" ] ||
    MAX=${MAX:-4096} sh "$here/tools/think.sh" "$work" "$tb" "$model" "$table"
stamp "answers: $work/$tb.answers"
benches=$tb
if [ "$draws" -gt 1 ]; then          # draws 1 .. DRAWS-1 of every question in one bench, seed 100000 d + n
    xb=$tb-x$((draws - 1)); benches="$tb $xb"
    if [ ! -s "$work/$xb.seeds" ]; then
        : > "$work/$xb.ids.part"; : > "$work/$xb.tasks.part"; : > "$work/$xb.seeds.part"
        for d in $(seq 1 $((draws - 1))); do
            cat "$work/$tb.ids" >> "$work/$xb.ids.part"; cat "$work/$tb.tasks" >> "$work/$xb.tasks.part"
            awk -v d="$d" 'NF { print 100000 * d + NR - 1 }' "$work/$tb.ids" >> "$work/$xb.seeds.part"
        done
        mv "$work/$xb.ids.part" "$work/$xb.ids"; mv "$work/$xb.tasks.part" "$work/$xb.tasks"; mv "$work/$xb.seeds.part" "$work/$xb.seeds"
    fi
    [ "$(grep -c . "$work/$xb.answers" 2>/dev/null || echo 0)" = "$(grep -c . "$work/$xb.ids")" ] ||
        SEEDS="$work/$xb.seeds" MAX=${MAX:-4096} sh "$here/tools/think.sh" "$work" "$xb" "$model" "$table"
    stamp "answers: $work/$xb.answers ($((draws - 1)) more draws a question)"
fi

# ---- the points, their records, the mod, the probe ----
if [ "$draws" -gt 1 ]; then pcmd=best; else pcmd=plan; fi
[ -s "$plan/plan.json" ] || "$TORCH" "$here/tools/train_think.py" $pcmd --tok "$out/tok" --model "$model" --out "$plan" "$work" $benches
stamp "plan ($pcmd): $(cat "$plan/plan.json" | tr -d '\n ')"
[ -s "$plan/taps.res" ] || { "$out/gtcal" $tap "$layers" "$arg" "$plan/plan.ids" "$plan/plan.at" $ptx "$model" "$table" > "$plan/taps.res.part" &&
    mv "$plan/taps.res.part" "$plan/taps.res"; }
stamp "taps: $plan/taps.res ($(wc -c < "$plan/taps.res") bytes, layers $layers)"
[ -s "$mod" ] || "$TORCH" "$here/tools/train_think.py" train --gtcal "$out/gtcal" --taps "$plan/taps.res" --kinds "$plan/plan.kinds" \
    --next "$plan/plan.next" --close "$close" --out "$work/mod" --experts "${EXPERTS:-8}" --max-mb "${MAX_MB:-64}" \
    --steps "${STEPS:-300}" --alpha "${ALPHA:-0.5}" --dev "$dev" --flips "${FLIPS:-2000}" --every "${EVERY:-20}" \
    --kl-budget "${KL_BUDGET:-0.02}" ${BASE_SHA:+--base-sha "$BASE_SHA"} "$model" "$table" 2>&1 | tee "$work/mod/train.log"
[ -s "$mod" ] || { echo "no mod written (see $work/mod/train.log)" >&2; exit 1; }
stamp "mod: $mod $(sha256sum "$mod" | cut -c1-16)"
# the probe: Datum's logits under the mod, every position of up to PROBE held-out lines (the trainer holds out
# every fourth line), at most 1024 ids each; the rows go through a pipe, never to disk on the card
probe=${PROBE:-6}
if [ "$probe" -gt 0 ] && [ ! -s "$work/mod/probe.json" ]; then
    pl=$(awk -v k="$probe" 'NF && (NR - 1) % 4 == 3 && NF <= 1024 && c < k { printf "%s%d", c++ ? "," : "", NR - 1 }' "$plan/plan.ids")
    if [ -n "$pl" ]; then
        echo "$pl" | tr ',' '\n' | awk 'NR == FNR { w[$1 + 1] = 1; next } w[FNR]' - "$plan/plan.ids" > "$work/mod/probe.ids"
        pargs="--gtcal $out/gtcal --taps $plan/taps.res --kinds $plan/plan.kinds --next $plan/plan.next --at $plan/plan.at --ids $plan/plan.ids --lines $pl --mod $mod --close $close --out $work/mod/probe.json --dev $dev"
        if [ "${CPU:-0}" = 1 ]; then
            $cc $base $fl -fopenmp "$here/src/m2.c" $fwd $extra -lm -o "$out/m2"
            : > "$work/mod/probe.f32"
            while read -r line; do
                echo "$line" > "$work/mod/probe1.ids"
                "$out/m2" --backend "$([ -n "$fl" ] && echo avx2 || echo ref)" --threads "$arg" --prefill --ids "$work/mod/probe1.ids" --logits "$work/mod/probe1.f32" "$mod" "$model" "$table" > /dev/null
                cat "$work/mod/probe1.f32" >> "$work/mod/probe.f32"
            done < "$work/mod/probe.ids"
            "$TORCH" "$here/tools/train_think.py" probe $pargs --logits "$work/mod/probe.f32" "$model" "$table" 2>&1 | tee "$work/mod/probe.log"
            rm -f "$work/mod/probe.f32" "$work/mod/probe1.f32" "$work/mod/probe1.ids"
        else
            $cc $base $fl -fopenmp -DDF_CUDA "$here/src/m3.c" "$here/src/df_card.c" $fwd $extra -ldl -lm -o "$out/m3"
            fifo=$work/mod/probe.fifo; rm -f "$fifo"; mkfifo "$fifo"
            "$TORCH" "$here/tools/train_think.py" probe $pargs --logits "$fifo" "$model" "$table" > "$work/mod/probe.log" 2>&1 &
            q=$!
            "$out/m3" --ptx "$ptx" --prefill --batch 64 --seqs --ids "$work/mod/probe.ids" --logits "$fifo" "$mod" "$model" "$table" > "$work/mod/probe-m3.txt" 2>&1 &
            r=$!
            pq=0; wait $q || pq=$?
            [ "$pq" = 0 ] || kill $r 2>/dev/null || :      # a scorer that stopped early leaves m3 waiting on the pipe
            wait $r || :
            [ "$pq" = 0 ] || echo "the probe failed (see $work/mod/probe.log and probe-m3.txt); going on" >&2
            rm -f "$fifo"; cat "$work/mod/probe.log"
        fi
    fi
fi
[ -s "$work/mod/probe.json" ] && stamp "probe: $(tr -d '\n ' < "$work/mod/probe.json")"
[ -n "$base_out" ] || exit 0

# ---- the screen: the base's dev answers under the mod, one prefill each ----
dev_out=$work/dev
mkdir -p "$dev_out"
slices=""
for f in "$base_out"/*.grade.json; do
    b=$(basename "$f" .grade.json)
    case " ${DEV_SLICES:-$b} " in *" $b "*) slices="$slices $b" ;; esac
done
early=0; answers=0
for b in $slices; do
    cp -n "$base_out/$b.ids" "$base_out/$b.tasks" "$dev_out/"
    SEED=${DEV_SEED:-0} MAX=${DEV_MAX:-8192} MODS="$mod" ANSWERS="$base_out/$b.answers" SCREEN=1 WATCH=$close \
        sh "$here/tools/think.sh" "$dev_out" "$b" "$model" "$table"
    stamp "screen $b: $(awk '{ n++; same += $1 < 0; e += $4 >= 0; w += $5; c += $2; r += $3 }
        END { printf "%d of %d answers unchanged, %d picks of %d differ, </think> early in %d answers (%d places)", same, n, c, r, e, w }' "$dev_out/$b.screen")"
    early=$((early + $(awk '$4 >= 0' "$dev_out/$b.screen" | wc -l))); answers=$((answers + $(grep -c . "$dev_out/$b.screen")))
done
if [ "${GATE:-1}" = 1 ] && [ $((10 * early)) -lt "$answers" ]; then
    stamp "gate: the mod closes the thinking early in $early of $answers base answers (needs a tenth); no dev legs (GATE=0 runs them)"
    exit 0
fi

# ---- the dev slices with the mod in front, each answer drawn from where it parts from the base's ----
for b in $slices; do
    [ "$(grep -c . "$dev_out/$b.answers" 2>/dev/null || echo 0)" = "$(grep -c . "$dev_out/$b.ids")" ] ||
        SEED=${DEV_SEED:-0} MAX=${DEV_MAX:-8192} MODS="$mod" ANSWERS="$base_out/$b.answers" sh "$here/tools/think.sh" "$dev_out" "$b" "$model" "$table"
done
"$PY" "$here/tools/think.py" judge "$data" "$out/tok" "$model" "$dev_out"
for f in "$dev_out"/*-judge.ids; do
    [ -f "$f" ] || continue
    b=$(basename "$f" .ids)
    [ "$(grep -c . "$dev_out/$b.answers" 2>/dev/null || echo 0)" = "$(grep -c . "$f")" ] ||
        TEMPERATURE=0 MAX=8 sh "$here/tools/think.sh" "$dev_out" "$b" "$model" "$table"
done
"$PY" "$here/tools/think.py" grade "$data" "$out/tok" "$model" "$dev_out"
"$PY" "$here/tools/mod_ratchet.py" "$base_out" "$dev_out" --json "$work/ratchet.json"
