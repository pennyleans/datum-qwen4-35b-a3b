#!/bin/sh
# Exact resume on a real model (generate --answers) against recorded answers, on one load.
# Each recorded answer runs four ways in one generate call: with one ID planted at index 0 (a full free
# decode), at half and at seven eighths of its length, and unchanged. A planted ID is the record's own
# plus one. Every line must print the record byte for byte: the model catches the planted ID and draws
# its own from there. With no records (RECORDS -), a free run makes them first (a second load).
# Per line seconds go to lines.tsv: a resume from a shared fraction s of an answer against the line's
# full free decode is a measured point of the replay cost.
# usage: SMP='--temp 0.6 --top-k 20 --top-p 0.95' sh tools/replay_planted.sh GEN PTX_OR_THREADS \
#            PROMPTS RECORDS|- SEEDS|- MAX STOP1 STOP2 VOCAB OUT MODEL [TABLE]
#   GEN      generate (src/ask.c) with --answers; PROMPTS: one prompt of IDs a line; RECORDS: one answer a
#            line, drawn with SMP (empty: greedy) and line q's seed (SEEDS, one a line; - : seed q)
set -eu
gen=$1; T=$2; prompts=$3; rec=$4; seeds=$5; max=$6; s1=$7; s2=$8; V=$9; out=${10}; shift 10
smp=${SMP:-}
mkdir -p "$out"
log() { printf '%s\n' "$*" | tee -a "$out/summary.txt"; }
n=$(awk 'NF' "$prompts" | wc -l | tr -d ' ')
if [ "$seeds" = - ]; then seq 0 $((n - 1)) > "$out/seeds"; else awk 'NF' "$seeds" > "$out/seeds"; fi
if [ "$rec" = - ]; then
    # shellcheck disable=SC2086
    "$gen" $smp ${smp:+--seeds "$out/seeds"} "$T" 0 "$max" "$s1" "$s2" "$@" < "$prompts" > "$out/records" 2> "$out/records.log"
    log "records: a free run of $n prompts, wall $(awk '/^wall time/ {print $3}' "$out/records.log") s"
    rec=$out/records
fi
# four variants of each line: planted at 0, at 1/2, at 7/8, none (k = -1)
awk 'NF' "$prompts" > "$out/p1"; awk 'NF' "$rec" > "$out/r1"
[ "$(wc -l < "$out/r1")" -eq "$n" ] || { log "FAIL: $n prompts, $(wc -l < "$out/r1") records"; exit 1; }
: > "$out/prompts4"; : > "$out/plant4"; : > "$out/want4"; : > "$out/seeds4"; : > "$out/kind4"
for f in 0 0.5 0.875 none; do
    cat "$out/p1" >> "$out/prompts4"; cat "$out/r1" >> "$out/want4"; cat "$out/seeds" >> "$out/seeds4"
    awk -v f=$f -v V="$V" -v kind="$out/kind4" '{ k = -1
        if (f != "none") { k = int(f * NF); if (k > NF - 2) k = NF - 2; if (k < 0) k = 0; $(k + 1) = ($(k + 1) + 1) % V }
        print f, NR, NF, k >> kind; print }' "$out/r1" >> "$out/plant4"
done
# shellcheck disable=SC2086
"$gen" $smp ${smp:+--seeds "$out/seeds4"} --answers "$out/plant4" --chunk 256 "$T" 0 "$max" "$s1" "$s2" "$@" < "$out/prompts4" > "$out/got4" 2> "$out/got4.log" ||
    { log "FAIL: generate refused (see got4.log)"; exit 1; }
paste -d'|' "$out/want4" "$out/got4" | awk -F'|' '{ print ($1 == $2) ? "equal" : "DIFFERS" }' > "$out/eq4"
awk '/^prompt [0-9]+:/ { print $8, $11, $13 }' "$out/got4.log" > "$out/time4"
{ echo "planted line recorded k equal kept recorded seconds"; paste -d' ' "$out/kind4" "$out/eq4" "$out/time4"; } > "$out/lines.tsv"
bad=$(grep -c DIFFERS "$out/eq4" || true)
log "one load, $((4 * n)) lines (sampler '${smp:-greedy}'), wall $(awk '/^wall time/ {print $3}' "$out/got4.log") s: $((4 * n - bad)) of $((4 * n)) equal to the record byte for byte"
awk 'NR > 1 { t[$1] += $8; c[$1]++ } END { for (f in t) printf "planted at %s: %d lines, %.3f s\n", f, c[f], t[f] }' "$out/lines.tsv" | sort | tee -a "$out/summary.txt"
[ "$bad" -eq 0 ] && log "ALL PASS" || { log "SOME FAIL"; exit 1; }
