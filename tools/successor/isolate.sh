#!/bin/bash
# One idle 24 GB card. Keep every response and digest, including failed checks.
set -euo pipefail
export OMP_NUM_THREADS=5 OMP_WAIT_POLICY=PASSIVE
finish() {
    status=$?
    (cd results && sha256sum *.jsonl *.log *.csv >SHA256SUMS)
    echo "panel finished $status"
}
trap finish EXIT
cp manifest results/pins.sha
run() {
    local key=$1 binary=$2 kernel=$3 ctx=$4 batch=$5 input=$6
    local out=results/$key status=0
    test ! -e "$out.jsonl"
    date -u "+%FT%TZ $key $binary $kernel $ctx $batch $input"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits -lms 50 >"$out.csv" &
    local pid=$!
    timeout 240 "./$binary" "$kernel/df_fwd.ptx" 8 "$ctx" "$batch" 248046 248044 0 base.dpf table.dpf \
        <"$input" >"$out.jsonl" 2>"$out.log" || status=$?
    kill "$pid" 2>/dev/null || true
    wait "$pid" || true
    if ((status)); then tail -4 "$out.log"; return "$status"; fi
    test "$(wc -l <"$out.jsonl")" = "$(wc -l <"$input")"
    grep 'as one recorded graph' "$out.log"
}
same() {
    cmp <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "results/$1.jsonl") \
        <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "results/$2.jsonl")
    echo "match $1 $2"
}
./live_test ptx/df_fwd.ptx | tee results/stress.log
run audit audit ptx 16384 128 sanity.ids
cmp <(grep '^decode ' results/audit.log) trace.ref
echo "full trace matches"
declare -A kernel=([base]=ptx8 [tier]=ptx [step]=stepptx [serial]=serialptx [idle]=serialptx [mapped]=serialptx [local]=serialptx)
for pass in A B; do
    order=(base mapped idle local serial step tier)
    if [[ $pass == B ]]; then order=(tier step serial local idle mapped base); fi
    for arm in "${order[@]}"; do
        run "$arm$pass" "$arm" "${kernel[$arm]}" 4096 64 generation.ids
        same baseA "$arm$pass"
    done
done
