#!/bin/bash
# One exclusive Linux GPU. No answer keys. Run from a fresh directory of staged inputs.
set -euo pipefail
export OMP_NUM_THREADS=5 OMP_WAIT_POLICY=PASSIVE
mkdir -p results
cp manifest results/pins.sha
finish() {
  code=$?
  (cd results && sha256sum *.jsonl *.log *.csv > SHA256SUMS)
  echo "panel finished $code"
}
trap finish EXIT
trial() {
    local name=$1 arm=$2 window=$3 batch=$4 file=$5 loss=${6:-0} ptx=ptx
    if [[ "$arm" == base ]]; then ptx=ptx8; fi
    local path=results/$name
    test ! -e "$path.jsonl"
    echo "$(date -u +%FT%TZ) $name $arm ctx $window batch $batch $file"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits -lms 50 >"$path.csv" &
    local mon=$! status=0
    timeout 520 ./"$arm" "$ptx/df_fwd.ptx" 8 "$window" "$batch" 248046 248044 "$loss" base.dpf table.dpf \
        < "$file" > "$path.jsonl" 2> "$path.log" || status=$?
    kill "$mon" 2>/dev/null || true
    wait "$mon" || true
    echo "$name exit $status"
    if ((status)); then tail -4 "$path.log"; return "$status"; fi
    test "$(wc -l <"$path.jsonl")" = "$(wc -l <"$file")" || return 2
    grep -E 'as one recorded graph|card memory' "$path.log" || return 2
}
same() {
    # All response IDs, prompt hashes, last-logit hashes, hit counts and loss sums.
    cmp <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "results/$1.jsonl") \
        <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "results/$2.jsonl")
    echo "match $1 $2"
}
trial live tier 16384 128 sanity.ids
trial control base 16384 128 sanity.ids
same live control
trial loss tier 2048 128 g0.ids 1
trial big96 tier 98304 256 w98304.ids
trial big128 tier 131072 256 w131072.ids
for i in 0 1 2 3; do
    order="base tier"
    if ((i%2)); then order="tier base"; fi
    for run in $order; do
        trial "${run}${i}" "$run" 65536 128 w65536.ids
    done
    same "base$i" "tier$i"
done
