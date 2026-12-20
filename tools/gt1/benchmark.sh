#!/bin/bash
# Run from an unpacked Linux x86-64 bundle on a dedicated card.
set -euo pipefail
d=libexec
model=${DATUM_MODELS:-models}
mkdir results || { echo "Run in a fresh directory to preserve previous measurements." >&2; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader,nounits >results/device.csv
test "$(wc -l < results/device.csv)" = 1
head -1 results/device.csv
base="$model/Qwen4-35B-A3B-GT1.dpf"
table="$model/Qwen4-35B-A3B-GT1-engram.dpf"
pin() { awk -v key="$1" '$1==key{print $2}' DIGESTS; }
printf '%s  %s\n' "$(pin gt_model_file)" "$base" "$(pin gt_table_file)" "$table" |sha256sum -c - >results/files.log
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
date -u
"$d/m3" --ptx "$d/df_fwd.ptx" --ids "$d/model.ids" --prefill --batch 33 --greedy 27 "$base" "$table" >results/reference.log 2>&1
grep -Fx "logits digest $(pin gt_model_logits)" results/reference.log
for i in 0 1 2 3; do
  echo "trial $i"
  log="results/p1-$i"
  nvidia-smi --query-gpu=timestamp,memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits -lms 50 >"$log.csv" &
  monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true' EXIT
  "$d/m3" --ptx "$d/df_fwd.ptx" --ids "$d/p1.ids" --prefill --last --batch 768 --pick-card --greedy 255 "$base" "$table" >"$log.log" 2>&1
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" || true
  trap - EXIT
  test -s "$log.csv"
  grep -Fx 'ids digest c1c6343782bc3b13724d508ffb2380af9b5c1048626e1820d6eebcf4b980a24a (256 picks)' "$log.log"
  grep -F 'prefill 4566 tokens layer by layer, up to 768 in a pass' "$log.log"
  grep -E '^card time .*255 steps' "$log.log"
done
echo 'timings verified'
