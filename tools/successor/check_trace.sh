#!/bin/bash
# Conformance only. Timings include logit readback and hashing.
set -euo pipefail
export OMP_NUM_THREADS=5 OMP_WAIT_POLICY=PASSIVE
mkdir logits
cp trace.sha logits/pins.sha
sha256sum -c trace.sha >logits/manifest.log
finish() {
    rc=$?
    (cd logits && sha256sum *.jsonl *.log *.csv > SHA256SUMS)
    echo "finished $rc"
}
trap finish EXIT
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv >logits/device.csv
for run in base tier; do
    ptx=ptx
    if [[ "$run" = base ]];then ptx=ptx8;fi
    date -u
    timeout 116 "./trace-$run" "$ptx/df_fwd.ptx" 8 16384 128 248046 248044 0 base.dpf table.dpf \
        <sanity.ids >"logits/$run.jsonl" 2>"logits/$run.log"
    test "$(grep -c '^decode ' "logits/$run.log")" = 246
done
cmp <(grep '^decode ' logits/base.log) <(grep '^decode ' logits/tier.log)
