#!/bin/bash
# Follow the frozen matrix. These extra runs are a tuning screen only.
set -euo pipefail
source ./execute 128
sha256sum -c manifest > results/manifest.log
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv > results/device.csv
for i in 12 4 32 8 20 12;do
    name=c$i
    if test -e results/c12.jsonl && test "$i" = 12;then name=again;fi
    trial "$name" "cp$i" 65536 128 w65536.ids
    cmp <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "results/$name.jsonl") \
        <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' reference.jsonl)
    echo "match $name reference"
done
