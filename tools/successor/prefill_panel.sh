#!/bin/bash
# Compare the same two decode kernels with and without packed prefill lookups.
set -euo pipefail
test ! -e results
mkdir results
cp ../results/{device.csv,pins.log} results/
sha256sum -c manifest >results/manifest.log
source ./functions.sh
declare -A dir=([base]=ptx8 [resolve]=resolvedptx [tier]=ptx)
for round in A B; do
    order=(base resolve tier)
    if [[ "$round" == B ]];then order=(tier resolve base);fi
    for name in "${order[@]}"; do
        run "$name$round" "$name" "${dir[$name]}" 65536 128 pack.ids
        same baseA "$name$round"
    done
done
