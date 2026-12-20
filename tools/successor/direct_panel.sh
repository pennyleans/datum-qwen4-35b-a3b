#!/bin/bash
# Compare the same unmodified inputs across three direct kernel block sizes.
set -euo pipefail
test ! -e results
mkdir results
cp ../results/{device.csv,pins.log} results/
sha256sum -c manifest >results/manifest.log
source ./functions.sh
run audit audit ptx 16384 128 sanity.ids
cmp <(grep '^decode ' results/audit.log) trace.ref
for round in A B;do
    order=(resolve small tier large)
    if [[ "$round" == B ]];then order=(large tier small resolve);fi
    for name in "${order[@]}";do
        kernel=ptx
        if [[ $name == resolve ]];then kernel=resolvedptx;fi
        run "$name$round" "$name" "$kernel" 4096 64 generation.ids
        same resolveA "$name$round"
    done
done
