#!/bin/bash
# Follow a complete physical panel on the same GPU. Keep the first pair as warmup.
# One pair is a screen only, even when both outputs match.
set -euo pipefail
device=$1
case "$device" in
  4060) batch=128; pairs=4 ;;
  5060) batch=64;  pairs=1 ;;
  5070) batch=64;  pairs=4 ;;
  *) exit 2 ;;
esac
test ! -e thin
while ! grep -q '^finished [0-9]' measure.log; do sleep 2; done
test "$(tail -1 measure.log)" = 'finished 0'
mkdir -p thin/results
cp results/{device.csv,pins.log} thin/results/
ln -s ../{ptx,ptx8,base,base.dpf,table.dpf,base.sha,table.sha} thin/
for file in *.ids; do ln -s "../$file" thin/; done
cp dot2 thin/tier
cp thin.manifest thin/manifest
cd thin
sha256sum -c manifest > results/manifest.log
source ../execute "$batch"
for ((i=0;i<pairs;i++)); do
    order="base tier"
    if ((i%2));then order="tier base";fi
    for arm in $order;do
        trial "$arm$i" "$arm" 65536 "$paired_batch" w65536.ids
    done
    same "base$i" "tier$i"
done
