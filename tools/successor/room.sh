#!/bin/bash
# Use any reclaimed space for a larger batch. Keep this single deployment
# comparison separate from the alternating, equal-batch runs.
set -euo pipefail
test ! -e room
mkdir room
for name in tier ptx base.dpf table.dpf w65536.ids manifest; do ln -s "../$name" "room/$name"; done
cp results/{device.csv,pins.log,base0.jsonl} room/
cd room
mkdir results
cp device.csv pins.log base0.jsonl results/
# Source only the common measurement and comparison functions.
source ../physical.sh 128
trial batch768 tier 65536 768 w65536.ids
same base0 batch768
