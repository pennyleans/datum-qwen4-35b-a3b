#!/bin/bash
# Use a fresh staging folder on the same checked GPU after the isolation panel.
set -euo pipefail
test ! -e results
mkdir results
cp ../results/{device.csv,pins.log} results/
sha256sum -c manifest >results/manifest.log
source ./functions.sh
./live_test ptx/df_fwd.ptx | tee results/stress.log
run hit audit ptx 16384 128 sanity.ids
cmp <(grep '^decode ' results/hit.log) trace.ref
same_reference() {
    cmp <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "results/$1.jsonl") \
        <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "../results/$2.jsonl")
}
same_reference hit audit
run controlA resolve resolvedptx 4096 64 generation.ids
same_reference controlA baseA
run hitA tier ptx 4096 64 generation.ids
same controlA hitA
run hitB tier ptx 4096 64 generation.ids
same controlA hitB
run controlB resolve resolvedptx 4096 64 generation.ids
same controlA controlB
