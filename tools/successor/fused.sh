#!/bin/bash
# Use a fresh staging folder on the same checked GPU after the isolation panel.
set -euo pipefail
test ! -e results
mkdir results
cp ../results/{device.csv,pins.log} results/
sha256sum -c manifest >results/manifest.log
source ./functions.sh
run fused audit ptx 16384 128 sanity.ids
cmp <(grep '^decode ' results/fused.log) trace.ref
same_reference() {
    cmp <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "results/$1.jsonl") \
        <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "../results/$2.jsonl")
}
same_reference fused audit
run controlA resolve resolvedptx 4096 64 generation.ids
same_reference controlA baseA
run routeA tier ptx 4096 64 generation.ids
same controlA routeA
run routeB tier ptx 4096 64 generation.ids
same controlA routeB
run controlB resolve resolvedptx 4096 64 generation.ids
same controlA controlB
