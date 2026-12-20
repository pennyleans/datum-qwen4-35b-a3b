#!/bin/bash
# Use a fresh staging folder on the same checked GPU after the isolation panel.
set -euo pipefail
test ! -e results
mkdir results
cp ../results/{device.csv,pins.log} results/
sha256sum -c manifest >results/manifest.log
source ./functions.sh
./live_test ptx/df_fwd.ptx | tee results/stress.log
run combo audit ptx 16384 128 sanity.ids
cmp <(grep '^decode ' results/combo.log) trace.ref
same_reference() {
    cmp <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "results/$1.jsonl") \
        <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "../results/$2.jsonl")
}
same_reference combo audit
run controlA base ptx8 4096 64 generation.ids
same_reference controlA baseA
run comboA tier ptx 4096 64 generation.ids
same controlA comboA
run comboB tier ptx 4096 64 generation.ids
same controlA comboB
run controlB base ptx8 4096 64 generation.ids
same controlA controlB
