#!/bin/bash
# Follow a checked 16 GB run in a separate directory, with the same control.
set -euo pipefail
test ! -e results
mkdir results
cp ../results/{device.csv,pins.log} results/
sha256sum -c manifest >results/manifest.log
source ./functions.sh
run audit audit newptx 16384 128 sanity.ids
cmp <(grep '^decode ' results/audit.log) trace.ref
cmp <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' results/audit.jsonl) \
    <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' ../results/live.jsonl)
run baseA base ptx8 4096 64 generation.ids
run tierA tier ptx 4096 64 generation.ids
same baseA tierA
run nibA tier newptx 4096 64 generation.ids
same baseA nibA
run nibB tier newptx 4096 64 generation.ids
same baseA nibB
run tierB tier ptx 4096 64 generation.ids
same baseA tierB
run baseB base ptx8 4096 64 generation.ids
same baseA baseB
