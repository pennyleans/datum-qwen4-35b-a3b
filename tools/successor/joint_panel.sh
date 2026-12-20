#!/bin/bash
# Single-build correctness screen after the paired runs on the same GPU.
set -euo pipefail
test ! -e joint
sha256sum -c joint.sha
while ! grep -q '^panel finished [0-9]' thin.log; do sleep 2; done
test "$(tail -1 thin.log)" = 'panel finished 0'
test "$(tail -1 measure.log)" = 'finished 0'
mkdir -p joint/{ptx,results}
cp results/{device.csv,pins.log} joint/results/
ln -s ../{ptx8,base,base.dpf,table.dpf,base.sha,table.sha} joint/
for file in *.ids; do ln -s "../$file" joint/; done
cp joint-host joint/tier
cp joint-module joint/ptx/df_fwd.ptx
cp ptx/df_fwd80.ptx joint/ptx/
cp joint.manifest joint/manifest
cd joint
sha256sum -c manifest > results/manifest.log
source ../execute 64
compare() {
    local key=$1 expected=$2
    cmp <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "results/$key.jsonl") \
        <(sed -E 's/,"prefill_s":[^,]+,"decode_s":[^,]+//' "../results/$expected.jsonl")
    echo "match $key $expected"
}
trial live tier 16384 128 sanity.ids
compare live control
trial loss tier 2048 128 g0.ids 1
compare loss loss
trial big96 tier 98304 256 w98304.ids
compare big96 big96
trial big128 tier 131072 256 w131072.ids
compare big128 big128
read_edit 2
compare edit2 edit2
trial single tier 65536 64 w65536.ids
compare single base0
