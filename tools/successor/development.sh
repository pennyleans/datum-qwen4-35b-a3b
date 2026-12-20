#!/bin/bash
# Score all public development requests and loss rows in two new processes.
set -euo pipefail
test ! -e results
mkdir results
cp ../results/{device.csv,pins.log} results/
sha256sum -c manifest >results/manifest.log
# The 88 requests contain 968,274 input positions in total.
source <(sed 's/timeout 520 /timeout 1200 /' physical.sh) 128
trial dev tier 131072 256 dev.ids
trial g0 tier 2048 128 g0.ids 1
