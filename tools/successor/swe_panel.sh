#!/bin/bash
# Both arms see the pinned prompts without test or judge data.
set -euo pipefail
test ! -e results
mkdir results
cp ../results/{device.csv,pins.log} results/
sha256sum -c manifest >results/manifest.log
source ./functions.sh
run original base ptx8 16384 768 issues.ids
run resolved tier ptx 16384 768 issues.ids
same original resolved
