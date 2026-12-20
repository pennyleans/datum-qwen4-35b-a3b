#!/bin/bash
# Run from fresh staging with public prompts only and the verified model pair.
set -euo pipefail
test ! -e results
sha256sum -c manifest >/dev/null
test -s december.ids && test -s read.ids
mkdir results
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv > results/device.csv
sha256sum -c weights.sha >results/pins.log
sha256sum -c code.sha >results/questions.log
cp code.sha results/questions.sha
cat december.ids read.ids >code.ids
source ./physical.sh 128
trial code tier 16384 768 code.ids
