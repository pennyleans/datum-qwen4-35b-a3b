#!/bin/bash
# Compare intermediate states using identical placement, host, PTX61 and prompt.
set -euo pipefail
test ! -e results
mkdir results
cp ../results/{device.csv,pins.log} results/
sha256sum -c manifest >results/manifest.log
source ./functions.sh
run fixed prefix fixedptx 131072 256 w131072.ids
run split prefix ptx 131072 256 w131072.ids
run again prefix ptx 131072 256 w131072.ids
