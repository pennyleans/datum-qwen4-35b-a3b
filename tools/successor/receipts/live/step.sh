#!/bin/bash
set -euo pipefail
cd /root/eval/step
sha256sum -c manifest > results/manifest.log
cp ../results/{pins.log,device.csv} results/
source <(sed '/^if \[\[ .* == follow /,$d' physical.sh)
trial live tier 16384 128 sanity.ids
same live control
trial decA base 4096 64 generation.ids
trial decB tier 4096 64 generation.ids
same decA decB
trial mid tier 65536 128 w65536.ids
same mid base0
trial fast tier 65536 768 w65536.ids
same fast base0
