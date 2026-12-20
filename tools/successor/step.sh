#!/bin/bash
# Run in a new staging directory. Input packs include generation.ids from hardware.py.
set -euo pipefail
source ./physical.sh 128
trial live tier 16384 128 sanity.ids
same live control
trial decA base 4096 64 generation.ids
trial decB tier 4096 64 generation.ids
same decA decB
trial mid tier 65536 128 w65536.ids
same mid base0
trial fast tier 65536 768 w65536.ids
same fast base0
