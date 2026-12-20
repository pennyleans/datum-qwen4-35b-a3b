#!/bin/bash
# Run after measurements. We use the same checked model files in this staging directory.
set -euo pipefail
export OMP_NUM_THREADS=10 OMP_WAIT_POLICY=PASSIVE
mkdir boundary
finish() {
    status=$?
    (cd boundary && sha256sum *.log *.jsonl *.csv > SHA256SUMS)
    echo "boundary finished $status"
}
trap finish EXIT
test "$(tail -1 measure.log)" = 'finished 0'
cp boundary.sha boundary/pins.sha
sha256sum -c boundary.sha > boundary/manifest.log
cp results/pins.log boundary/pins.log
cmp results/pins.sha manifest
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > boundary/device.csv
grep -m1 '^model name' /proc/cpuinfo > boundary/host.log
run() {
    local name=$1 device=$2 duration=$3
    date -u +%FT%TZ
    echo "begin $name"
    timeout "$duration" "./$name" "$device" 8 4096 128 248046 248044 0 base.dpf table.dpf \
        < boundary.ids >"boundary/$name.jsonl" 2>"boundary/$name.log"
    test "$(wc -l <"boundary/$name.jsonl")" = 1
    echo "done $name"
}
run base ptx8/df_fwd.ptx 160
run tier ptx/df_fwd.ptx 160
run trace-tier ptx/df_fwd.ptx 160
run trace-cpu 10 1450
