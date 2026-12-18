#!/bin/sh
# One shard of DG-2 on a fresh Linux machine with an NVIDIA card (24 GB or more), such as a rented one: fetch the
# two stock files from the Hub, check that this machine gives the pinned bytes (verify.sh, CPU and card), then
# convert LAYERS with tools/dg2.sh and stop after their overlays. Collect WORK/dg2/layers/blk.L.* of every
# shard into one WORK/dg2/layers beside the stock files and run tools/dg2.sh there to pack and check; its
# receipt says whether the shards share calibration ids, stock file, upstream revision and settings.
# usage: sh tools/dg2_box.sh LAYERS WORK
# Environment: REV (the upstream commit; required, so that every shard reads the same weights), GROUP (layers
#   per tap pass, default 2, about 9 GB of RAM each), NUMPY (the numpy release, default 2.5.3), THREADS
#   (default: this machine's CPUs, or its CPU quota), HUB (as verify.sh).
# Needs gcc, curl, python3 with venv and pip, an NVIDIA driver, and about 100 GB of disk.
# Writes WORK/dg2/layers/blk.L.* and WORK/dg2/box.json (this machine, its BLAS, the times of the steps).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 2 ] || { echo "usage: sh tools/dg2_box.sh LAYERS WORK" >&2; exit 2; }
layers=$1; work=$2
case ${REV:-} in ????????*) case $REV in *[!0-9a-f]*) echo "refused: REV is not a commit id" >&2; exit 2 ;; esac ;;
    *) echo "refused: set REV to the upstream commit" >&2; exit 2 ;; esac
mkdir -p "$work/dg2"
stamp() { echo "$(date -u +%H:%M:%SZ) $*"; echo "$(date -u +%s) $*" >> "$work/dg2/box.steps"; }
# CPUs: a CPU quota (a container) counts, and OpenMP waits passively under one (a spinning wait stalls there)
n=$(nproc)
q=max
if [ -r /sys/fs/cgroup/cpu.max ]; then read -r q p < /sys/fs/cgroup/cpu.max                  # cgroup v2
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then                                          # cgroup v1: -1 is no quota
    q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us); [ "$q" -gt 0 ] || q=max
fi
if [ "$q" != max ]; then c=$(( (q + p - 1) / p )); [ "$c" -lt "$n" ] && n=$c; export OMP_WAIT_POLICY=passive; fi
THREADS=${THREADS:-$n}; export THREADS OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-$THREADS}
stamp "start: layers $layers, $THREADS threads"
# ---- python with the pinned numpy (its wheel carries its own OpenBLAS) ----
venv=$work/venv
[ -x "$venv/bin/python3" ] || { python3 -m venv "$venv" && "$venv/bin/pip" install -q "numpy==${NUMPY:-2.5.3}"; }
stamp "numpy: $("$venv/bin/python3" -c 'import numpy; print(numpy.__version__)')"
# ---- the stock files, and this machine's bytes against the pins ----
models=$work/models
if [ ! -f "$work/verify.ok" ]; then
    CARD=1 OUT=$work/verify sh "$here/verify.sh" "$models" > "$work/verify.log" 2>&1 || { tail -25 "$work/verify.log"; exit 1; }
    touch "$work/verify.ok"
fi
stamp "verify.sh PASS (CPU and card)"
model=$models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf; table=$models/Qwen4-35B-A3B-engram-Q8_0.gguf_file
[ -f "$work/source.sha256" ] || awk '/"model": / {sub(/.*"file_sha256": "/, ""); sub(/".*/, ""); print}' "$work/verify/receipt.json" > "$work/source.sha256"
[ -s "$work/source.sha256" ] || sha256sum "$model" | awk '{print $1}' > "$work/source.sha256"
# ---- the overlays of LAYERS ----
STOP=layers LAYERS=$layers GROUP=${GROUP:-2} PY=$venv/bin/python3 sh "$here/tools/dg2.sh" "$model" "$table" "$work"
stamp "overlays done"
# ---- what ran here ----
"$venv/bin/python3" - "$work" "$layers" "$THREADS" <<'EOF'
import json, os, subprocess, sys
work, layers, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
steps = [l.split(" ", 1) for l in open(os.path.join(work, "dg2", "box.steps"))]
cpu = next((l.split(":", 1)[1].strip() for l in sh("lscpu").splitlines() if l.startswith("Model name")), "")
L = [json.load(open(os.path.join(work, "dg2", "layers", f"blk.{l}.json"))) for l in layers.split(",")]
json.dump(dict(layers=[int(x) for x in layers.split(",")], cpu=cpu, threads=threads, mem_gib=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
               gpu=sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
               linalg=sorted({r["linalg"] for r in L}), steps=[dict(t=int(t), what=w.strip()) for t, w in steps],
               seconds=int(steps[-1][0]) - int(steps[0][0])), open(os.path.join(work, "dg2", "box.json"), "w"), indent=1)
EOF
stamp "box receipt $work/dg2/box.json"
