#!/bin/sh
# Planted faults against tolerance checks: three edits of the card's RMS kernels (tools/ptx_faults.py).
# The good PTX and each mutant run one prefill pass of IDS; the logits of every position are compared
# by the exact check and by the usual tolerance checks (tools/fault_tol.py); a fault the exact check sees is then
# named at its (position, layer) by m3 --grid --check avx2 against the CPU, and timed.
# usage: sh tools/fault_tol.sh M3 PTX_DIR TOOLS IDS OUT GT.gguf TABLE.gguf_file
#   M3      a CUDA m3 with --pos-digests; PTX_DIR holds df_fwd.ptx and df_fwd80.ptx; TOOLS: this folder
set -eu
m3=$1; ptx=$2; kit=$3; ids=$4; out=$5; gt=$6; table=$7
V=248320
mkdir -p "$out"; cd "$out"
log() { printf '%s\n' "$*" | tee -a summary.txt; }
python3 "$kit/ptx_faults.py" "$ptx" "$out/mut" | tee -a summary.txt
mkdir -p good; cp "$ptx/df_fwd.ptx" "$ptx/df_fwd80.ptx" good/
log "ids $(wc -w < "$ids") from $ids"
for k in good rsqrt fastdiv trunc; do
    d=good; [ $k = good ] || d=mut/$k
    t0=$(date +%s)
    DF_CUDA_WAIT_S=120 "$m3" --ptx "$d/df_fwd.ptx" --ids "$ids" --prefill --batch 1024 --logits $k.lg --pos-digests $k.pos "$gt" "$table" > $k.log 2>&1 ||
        { log "FAIL $k: m3 refused (see $k.log)"; continue; }
    log "$k: $(grep -m1 '^logits digest' $k.log), $(( $(date +%s) - t0 )) s"
done
for k in rsqrt fastdiv trunc; do
    [ -f $k.lg ] || continue
    python3 "$kit/fault_tol.py" $V good.lg $k.lg $k | tee -a summary.txt
    first=$(awk 'NR == FNR {h[$1] = $2; next} ($1 in h) && h[$1] != $2 {print $1; exit}' good.pos $k.pos)
    [ -n "$first" ] || { log "$k: pos digests equal at every position"; continue; }
    tr -s ' \n' '\n\n' < "$ids" | awk 'NF' | head -n $((first + 1)) | tr '\n' ' ' > $k.upto.ids
    t0=$(date +%s)
    DF_CUDA_WAIT_S=120 "$m3" --ptx mut/$k/df_fwd.ptx --ids $k.upto.ids --prefill --batch 1024 --grid --check avx2 --threads 24 "$gt" "$table" > $k.grid.log 2>&1 || true
    log "$k: named by --grid --check avx2 in $(( $(date +%s) - t0 )) s (load included): $(grep -i -m2 'differ\|first\|mismatch' $k.grid.log | tr '\n' ' ')"
done
log "logits files: $(ls -la *.lg | awk '{s += $5} END {print s}') bytes in $out"
