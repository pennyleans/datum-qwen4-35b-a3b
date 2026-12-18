#!/bin/sh
# One command for anyone: fetch the two model files from the Hub (or use copies already on this machine),
# then run check.sh on them. Either every step gives the pinned bytes, or the run says FAIL and where.
# usage: sh verify.sh [DIR]
#   DIR    where the two files are, or are fetched to (default: models). A download that stopped resumes.
# Environment: FILES (stock, the default, or gt for the GT-v1 pair), MODEL and TABLE (copies already here,
#   for example from the upstream GGUF repository: no fetch), HUB (the Hub repository to fetch from), and
#   what check.sh takes (CC, OUT, THREADS, CARD).
# Needs a C compiler, curl, and about 42 GB of disk (27 GB for GT-v1). Hashing the files takes minutes;
# the run, a few more.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
case ${FILES:-stock} in
    stock) hub_default='i64systems/Qwen4-35B-A3B-Datum'
           model_name=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf; table_name=Qwen4-35B-A3B-engram-Q8_0.gguf_file ;;
    gt)    hub_default='i64systems/Qwen4-35B-A3B-GT-v1'
           model_name=Qwen4-35B-A3B-GT-v1.gguf; table_name=Qwen4-35B-A3B-GT-v1-engram.gguf_file ;;
    *) echo "FILES takes stock or gt" >&2; exit 2 ;;
esac
hub=${HUB:-$hub_default}
dir=${1:-models}
fetch() {
    [ -f "$dir/$1" ] && { echo "have $dir/$1" >&2; return 0; }
    case $hub in *'{{'*) echo "FAIL: no Hub repository in this tree; set HUB" >&2; exit 1 ;; esac
    command -v curl >/dev/null 2>&1 || { echo "FAIL: curl is needed to fetch $1 (or set MODEL and TABLE)" >&2; exit 1; }
    mkdir -p "$dir"
    echo "fetching $1 from $hub" >&2
    curl -fL --retry 5 -C - -o "$dir/$1.part" "https://huggingface.co/$hub/resolve/main/$1"
    mv "$dir/$1.part" "$dir/$1"
}
model=${MODEL:-}; table=${TABLE:-}
[ -n "$model" ] || { fetch "$model_name"; model=$dir/$model_name; }
[ -n "$table" ] || { fetch "$table_name"; table=$dir/$table_name; }
exec sh "$here/check.sh" "$model" "$table"
