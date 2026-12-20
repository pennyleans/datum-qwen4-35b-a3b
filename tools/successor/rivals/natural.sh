#!/bin/bash
# Run only after timing. All weights, prompts and server settings remain fixed.
set -euo pipefail
cd "$(dirname "$0")"
end=$1
until grep -q '^draft replay complete' revised.log;do
    (( $(date +%s) < end )) || exit 124
    sleep 8
done
sha256sum -c --quiet MANIFEST
echo 'eb6e7de71a32ca7653a1781f6d2a767bd5ac794937ff1ef3e8bf3607146b9619  draft2.py' | sha256sum -c -
mkdir natural
cd natural
ln -s ../{physical.py,outputs,llama-server,fit.gguf,ud-00001-of-00002.gguf,q8.gguf_file,draft.gguf,*.ids} .
# Start from a local file. Python resolves the script directory through symlinks.
cp ../natural.py .
cp ../draft2.py speculative.py
python3 -B -c 'from speculative import command; a=command("fit",4096,0); assert a[a.index("-c")+1]=="4352"'
export LD_LIBRARY_PATH="$PWD/..:${LD_LIBRARY_PATH:-}" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
timeout -k 4 "$((end-$(date +%s)))" python3 natural.py "$end"
echo 'natural replay complete'
