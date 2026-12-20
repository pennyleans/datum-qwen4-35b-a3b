#!/bin/bash
# The ordinary panel and the earlier draft attempts stay intact.
set -euo pipefail
cd "$(dirname "$0")"
end=${1:?epoch}
while ! grep -q '^finished ' warm.log;do
    (( $(date +%s) < end )) || exit 124
    sleep 5
done
test "$(tail -1 warm.log)" = 'finished 0'
sha256sum -c --quiet MANIFEST
echo 'eb6e7de71a32ca7653a1781f6d2a767bd5ac794937ff1ef3e8bf3607146b9619  draft2.py' | sha256sum -c -
mkdir revised
cd revised
ln -s ../{physical.py,draft2.py,outputs,llama-server,fit.gguf,ud-00001-of-00002.gguf,q8.gguf_file,draft.gguf,*.ids} .
export LD_LIBRARY_PATH="$PWD/..:${LD_LIBRARY_PATH:-}" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
python3 draft2.py "$end"
echo 'draft replay complete'
