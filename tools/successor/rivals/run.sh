#!/bin/bash
# Start only on an isolated host with a separate hard lease deadline.
set -euo pipefail
ulimit -c 0
card=$1
end=$2
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
until grep -q '^setup finished ' "${SETUP_LOG:-setup.log}";do sleep 5;done
test "$(tail -1 "${SETUP_LOG:-setup.log}")" = 'setup finished 0'
sha256sum --quiet -c MANIFEST
export LD_LIBRARY_PATH="$PWD:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1
if [[ -e stage.tar.gz ]];then
    echo 'bf56751d346a03ebac0ae3073fde14790197e03ea15d537552f600e99f4001ea  stage.tar.gz'|sha256sum -c -
    tar xzf stage.tar.gz
    (cd stage;sha256sum --quiet -c SHA256SUMS)
    mkdir native
    for op in run-datum run;do
        s=0
        timeout 260 ./stage/"$op" base.dpf table.dpf >"native/$op.jsonl" 2>"native/$op.log" || s=$?
        echo "$op $s" | tee -a native/status
    done
fi
echo "ordinary $(date -u +%FT%TZ)"
rc=0
python3 physical.py "$card" "$end" || rc=$?
echo "ordinary exit $rc"
if [[ "$rc" == 0 && $(date +%s) -lt "$end" ]];then
    python3 speculative.py "$end" || rc=$?
    echo "speculative exit $rc"
fi
echo "finished $rc"
exit "$rc"
