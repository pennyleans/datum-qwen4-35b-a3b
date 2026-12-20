#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
end=$1
until grep -q '^finished ' warm.log;do
    (( $(date +%s) < end )) || exit 124
    sleep 5
done
test "$(tail -1 warm.log)" = 'finished 0'
echo "bf48f25996415182a6f48354e59d6d969807da71d2ffde75ec6e94d824dbd46e  cpconfirm.tgz" | sha256sum -c -
test ! -e cpconfirm
tar xzf cpconfirm.tgz
(
    cd cpconfirm
    bash run screen > ../screen.log 2>&1 || exit 1
    selection=$(python3 -IB -c 'import json; print(json.load(open("screen/report.json"))["selected"])')
    echo "selected $selection"
    bash run paired "$selection" > ../paired-cp.log 2>&1 || exit 1
    echo 'measured pairs done'
) || echo 'incomplete pairs'
exec bash retry.sh "$end"
