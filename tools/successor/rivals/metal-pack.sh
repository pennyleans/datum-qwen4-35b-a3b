#!/bin/bash
# Run in a checkout that contains the existing reference revision.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dest=$1
prompt=$2
mkdir "$dest"
git archive aa84eafe3473e5701c009fc2ad4031f0cf671be0e3f21339d6dbd4fc6a20e5a4 src |tar xf - -C "$dest"
sed '/int queued = df_card_graph(c, DF_CARD_GRAPH);/a\    df_card_report(c, stderr);' "$here/../probe.c" > "$dest/probe.c"
cp "$prompt" "$dest/p131072-0.ids"
cp "$here/metal128.sh" "$dest/run.sh"
python3 - "$here/../targets.json" > "$dest/expected" <<'PY'
import sys, json
cfg = json.load(open(sys.argv[1]))
print(cfg['weights'])
print(cfg['table'])
PY
cd "$dest"
sha256sum $(find . -type f | LC_ALL=C sort) > pins
echo 'a493ada6e76d93a9f668478c5213237776717728c1f3d3ba4d6aa126c51bdc94  pins' |sha256sum -c -
