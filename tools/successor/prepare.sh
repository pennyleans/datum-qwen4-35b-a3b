#!/bin/sh
# Prepare prompt-only files on the trusted machine, before renting a GPU.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
t=$root/tools/successor
model=$(realpath "$1")
old=$2
mkdir "$3"
d=$(cd "$3" && pwd)
sh "$t/build.sh" "$d"
if [ "$old" = - ]; then
    python3 "$root/tools/gt_corpus.py" --model "$model" --tok "$d/tok" --out "$d/g0" \
        --manifest "$root/tools/g0_heldout.json" --n 24 --first 24
    old="$d/g0/calib.ids"
fi
# Always use the frozen source for long-context filler.
git -C "$root" archive aa84eafe3473e5701c009fc2ad4031f0cf671be0e3f21339d6dbd4fc6a20e5a4 src | tar -xf - -C "$d"
for s in pilot dev confirm; do
    n=12
    if [ "$s" = confirm ]; then n=40; fi
    python3 "$t/suite.py" "$d/tok" "$model" "$d/$s-2" --split "$s" --repeats "$n" --source "$d/src"
done
python3 "$t/texts.py" "$d/tok" "$model" "$d/cache" "$d/held"
curl -fsSL --retry 2 --max-time 120 'https://github.com/evalplus/repoqa_release/releases/download/2024-06-23/repoqa-2024-06-23.json.gz' -o "$d/read.gz"
python3 "$t/repo_read.py" "$d/tok" "$model" "$d/read.gz" "$d/read"
python3 "$t/audit.py" contest "$d/tok" "$model" "$d/december"
python3 "$t/audit.py" swe "$d/swe.jsonl"
python3 "$t/panel.py" "$d/pilot-2" "$d/pilot.ids"
python3 "$t/panel.py" "$d/pilot-2" "$d/extra.ids" --repo "$d/read" --window 131072
awk 'NF {print NF,0,$0}' "$old" > "$d/loss.ids"
python3 "$t/weights.py" "$d/bf16"
python3 "$t/qualify.py" "$d"
