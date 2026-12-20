#!/bin/sh
# The store on a real model: serve with --store, one long prompt cold, stop (the start parks on disk), serve
# again, the same prompt restored from the file; the two answers must be equal. Then the stored start's parts
# and packing (tools/store_probe.py). Prints the timings; leaves the store and the logs in WORK.
# usage: sh tools/check_store.sh WORK MODEL [TABLE]   (PORT, default 11451; CHARS of prompt text, default 34000;
#        FLAGS for serve, such as --ctx 8192)
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 2 ] || { sed -n '2,6p' "$0" >&2; exit 2; }
work=$1; shift
port=${PORT:-11451}; chars=${CHARS:-34000}
mkdir -p "$work"
store=$work/store
python3 - "$here" "$chars" > "$work/request.json" <<'EOF'
import json, sys
here, n = sys.argv[1], int(sys.argv[2])
text = ''
for f in ('LAW.md', 'README.md', 'GRAPH.md', 'VISION.md'):
    text += open(f'{here}/{f}', encoding='utf-8').read() + '\n'
text = (text * (1 + n // max(len(text), 1)))[:n]
print(json.dumps({'model': 'datum', 'max_tokens': 1, 'temperature': 0,
                  'messages': [{'role': 'user', 'content': text + '\n\nName this document in five words.'}]}))
EOF
serve() {   # serve LOG MODEL [TABLE]: start the server, wait until it listens
    log=$1; shift
    OUT=${OUT:-$work/build} sh "$here/datum.sh" serve --port "$port" --store "$store" --store-mb 2048 --stash-mb 0 ${FLAGS:-} "$@" 2> "$log.log" &
    pid=$!
    i=0
    until grep -q '^  OpenAI API' "$log.log" 2>/dev/null; do
        i=$((i + 1)); [ $i -lt 600 ] && kill -0 $pid 2>/dev/null || { cat "$log.log" >&2; exit 1; }
        sleep 0.5
    done
}
ask() {     # ask OUT: one request, its wall time
    t0=$(date +%s.%N)
    curl -sS --max-time 600 -H 'Content-Type: application/json' --data-binary @"$work/request.json" "http://127.0.0.1:$port/v1/chat/completions" > "$1"
    t1=$(date +%s.%N)
    echo "$t0 $t1" | awk '{printf "%.2f", $2 - $1}'
}
stop() {    # stop: SIGTERM, then the park's wall time in $took (not in $(...): wait needs this shell)
    t0=$(date +%s.%N); kill -TERM $pid; wait $pid || true; t1=$(date +%s.%N)
    took=$(echo "$t0 $t1" | awk '{printf "%.2f", $2 - $1}')
}
rm -rf "$store"
serve "$work/serve1" "$@"
cold=$(ask "$work/answer1.json")
stop; park=$took
serve "$work/serve2" "$@"
warm=$(ask "$work/answer2.json")
stop
python3 - "$work/answer1.json" "$work/answer2.json" <<'EOF' || { echo "FAIL: the restored answer differs" >&2; exit 1; }
import json, sys
a, b = (json.load(open(p))['choices'][0]['message'] for p in sys.argv[1:])
sys.exit(a != b)
EOF
grep 'chatcmpl' "$work/serve1.log" "$work/serve2.log"
grep -q 'from the store' "$work/serve2.log" || { echo "FAIL: the second answer did not come from the store" >&2; exit 1; }
ls -l "$store"
echo "PASS: cold request $cold s, park on stop $park s, restored request $warm s, answers equal"
python3 "$here/tools/store_probe.py" "$store"/*.dst "$1" "${LEVELS:-1,3,9}"
