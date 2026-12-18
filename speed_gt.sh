#!/bin/sh
# Speed of the GT file (Qwen4-35B-A3B-GT1) against the stock file on one machine: this runtime runs both in turn, with one
# command (fixtures/p1.ids, 4,566 tokens, --prefill --batch 1536 --last --greedy 255) and one n-gram table.
# usage: sh speed_gt.sh M3 MODULE STOCK.gguf GT.gguf TABLE.gguf_file [ROUNDS]
#   M3      this runtime's card driver, CUDA or Metal, built as check.sh builds it
#   MODULE  ptx/df_fwd.ptx (CUDA, with df_fwd80.ptx beside it) or src/df_metal.metal (Metal)
#   ROUNDS  timed rounds (default 3), after one untimed warm-up of each file
# MODULE, STOCK, GT and TABLE must match ptx_fwd or metal_fwd, model_file, gt_model_file and
# gt_table_file in DIGESTS. Each file's prompt and decode digests must match its pins with this table
# (stock_gt4_p1_last and stock_gt4_p1_last_greedy_255; gt_p1_last and gt_p1_last_greedy_255); a file
# with no pins must repeat its warm-up's digests. It sets no speed bar. Writes OUT/speed-gt.json (format datum-speed-gt-1) with both
# commands, every run's numbers and its log's digest; the logs stay in OUT.
# Wall time includes load. GPU busy seconds, with their source in each run: with Python 3, the
# per-process engine counters on Windows or nvidia-smi's utilization of the first card (tools/measure.py);
# else on Metal the card's own command-buffer times; else null.
set -efu
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-${TMPDIR:-/tmp}/datum-speed-gt}
mkdir -p "$out"
rm -f "$out/speed-gt.json"
[ $# -ge 5 ] && [ $# -le 6 ] || { echo "usage: sh speed_gt.sh M3 MODULE STOCK.gguf GT.gguf TABLE.gguf_file [ROUNDS]" >&2; exit 2; }
m3=$(command -v "$1") && [ -f "$m3" ] || { echo "need the path to m3" >&2; exit 2; }
module=$2; stock=$3; gt=$4; table=$5; rounds=${6:-3}
case "$rounds" in ''|*[!0-9]*|0*) echo "invalid count: $rounds" >&2; exit 2 ;; esac
case "$m3$module$stock$gt$table$here$out" in *" "*|*[[:cntrl:]]*) echo "paths with spaces are not taken" >&2; exit 2 ;; esac
sum() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi |
        awk 'length($1) == 64 && $1 ~ /^[0-9a-f]+$/ {print $1; ok=1} END {if (!ok) exit 1}'
}
pin() { awk -v k="$1" '$1 == k {print $2}' "$here/DIGESTS"; }
same() { w=$(pin "$1"); [ -n "$w" ] && [ "$(sum "$2")" = "$w" ]; }   # file $2 has pin $1 (an empty pin never matches)
case $module in *.metal) flag=--metal; key=metal_fwd ;; *) flag=--ptx; key=ptx_fwd ;; esac
kern_sha=$(sum "$module")
same $key "$module" || { echo "FAIL: $module does not match $key in DIGESTS" >&2; exit 1; }
echo "hashing $stock, $gt and $table (about 48 GB; minutes)"
for f in "model_file $stock" "gt_model_file $gt" "gt_table_file $table"; do
    set -- $f
    same "$1" "$2" || { echo "FAIL: $2 does not match $1 in DIGESTS" >&2; exit 1; }
done
n_ids=$(wc -w < "$here/fixtures/p1.ids" | tr -d ' ')
cmd() { echo "$m3 $flag $module --ids $here/fixtures/p1.ids --prefill --batch 1536 --last --greedy 255 $1 $table"; }
stock_cmd=$(cmd "$stock"); stock_prompt=$(pin stock_gt4_p1_last); stock_chain=$(pin stock_gt4_p1_last_greedy_255)
gt_cmd=$(cmd "$gt"); gt_prompt=$(pin gt_p1_last); gt_chain=$(pin gt_p1_last_greedy_255)
gt_pinned=$([ -n "$gt_prompt" ] && [ -n "$gt_chain" ] && echo true || echo false)
python=""
for py in python python3; do
    if "$py" -c 'import sys; sys.exit(sys.version_info < (3, 6))' 2>/dev/null; then python=$py; break; fi
done
measure() {
    if [ -n "$python" ]; then "$python" -B "$here/tools/measure.py" "$log.time" "$@"
    else start=$(date +%s); "$@" || return $?; echo "$(($(date +%s) - start)) null 0 none" > "$log.time"; fi
}
run() {   # SIDE ROUND
    log=$out/$1-$2.log
    eval "c=\$$1_cmd wp=\$$1_prompt wc=\$$1_chain"
    measure $c > "$log" 2>&1 || { tail -5 "$log"; echo "FAIL: $1 run $2" >&2; exit 1; }
    tr -d '\r' < "$log" > "$log.lf" && mv "$log.lf" "$log"
    fields=$(awk -v side=ours -v ids="$n_ids" -v greedy=255 -v hash="$(sum "$log")" -v requested=1536 \
        -v ptx="$kern_sha" -v ptx80="$(pin ptx_fwd80)" -v want_prompt="$wp" -v want_chain="$wc" \
        -f "$here/tools/speed_row.awk" "$log")
    # a file with no pins: every timed run must repeat the warm-up's digests
    [ -n "$wp" ] || eval "$1_prompt=$(echo "$fields" | awk '{print $8}')"
    [ -n "$wc" ] || eval "$1_chain=$(echo "$fields" | awk '{print $6}')"
    # card memory in GiB, spilled expert layers (Metal) and the card's own GPU seconds (Metal)
    card=$(awk '/^device .*, ptx / {sub(/^device /, ""); sub(/, ptx [0-9a-f]+$/, ""); print; exit}' "$log")
    extra=$(awk '/^card memory: / {m = $3; if (match($0, /[0-9]+ spillover/)) s = substr($0, RSTART, RLENGTH - 10)}
        /^gpu busy: prefill / {b = sprintf("%.3f", $4 + $7 + $10)}
        END {print (m == "" ? "null" : m), (s == "" ? "null" : s), (b == "" ? "null" : b)}' "$log")
    set -- "$1" "$2" $fields $(cat "$log.time") $extra
    # GPU busy: measure.py's if it has one, else the card's own report
    if [ "${13}" != null ]; then src=${15}; busy=${13}; elif [ "${18}" != null ]; then src=card; busy=${18}; else src=none; busy=null; fi
    row="$1 $2 $3 $4 $5 $6 $7 $8 $9 ${10} ${11} ${12} $busy $src ${16} ${17}"
    [ "$2" = 0 ] || { echo "$row" >> "$out/runs.txt"; echo "$row"; }
}
: > "$out/runs.txt"
echo "$rounds timed rounds after a warm-up of each file; 256 new tokens"
run stock 0; run gt 0
i=1
while [ $i -le "$rounds" ]; do run stock $i; run gt $i; i=$((i + 1)); done
spread() { awk -v s=$1 -v f=$2 '$1 == s {n++; t += $f; if (n == 1 || $f < lo) lo = $f; if (n == 1 || $f > hi) hi = $f}
    END {printf "%.12g %.12g %.12g\n", t / n, lo, hi}' "$out/runs.txt"; }
side() {   # SIDE: JSON members for one file
    busy=$(awk -v s=$1 '$1 == s {n++; t += $13; if ($13 == "null") u = 1} END {print u ? "null" : sprintf("%.12g", t / n)}' "$out/runs.txt")
    set -- "$1" $(spread "$1" 3) $(spread "$1" 4) $(spread "$1" 12)
    printf '"mean_prefill": %s, "slowest_prefill": %s, "fastest_prefill": %s, "mean_decode": %s, "slowest_decode": %s, "fastest_decode": %s, "mean_wall_seconds": %s, "mean_gpu_busy_seconds": %s' "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$busy"
}
js() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }
commit=$(git -C "$here" rev-parse HEAD 2>/dev/null || cat "$here/COMMIT" 2>/dev/null || echo "")
{
    printf '{\n "format": "datum-speed-gt-1",\n "source_commit": "%s",\n "card": "%s",\n' "$commit" "$(js "$card")"
    printf ' "m3_sha256": "%s",\n "module_sha256": "%s",\n "tensor_module": "%s",\n' "$(sum "$m3")" "$kern_sha" "$(awk 'NR == 1 {print $11}' "$out/runs.txt")"
    printf ' "stock_sha256": "%s",\n "gt_sha256": "%s",\n "table_sha256": "%s",\n' "$(pin model_file)" "$(pin gt_model_file)" "$(pin gt_table_file)"
    printf ' "stock_command": "%s",\n "gt_command": "%s",\n' "$(js "$stock_cmd")" "$(js "$gt_cmd")"
    printf ' "prompt_tokens": %s,\n "new_tokens": 256,\n "gt_pinned": %s,\n' "$n_ids" "$gt_pinned"
    printf ' "gt_prompt_digest": "%s",\n "gt_logits": "%s",\n' "$gt_prompt" "$gt_chain"
    printf ' "stock": {%s},\n "gt": {%s},\n "runs": [\n' "$(side stock)" "$(side gt)"
    awk '{
        printf "%s  {\"side\": \"%s\", \"round\": %s, \"prefill\": %s, \"decode\": %s, \"prompt_tokens\": %s, \"steps\": %s,", (NR > 1 ? ",\n" : ""), $1, $2, $3, $4, $5, $6
        printf " \"log_sha256\": \"%s\", \"logits\": \"%s\", \"batch\": %s, \"prompt_digest\": \"%s\",", $7, $8, $9, $10
        printf " \"wall_seconds\": %s, \"gpu_busy_seconds\": %s, \"gpu_busy_source\": \"%s\", \"card_gib\": %s, \"spilled_layers\": %s}", $12, $13, $14, $15, $16
    }' "$out/runs.txt"
    printf '\n ]\n}\n'
} > "$out/speed-gt.json.tmp"
mv "$out/speed-gt.json.tmp" "$out/speed-gt.json"
for s in stock gt; do
    set -- $(spread $s 3) $(spread $s 4)
    echo "$s: prefill tok/s $1 ($2 to $3), decode tok/s $4 ($5 to $6)"
done
echo "receipt $out/speed-gt.json"
