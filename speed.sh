#!/bin/sh
# Speed, side by side on one machine and one card: stock llama.cpp and this runtime, run in turn,
# on the same files, the same prompt (fixtures/p1.ids, 4,566 tokens) and the same number of new tokens.
# usage: sh speed.sh STOCK M3 MODEL.gguf TABLE.gguf_file [ROUNDS]
#   STOCK  stock llama-completion (llama.cpp at 60caf033b, the build this comparison was set up with)
#   M3     this runtime's card driver, built from src/m3.c as check.sh builds it
#   ROUNDS timed runs of each (default 5), after one untimed warm-up run of each
# Environment: OUT (work directory), N (new tokens, default 256), FLAGS (extra m3 flags, default
#   "--batch 1536"), GATE_PREFILL (tok/s this runtime's prefill must reach, default 3000),
#   PUBLIC_ROUNDS (timed runs of stock with public benchmarks' settings, default 3; 0 skips them),
#   TOK (path to the tokenizer, built with CC if unset).
# Packed edition 2 is the default. For a rebuild, set PACKED_DIR to OUT/packed from
# PACKED=1 sh run_m3.sh and pass OUT/packed/m3.
# Stock runs with the flags its own serving setup uses (flash attention, q4_0 KV cache, the n-gram
# table on the CPU), temperature 0, no draft model. Writes OUT/speed.json (format datum-speed-1) with
# every command, every run's numbers and the logs' digests; the logs stay in OUT.
# Then stock once more with the settings public llama-bench reports use (the n-gram table held in RAM,
# an f16 KV cache), so the receipt shows how those settings do on this card. They run last: a stock run
# right after one that held the table in RAM decodes slower.
# Wall time includes load. With Python 3, GPU busy seconds sum per-process engine counters on Windows
# (engines may overlap), or else take nvidia-smi's utilization of the first card (any process) every
# 100 ms times wall time. Unavailable measurements are null.
# Every prompt must match p1_last. Decode must repeat and match its pin where available.
# Gates: this runtime's mean prefill >= GATE_PREFILL; decode is faster only when this runtime's slowest
# run beats stock's fastest. Means, slowest and fastest of each side go in the receipt.
set -efu
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-${TMPDIR:-/tmp}/datum-speed}
mkdir -p "$out"
rm -f "$out/speed.json"
[ $# -ge 4 ] && [ $# -le 5 ] || { echo "usage: sh speed.sh STOCK M3 MODEL.gguf TABLE.gguf_file [ROUNDS]" >&2; exit 2; }
stock=$(command -v "$1") && m3=$(command -v "$2") && [ -f "$stock" ] && [ -f "$m3" ] ||
    { echo "need paths to the stock and m3 executables" >&2; exit 2; }
model=$3; table=$4; rounds=${5:-5}
n=${N:-256}; flags=${FLAGS:---batch 1536}; gate=${GATE_PREFILL:-3000}
pr=${PUBLIC_ROUNDS:-3}
paths=$stock$m3$model$table$here$out${PACKED_DIR:-}
case "$paths" in *" "*) echo "paths with spaces are not taken" >&2; exit 2 ;; esac
case "$paths$flags$gate" in *[[:cntrl:]]*) echo "unexpected control character" >&2; exit 2 ;; esac
for count in "$rounds" "$pr" "$n"; do
    case "$count" in ''|*[!0-9]*|0?*) echo "invalid count: $count" >&2; exit 2 ;; esac
done
[ "$rounds" -gt 0 ] && [ "$n" -ge 2 ] || { echo "need at least one round and two new tokens" >&2; exit 2; }
printf '%s\n' "$gate" | grep -Eq '^(0|[1-9][0-9]*)(\.[0-9]+)?$' || { echo "invalid GATE_PREFILL" >&2; exit 2; }
greedy=$((n - 1))
batch=""
for arg in $flags; do
    if [ "$batch" = next ]; then
        case "$arg" in 0*|*[!0-9]*) echo "invalid batch size" >&2; exit 2 ;; esac
        batch=$arg
    else
        case "$arg" in
            --batch) [ -z "$batch" ] || { echo "duplicate --batch" >&2; exit 2; }; batch=next ;;
            --ids|--ptx|--greedy|--stop|--check|--grid|--profile|--kernels|--dry|--logits)
                echo "cannot time $arg in FLAGS" >&2; exit 2 ;;
        esac
    fi
done
[ "$batch" != next ] || { echo "missing batch size" >&2; exit 2; }
ptx=$here/ptx/df_fwd.ptx
if [ -n "${PACKED_DIR:-}" ]; then
    ptx=$PACKED_DIR/df_fwd.ptx
    [ -s "$ptx" ] && [ -s "$PACKED_DIR/df_fwd80.ptx" ] || { echo "missing packed modules in $PACKED_DIR" >&2; exit 2; }
    cmp -s "$m3" "$PACKED_DIR/m3" || { echo "use the m3 built in $PACKED_DIR" >&2; exit 2; }
fi
sum() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi |
        awk 'length($1) == 64 && $1 ~ /^[0-9a-f]+$/ {print $1; ok=1} END {if (!ok) exit 1}'
}
stock_sha=$(sum "$stock")
ours_sha=$(sum "$m3")
pin() { awk -v k="$1" '$1 == k {print $2}' "$here/DIGESTS"; }
want_prompt=$(pin p1_last)
want_chain=$(pin "p1_last_greedy_$greedy")
case "$greedy" in 250|255) [ -n "$want_chain" ] || { echo "missing decode pin" >&2; exit 1; } ;; esac
ptx_sha=$(sum "$ptx")
ptx80_sha=$(sum "${ptx%/*}/df_fwd80.ptx")
[ -n "$want_prompt" ] && [ -n "$ptx_sha" ] && [ -n "$ptx80_sha" ] ||
    { echo "FAIL: missing prompt pin or CUDA module" >&2; exit 1; }
if [ -z "${PACKED_DIR:-}" ]; then
    [ "$ptx_sha" = "$(pin ptx_fwd)" ] && [ "$ptx80_sha" = "$(pin ptx_fwd80)" ] ||
        { echo "FAIL: bundled CUDA modules differ from DIGESTS" >&2; exit 1; }
fi
echo "hashing $model and $table (about 42 GB; minutes)"
model_sha=$(sum "$model")
[ -n "$model_sha" ] && [ "$model_sha" = "$(pin model_file)" ] ||
    { echo "FAIL: MODEL $model does not match model_file in DIGESTS" >&2; exit 1; }
table_sha=$(sum "$table")
[ -n "$table_sha" ] && [ "$table_sha" = "$(pin table_file)" ] ||
    { echo "FAIL: TABLE $table does not match table_file in DIGESTS" >&2; exit 1; }

# The frozen prompt is an earlier copy of src/df_ref.c followed by "Explain what this file does."
# Decode the pinned ids once for stock. Both runs must see the same prompt.
tok=${TOK:-}
if [ -z "$tok" ]; then
    . "$here/tools/cc.sh"
    build_tok
    tok=$out/tok
fi
"$tok" "$model" decode < "$here/fixtures/p1.ids" > "$out/p1.feed.txt"
[ "$(sum "$out/p1.feed.txt")" = 8276f60ed7a4be7ed8db33f383748b20c68e1131311edd1a3974e1248dd91bde ] ||
    { echo "FAIL: fixtures/p1.ids did not decode to the pinned prompt" >&2; exit 1; }
n_ids=$(wc -w < "$here/fixtures/p1.ids" | tr -d ' ')
# stock's -f drops one final newline, so its file carries one more
echo >> "$out/p1.feed.txt"
stock_cmd="$stock -m $model --ple $table -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -fa on -c 16384 -ctk q4_0 -ctv q4_0 --temp 0 --seed 1 --ignore-eos -no-cnv --no-display-prompt --simple-io --log-colors off -ngl 99 -n $n -f $out/p1.feed.txt"
public_cmd="$stock -m $model --ple $table -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode off -fa on -c 16384 --temp 0 --seed 1 --ignore-eos -no-cnv --no-display-prompt --simple-io --log-colors off -ngl 99 -n $n -f $out/p1.feed.txt"
ours_cmd="$m3 --ptx $ptx --ids $here/fixtures/p1.ids --prefill $flags --last --greedy $greedy $model $table"
version=$("$stock" --version 2>&1 | tr -d '\r' | sed -n '/^version:/p' | head -1)
[ -n "$version" ] || { echo "FAIL: cannot read stock --version" >&2; exit 1; }
python=""
for py in python python3; do
    if "$py" -c 'import sys; sys.exit(sys.version_info < (3, 6))' 2>/dev/null; then python=$py; break; fi
done
measure() {
    if [ -n "$python" ]; then
        "$python" -B "$here/tools/measure.py" "$log.time" "$@"
    else
        start=$(date +%s)
        "$@" || return $?
        echo "$(($(date +%s) - start)) null 0 none" > "$log.time"
    fi
}
run() {
    log=$out/$1-$2.log
    case $1 in stock) cmd=$stock_cmd ;; stock_public) cmd=$public_cmd ;; *) cmd=$ours_cmd ;; esac
    measure $cmd > "$log" 2>&1 || { tail -5 "$log"; echo "FAIL: $1 run $2" >&2; exit 1; }
    tr -d '\r' < "$log" > "$log.lf" && mv "$log.lf" "$log"
    log_sha=$(sum "$log")
    fields=$(awk -v side="$1" -v ids="$n_ids" -v greedy="$greedy" -v hash="$log_sha" -v requested="$batch" \
        -v ptx="$ptx_sha" -v ptx80="$ptx80_sha" -v want_prompt="$want_prompt" -v want_chain="$want_chain" \
        -f "$here/tools/speed_row.awk" "$log")
    if [ "$1" = ours ] && [ -z "$want_chain" ]; then
        # For an unpinned decode length use the warm-up chain for the repeat check.
        want_chain=$(echo "$fields" | awk '{print $6}')
    fi
    times=$(cat "$log.time")
    row="$1 $2 $fields $times"
    [ "$2" = 0 ] || { echo "$row" >> "$out/runs.txt"; echo "$row"; }
}
: > "$out/runs.txt"
gpu=$(nvidia-smi --query-gpu=name,driver_version,utilization.gpu --format=csv,noheader 2>/dev/null | head -1 || true)
echo "card: ${gpu:-unknown}; $rounds timed rounds after a warm-up; $n new tokens"
run stock 0; run ours 0
i=1
while [ $i -le "$rounds" ]; do run stock $i; run ours $i; i=$((i + 1)); done
if [ "$pr" -gt 0 ]; then run stock_public 0; i=1; while [ $i -le "$pr" ]; do run stock_public $i; i=$((i + 1)); done; fi
spread() { awk -v s=$1 -v f=$2 '$1 == s {n++; t += $f; if (n == 1 || $f < lo) lo = $f; if (n == 1 || $f > hi) hi = $f}
    END {printf "%.12g %.12g %.12g\n", t / n, lo, hi}' "$out/runs.txt"; }
set -- $(spread stock 3) $(spread stock 4) $(spread ours 3) $(spread ours 4)
sp=$1 sp_lo=$2 sp_hi=$3 sd=$4 sd_lo=$5 sd_hi=$6 op=$7 op_lo=$8 op_hi=$9; shift 9; od=$1 od_lo=$2 od_hi=$3
pre=$(awk -v a="$op" -v g="$gate" 'BEGIN {print (a >= g) ? "PASS" : "FAIL"}')
dec=$(awk -v a="$od_lo" -v b="$sd_hi" 'BEGIN {print (a > b) ? "PASS" : "FAIL"}')
[ $pre = PASS ] && [ $dec = PASS ] && verdict=PASS || verdict=FAIL
js() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }   # a JSON string body: backslashes and quotes escaped
commit=$(git -C "$here" rev-parse HEAD 2>/dev/null || cat "$here/COMMIT" 2>/dev/null || echo "")
{
    printf '{\n "format": "datum-speed-1",\n "result": "%s",\n "source_commit": "%s",\n "card": "%s",\n' "$verdict" "$commit" "$(js "$gpu")"
    printf ' "stock_sha256": "%s",\n "stock_command": "%s",\n "ours_command": "%s",\n' "$stock_sha" "$(js "$stock_cmd")" "$(js "$ours_cmd")"
    printf ' "stock_version": "%s",\n "ours_sha256": "%s",\n' "$(js "$version")" "$ours_sha"
    printf ' "ptx_sha256": "%s",\n "ptx80_sha256": "%s",\n' "$ptx_sha" "$ptx80_sha"
    printf ' "model_sha256": "%s",\n "table_sha256": "%s",\n' "$model_sha" "$table_sha"
    printf ' "prompt_tokens": %s,\n "new_tokens": %s,\n "gate_prefill": %s,\n' "$n_ids" "$n" "$gate"
    printf ' "mean": {"stock_prefill": %s, "stock_decode": %s, "ours_prefill": %s, "ours_decode": %s},\n' "$sp" "$sd" "$op" "$od"
    printf ' "slowest": {"stock_prefill": %s, "stock_decode": %s, "ours_prefill": %s, "ours_decode": %s},\n' "$sp_lo" "$sd_lo" "$op_lo" "$od_lo"
    printf ' "fastest": {"stock_prefill": %s, "stock_decode": %s, "ours_prefill": %s, "ours_decode": %s},\n' "$sp_hi" "$sd_hi" "$op_hi" "$od_hi"
    if [ "$pr" -gt 0 ]; then
        set -- $(spread stock_public 3) $(spread stock_public 4)
        printf ' "stock_public": {"command": "%s", "mean_prefill": %s, "slowest_prefill": %s, "fastest_prefill": %s, "mean_decode": %s, "slowest_decode": %s, "fastest_decode": %s},\n' "$(js "$public_cmd")" "$@"
        pub="stock with public benchmarks' settings: prefill $1 ($2 to $3), decode $4 ($5 to $6)"
    fi
    printf ' "gates": {"prefill": "%s", "decode": "%s"},\n "runs": [\n' "$pre" "$dec"
    awk '{
        printf "%s  {\"side\": \"%s\", \"round\": %s, \"prefill\": %s, \"decode\": %s, \"prompt_tokens\": %s, \"steps\": %s,", (NR > 1 ? ",\n" : ""), $1, $2, $3, $4, $5, $6
        printf " \"log_sha256\": \"%s\", \"logits\": \"%s\", \"batch\": %s, \"prompt_digest\": \"%s\", \"tensor_module\": \"%s\",", $7, $8, $9, $10, $11
        printf " \"wall_seconds\": %s, \"gpu_busy_seconds\": %s, \"gpu_samples\": %s, \"gpu_busy_source\": \"%s\"}", $12, $13, $14, $15
    }' "$out/runs.txt"
    printf '\n ]\n}\n'
} > "$out/speed.json.tmp"
mv "$out/speed.json.tmp" "$out/speed.json"
echo "prefill tok/s, mean (slowest to fastest): stock $sp ($sp_lo to $sp_hi), this runtime $op ($op_lo to $op_hi); gate: mean >= $gate: $pre"
echo "decode tok/s, mean (slowest to fastest): stock $sd ($sd_lo to $sd_hi), this runtime $od ($od_lo to $od_hi); gate: slowest above stock's fastest: $dec"
[ -z "${pub:-}" ] || echo "$pub"
echo "receipt $out/speed.json"
echo "$verdict"
[ $verdict = PASS ]
