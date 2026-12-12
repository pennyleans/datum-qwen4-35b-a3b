#!/bin/sh
# Speed, side by side on one machine and one card: stock llama.cpp and this runtime, run in turn,
# on the same files, the same prompt (fixtures/p1.ids, 4,566 tokens) and the same number of new tokens.
# usage: sh speed.sh STOCK M3 MODEL.gguf TABLE.gguf_file [ROUNDS]
#   STOCK  stock llama-completion (llama.cpp at 60caf033b, the build this comparison was set up with)
#   M3     this runtime's card driver, built from src/m3.c as check.sh builds it
#   ROUNDS timed runs of each (default 5), after one untimed warm-up run of each
# Environment: OUT (work directory), N (new tokens, default 256), FLAGS (extra m3 flags, default
#   "--batch 1024"), GATE_PREFILL (tok/s this runtime's prefill must reach, default 3000),
#   PUBLIC_ROUNDS (timed runs of stock with public benchmarks' settings, default 3; 0 skips them),
#   TOK (path to the tokenizer, built with CC if unset).
# For packed CUDA, set PACKED_DIR to OUT/packed from PACKED=1 sh run_m3.sh
# and pass OUT/packed/m3. Both modules and the executable must come from the same build.
# Stock runs with the flags its own serving setup uses (flash attention, q4_0 KV cache, the n-gram
# table on the CPU), temperature 0, no draft model. Writes OUT/speed.json (format datum-speed-1) with
# every command, every run's numbers and the logs' digests; the logs stay in OUT.
# Then stock once more with the settings public llama-bench reports use (the n-gram table held in RAM,
# an f16 KV cache), so the receipt shows how those settings do on this card. They run last: a stock run
# right after one that held the table in RAM decodes slower.
# Gates: this runtime's mean prefill >= GATE_PREFILL; decode is faster only when this runtime's slowest
# run beats stock's fastest. Means, slowest and fastest of each side go in the receipt.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 4 ] || { echo "usage: sh speed.sh STOCK M3 MODEL.gguf TABLE.gguf_file [ROUNDS]" >&2; exit 2; }
stock=$1; m3=$2; model=$3; table=$4; rounds=${5:-5}
case "$stock$m3$model$table" in *" "*) echo "paths with spaces are not taken" >&2; exit 2 ;; esac
n=${N:-256}; flags=${FLAGS:---batch 1024}; gate=${GATE_PREFILL:-3000}
ptx=$here/ptx/df_fwd.ptx
if [ -n "${PACKED_DIR:-}" ]; then
    ptx=$PACKED_DIR/df_fwd.ptx
    case "$ptx" in *" "*) echo "paths with spaces are not taken" >&2; exit 2 ;; esac
    [ -s "$ptx" ] && [ -s "$PACKED_DIR/df_fwd80.ptx" ] || { echo "missing packed modules in $PACKED_DIR" >&2; exit 2; }
    cmp -s "$m3" "$PACKED_DIR/m3" || { echo "use the m3 built in $PACKED_DIR" >&2; exit 2; }
fi
out=${OUT:-${TMPDIR:-/tmp}/datum-speed}
mkdir -p "$out"
sum() { if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi | awk '{print $1}'; }   # from stdin: no file name, no escaped prefix
pin() { awk -v k="$1" '$1 == k {print $2}' "$here/DIGESTS"; }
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
ours_cmd="$m3 --ptx $ptx --ids $here/fixtures/p1.ids --prefill $flags --last --greedy $((n - 1)) $model $table"
# one line per run in runs.txt: side round prefill_tok/s decode_tok/s prompt_tokens decode_steps log_sha256 logits_digest
num() { sed -n "s/.*$1 time *= *[0-9.]* ms *\/ *\([0-9]*\) [a-z]* *( *[0-9.]* ms per token, *\([0-9.]*\) tokens per second.*/\\$2/p" "$3" | head -1; }
run() {
    log=$out/$1-$2.log
    case $1 in stock) $stock_cmd ;; stock_public) $public_cmd ;; *) $ours_cmd ;; esac > "$log" 2>&1 || { tail -5 "$log"; echo "FAIL: $1 run $2" >&2; exit 1; }
    tr -d '\r' < "$log" > "$log.lf" && mv "$log.lf" "$log"    # a Windows build writes CRLF
    if [ "$1" != ours ]; then
        row="$1 $2 $(num 'prompt eval' 2 "$log") $(num ':  *eval' 2 "$log") $(num 'prompt eval' 1 "$log") $(num ':  *eval' 1 "$log") $(sum "$log") -"
    else
        row="ours $2 $(awk '/^prefill / {p = $(NF-1); c = $2} /^card time/ {d = $(NF-1); s = $5} /^logits digest/ {g = $3}
            END {print p, d, c, s}' "$log") $(sum "$log") $(awk '/^logits digest/ {print $3}' "$log")"
    fi
    [ "$2" = 0 ] || { echo "$row" >> "$out/runs.txt"; echo "$row"; }
}
: > "$out/runs.txt"
gpu=$(nvidia-smi --query-gpu=name,driver_version,utilization.gpu --format=csv,noheader 2>/dev/null | head -1 || true)
echo "card: ${gpu:-unknown}; $rounds timed rounds after a warm-up; $n new tokens"
run stock 0; run ours 0
i=1
while [ $i -le "$rounds" ]; do run stock $i; run ours $i; i=$((i + 1)); done
pr=${PUBLIC_ROUNDS:-3}
if [ "$pr" -gt 0 ]; then run stock_public 0; i=1; while [ $i -le "$pr" ]; do run stock_public $i; i=$((i + 1)); done; fi
spread() { awk -v s=$1 -v f=$2 '$1 == s {n++; t += $f; if (n == 1 || $f < lo) lo = $f; if (n == 1 || $f > hi) hi = $f}
    END {printf "%.1f %.1f %.1f\n", t / n, lo, hi}' "$out/runs.txt"; }
set -- $(spread stock 3) $(spread stock 4) $(spread ours 3) $(spread ours 4)
sp=$1 sp_lo=$2 sp_hi=$3 sd=$4 sd_lo=$5 sd_hi=$6 op=$7 op_lo=$8 op_hi=$9; shift 9; od=$1 od_lo=$2 od_hi=$3
fail=""
awk '$1 ~ /^stock/ && $5 != '"$n_ids"' {exit 1}' "$out/runs.txt" || fail="$fail stock read a prompt of another length;"
awk '$1 == "ours" && $5 != '"$n_ids"' {exit 1}' "$out/runs.txt" || fail="$fail this runtime read a prompt of another length;"
[ "$(awk '$1 == "ours" {print $8}' "$out/runs.txt" | sort -u | wc -l | tr -d ' ')" = 1 ] || fail="$fail this runtime gave more than one logits digest;"
awk '$1 == "ours" && $8 !~ /^[0-9a-f]+$/ {exit 1}' "$out/runs.txt" || fail="$fail a run printed no logits digest;"
pre=$(awk -v a="$op" -v g="$gate" 'BEGIN {print (a >= g) ? "PASS" : "FAIL"}')
dec=$(awk -v a="$od_lo" -v b="$sd_hi" 'BEGIN {print (a > b) ? "PASS" : "FAIL"}')
[ -z "$fail" ] && [ $pre = PASS ] && [ $dec = PASS ] && verdict=PASS || verdict=FAIL
js() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }   # a JSON string body: backslashes and quotes escaped
commit=$(git -C "$here" rev-parse HEAD 2>/dev/null || cat "$here/COMMIT" 2>/dev/null || echo "")
{
    printf '{\n "format": "datum-speed-1",\n "result": "%s",\n "source_commit": "%s",\n "card": "%s",\n' "$verdict" "$commit" "$(js "$gpu")"
    printf ' "stock_sha256": "%s",\n "stock_command": "%s",\n "ours_command": "%s",\n' "$(sum "$stock")" "$(js "$stock_cmd")" "$(js "$ours_cmd")"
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
    awk '{printf "%s  {\"side\": \"%s\", \"round\": %s, \"prefill\": %s, \"decode\": %s, \"prompt_tokens\": %s, \"steps\": %s, \"log_sha256\": \"%s\", \"logits\": \"%s\"}", (NR > 1 ? ",\n" : ""), $1, $2, $3, $4, $5, $6, $7, $8}' "$out/runs.txt"
    printf '\n ]\n}\n'
} > "$out/speed.json"
echo "prefill tok/s, mean (slowest to fastest): stock $sp ($sp_lo to $sp_hi), this runtime $op ($op_lo to $op_hi); gate: mean >= $gate: $pre"
echo "decode tok/s, mean (slowest to fastest): stock $sd ($sd_lo to $sd_hi), this runtime $od ($od_lo to $od_hi); gate: slowest above stock's fastest: $dec"
[ -z "${pub:-}" ] || echo "$pub"
[ -z "$fail" ] || echo "FAIL:$fail"
echo "receipt $out/speed.json"
echo "$verdict"
[ $verdict = PASS ]
