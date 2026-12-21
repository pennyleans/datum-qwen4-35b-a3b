#!/bin/sh
# Stock llama.cpp against itself, by the shape of the batch. On a card, stock decodes greedily; then its
# own text is scored twice by llama-perplexity: in passes of 512 positions (as a prefill feeds them) and
# one position a decode (as decode feeds them). KL divergence and "Same top p" between the two say how
# often stock's own picks move with nothing changed but the shape of the batch. A repeat of the pass of
# 512 is the control. MODEL is the stock file and PLE its n-gram table (Qwen4's per_layer_token_embd,
# kept on the CPU as stock's own runs keep it). With Windows builds run from WSL (EXE_SUFFIX .exe), give
# MODEL, PLE and OUT_NATIVE as Windows paths, OUT_NATIVE being OUT as the binaries name it; elsewhere
# EXE_SUFFIX is empty and OUT_NATIVE = OUT.
# usage: sh tools/stock_shape.sh BIN_DIR EXE_SUFFIX MODEL PLE OUT OUT_NATIVE
set -eu
bin=$1; x=$2; model=$3; ple=$4; out=$5; win=$6
[ "$x" = .exe ] && sep='\' || sep=/
common="-m $model --ple $ple -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -fa on"
mkdir -p "$out"; cd "$out"
log() { printf '%s\n' "$*" | tee -a summary.txt; }
start=$(date +%s); el() { echo $(( $(date +%s) - start )); }
log "stock: $("$bin/llama-completion$x" --version 2>&1 | grep -m1 -i 'build')"
prompt='Write a detailed technical explanation of how a hash table resolves collisions, with worked examples in C.'
# shellcheck disable=SC2086
"$bin/llama-completion$x" $common -c 4096 --temp 0 --seed 1 -n 1200 --ignore-eos -no-cnv -p "$prompt" > answer.txt 2> gen.log ||
    { log "FAIL generation (see gen.log)"; exit 1; }
log "greedy text: $(wc -c < answer.txt) bytes, $(grep -m1 -o 'eval time.*' gen.log | head -1); elapsed $(el) s"
# shellcheck disable=SC2086
"$bin/llama-perplexity$x" $common -c 512 -b 512 -ub 512 -f "$win${sep}answer.txt" --kl-divergence-base "$win${sep}base512.kld" > p512.log 2>&1 ||
    { log "FAIL perplexity base pass (see p512.log)"; exit 1; }
log "pass of 512 (base): $(grep -m1 -o 'Final estimate.*' p512.log); elapsed $(el) s"
# shellcheck disable=SC2086
"$bin/llama-perplexity$x" $common -c 512 -b 1 -ub 1 --kl-divergence --kl-divergence-base "$win${sep}base512.kld" > p1.log 2>&1 ||
    { log "FAIL perplexity one-a-decode (see p1.log)"; exit 1; }
log "one position a decode against the pass of 512 (elapsed $(el) s):"
sed -n '/KL divergence statistics/,$p' p1.log | grep -E 'Mean|Maximum|99\.9%|Median|Same top|RMS' | tee -a summary.txt
if [ "$(el)" -lt 200 ]; then
    # shellcheck disable=SC2086
    "$bin/llama-perplexity$x" $common -c 512 -b 512 -ub 512 --kl-divergence --kl-divergence-base "$win${sep}base512.kld" > prep.log 2>&1 &&
        { log "control, the pass of 512 again (elapsed $(el) s):"; sed -n '/KL divergence statistics/,$p' prep.log | grep -E 'Mean|Maximum|Same top' | tee -a summary.txt; } ||
        log "control run failed (see prep.log)"
else
    log "control skipped: $(el) s used"
fi
log "files: answer.txt, base512.kld ($(wc -c < base512.kld) bytes), logs"
