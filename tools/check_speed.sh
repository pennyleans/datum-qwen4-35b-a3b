#!/bin/sh
# Exercise the log checks without a model or a GPU.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
pin() { awk -v k="$1" '$1 == k {print $2}' "$here/../DIGESTS"; }
ptx=$(pin ptx_fwd)
tensor=$(pin ptx_fwd80)
prompt=$(pin p1_last)
chain=$(pin p1_last_greedy_255)
row() {
    awk -v side="$1" -v ids=4566 -v greedy=255 -v hash=log -v requested=1536 \
        -v ptx="$ptx" -v ptx80="$tensor" -v want_prompt="$prompt" -v want_chain="$chain" \
        -f "$here/speed_row.awk"
}
stock=$(row stock <<EOF
generate: n_ctx = 16384, n_batch = 2048, n_predict = 256, n_keep = 0
common_perf_print: prompt eval time = 4566 ms / 4566 tokens ( 1.00 ms per token, 1000.00 tokens per second)
common_perf_print:        eval time = 2550 ms / 255 runs ( 10.00 ms per token, 100.00 tokens per second)
EOF
)
[ "$stock" = "1000.00 100.00 4566 255 log - 2048 - -" ]
sample() {
    cat <<EOF
device example, ptx $ptx
tensor-core kernels: ptx $tensor
prompt digest $prompt
logits digest $chain
prefill 4566 tokens layer by layer, up to 1536 in a pass: 4.57 s, 1000.00 tok/s
card time 2.55 s, 255 steps, 100.00 tok/s
EOF
}
[ "$(sample | row ours)" = "1000.00 100.00 4566 255 log $chain 1536 $prompt $tensor" ]
for change in "/^prompt digest/s/$prompt/$chain/" '/^prompt digest/d' '/^prompt digest/p' \
              "/^logits digest/s/$chain/$prompt/" '/^logits digest/d' '/^logits digest/p' \
              's/255 steps/254 steps/' 's/4566 tokens/4565 tokens/' 's/1536/1024/' "s/$tensor/$ptx/"; do
    if sample | sed "$change" | row ours >/dev/null 2>&1; then
        echo "FAIL: accepted $change" >&2
        exit 1
    fi
done
echo "PASS: speed log checks"
