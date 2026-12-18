# Validate one log before appending any of its fields to the timing receipt.
function reject(why) {
    print "FAIL: " FILENAME ": " why > "/dev/stderr"
    exit 1
}
function digest(s) { return length(s) == 64 && s ~ /^[0-9a-f]+$/ }
function rate(x) { return x ~ /^(0|[1-9][0-9]*)(\.[0-9]+)?$/ && x + 0 > 0 }

side == "ours" {
    if (/^device .*, ptx /) { main = $NF; devices++ }
    if (/^tensor-core kernels: /) { tensor = $NF; modules++ }
    if (/^prefill /) { p = $(NF-1); count = $2; batch = $9; prompts++ }
    if (/^card time /) { d = $(NF-1); steps = $5; decodes++ }
    if ($1 == "prompt" && $2 == "digest") { prompt = NF == 3 ? $3 : ""; np++ }
    if ($1 == "logits" && $2 == "digest") { chain = NF == 3 ? $3 : ""; nc++ }
    next
}

/generate: .*n_batch *=/ {
    batch = $0
    sub(/^.*n_batch *= */, "", batch)
    sub(/,.*/, "", batch)
}
/: +prompt eval time *=|: +eval time *=/ {
    n = $0
    sub(/^.*ms *\/ */, "", n)
    sub(/ .*/, "", n)
    if (/prompt eval/) { p = $(NF-3); count = n; prompts++ }
    else { d = $(NF-3); steps = n; decodes++ }
}

END {
    if (prompts != 1 || decodes != 1 || !rate(p) || !rate(d)) reject("missing or invalid timings")
    if (count !~ /^[1-9][0-9]*$/ || count != ids) reject("wrong prompt length")
    if (steps !~ /^[1-9][0-9]*$/ || steps != greedy) reject("wrong decode length")
    if (batch !~ /^[1-9][0-9]*$/) reject("missing batch size")
    if (side == "ours") {
        if (requested != "" && batch != requested) reject("wrong batch size")
        if (devices != 1 || main != ptx || modules != 1 || (tensor != ptx80 && tensor != "off"))
            reject("unexpected card module")
        if (np != 1 || !digest(prompt) || (want_prompt != "" && ("x" prompt) != ("x" want_prompt))) reject("prompt digest differs from its pin")
        if (nc != 1 || !digest(chain)) reject("expected one logits digest")
        if (want_chain != "" && ("x" chain) != ("x" want_chain)) reject("wrong logits digest")
    } else {
        chain = prompt = tensor = "-"
    }
    print p, d, count, steps, hash, chain, batch, prompt, tensor
}
