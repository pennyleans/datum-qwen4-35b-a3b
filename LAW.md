# Datum arithmetic law

Status: edition 3, 2026-12-18. Edition 1 (2026-12-10) kept binary32 activations in every product;
edition 2 (2026-12-11) changed L-5 only: products against coded weights are exact integer sums. Edition 3
adds storage and changes nothing before it: five block types (L-2b; four balanced ternary, one of 4-bit
codes), an exact Walsh-Hadamard rotation at the routed experts and the n-gram rows of a file that uses
them (L-5b), and their refusals (L-8b). A file without edition 3 tensors gives its edition 2 bytes, and every
edition 2 digest stands. An earlier draft named edition 3 was withdrawn on 2026-12-13, before any release.
Edition 3.2 (draft, 2026-12-18) adds mods (L-9): files in front of a model that write experts
into it at load or add experts to its choice. A set without a mod gives its edition 3 bytes. It also
adds sampling to L-7; temperature 0 is the argmax, so every greedy digest stands.
Route: own runtime on the stock GGUF.
The law fixes, for every operation a forward pass of Qwen4-35B-A3B needs, one result in bytes.
`src/df_ref.c` is the definition; this page says what it does. Any backend (SIMD, threads, a card)
is free in schedule and layout and bound in value: it gives the bytes of `df_ref.c` or it refuses.

## L-1 Values

IEEE 754 binary32, round to nearest even, subnormals kept. No binary64 anywhere in a kernel.
A non-finite value in a tensor that the model does not define as non-finite is a refusal, not a result.
Where it is enforced: the residual streams and the logits are tested for non-finite values, and so
are the two values that a comparison would otherwise hide, the indexer's products and scores (before
the relu and the pick) and the argument of the n-gram gate (before the signed square root). A NaN
anywhere in a pass therefore ends in a refusal. An infinity that a pinned function maps to a finite
value by its definition (`exp` gives `+0` at or below -104, so a sigmoid or a decay saturates) is
that function's result.

## L-2 Storage

GGUF tensors are read as stored: IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F32. BF16 widens exactly
(`bits << 16`). binary16 block scales widen exactly, in integer code (`df_half_to_f32`).

Block decoders, per 256 weights:

- IQ4_XS (136 bytes): `w = (d * ls) * kv`, two multiplies in that order. `ls` is the 6-bit
  sub-block scale minus 32; `kv` is `kvalues_iq4nl[code]`. Bit-equal to gguf-py 0.17.1.
- Q4_K (144 bytes): `w = fma(d * sc, q, -(dmin * m))`. gguf-py rounds `d*sc*q` and `dmin*m`
  separately; the law fuses the last step. Bit-equal on the fixture; allowed gap 1 ulp.

## L-2b Edition 3 block storage

Five block types with private GGUF ids, for the routed expert banks and the n-gram table only. A weight is
`(d * ls) * w`, two multiplies in that order (the form of IQ4_XS): `d` the block's binary16 scale widened
exactly, `ls` the signed byte scale of its run of 32, `w` a small integer.

| Type | Id | Bytes per block | Weights | `w` | Layout (byte offsets) |
|---|---|---|---|---|---|
| DF_GT1_XS | 1001 | 64 | 256 | `t` in -1 .. 1 | `d` 0, `reserved_zero` 2, `ls[8]` 4, `qs[52]` 12 |
| DF_GT2_XS | 1002 | 116 | 256 | `3 t_hi + t_lo` in -4 .. 4 | `d` 0, `reserved_zero` 2, `ls[8]` 4, `lo[52]` 12, `hi[52]` 64 |
| DF_GT1_E128 | 1003 | 32 | 128 | `t` | `d` 0, `ls[4]` 2, `qs[26]` 6 |
| DF_GT2_E128 | 1004 | 60 | 128 | `3 t_hi + t_lo` | `d` 0, `reserved_zero` 2, `ls[4]` 4, `lo[26]` 8, `hi[26]` 34 |
| DF_GT4_E128 | 1005 | 72 | 128 | `u - 8` in -7 .. 7 | `d` 0, `reserved_zero` 2, `ls[4]` 4, `qs[64]` 8 |

Trits are packed five to a byte as cint's PT5: the signed byte `t0 + 3 t1 + 9 t2 + 27 t3 + 81 t4`, in
-121 .. 121. Weight `j` of a block is trit `j mod 5` of byte `j / 5`. The last byte of a plane carries one
weight (256 = 51 x 5 + 1) or three (128 = 25 x 5 + 3); the slots after them are 0.
DF_GT4_E128 holds no trits: weight `j` is the nibble `u` of byte `j / 2`, the low nibble for even `j` and the
high one for odd `j`, with `u` in 1 .. 15 (0 is no code).
`df_gt_decode` in `src/df_common.c` is the definition.

In a product (L-5), a run of 32 gives `s = ls * sum(w * q)`, with `|s|` at most 127 x 32 x 127 = 516,128 for
one plane and 127 x 32 x 4 x 127 = 2,064,512 for two, so its conversion to binary32 is exact. The weight
scale is `d_w = d` and there is no offset term: `p = fma((float)s, d * d_x[k], p)` into the L-4 stripes,
exactly as IQ4_XS. `df_int_block` in `src/df_ref.c` is the definition.

## L-3 Multiply and add

A multiply followed by an add is two roundings unless the code says `fma`. A fused multiply-add
happens only where the law names it. Compilers build with contraction off; PTX carries `.rn` on
every float instruction.

## L-4 Order of a reduction

One reduction for every product and sum over `n` terms, whatever `n` is:

- 32 stripes. Term `k` belongs to stripe `k mod 32`. Each stripe starts from `+0` and takes its
  terms in ascending `k`: `p = fma(w[k], x[k], p)` for a product, `p = p + x[k]` for a sum,
  `p = fma(x[k], x[k], p)` for a sum of squares.
- Then the fixed tree over the 32 partial sums: `p[j] += p[j+16]` (16 adds), `p[j] += p[j+8]` (8),
  `p[j] += p[j+4]`, `p[j] += p[j+2]`, `p[0] + p[1]`.
- Outputs are independent, so lanes, threads and tiles may run across outputs. Within one output
  the 32 stripes may run side by side: four 8-lane registers, eight 4-lane registers, or the 32
  lanes of a warp, whose shuffle steps are this tree. A partial sum is never `-0`, so a backend
  may pad a short tail with `+0` terms.
- It applies to matrix products, vector norms, the softmax denominator, dot products of the
  graph, and the attention value sum (terms = kept cells in ascending cell order, per output
  element). A sum over a small count fixed by the architecture (4 hyper-connection streams,
  4 conv taps, 4 pooled keys, 4 indexer heads, 8 experts) is written left to right at its site.
- Until 2026-12-10 a product was one left fold over all `k`. Measured on the 3090 Ti
  (`src/m3_probe.c`), that chain costs 5 to 30 times the stripes: 700 against 24 microseconds
  for the 8192-wide hyper-connection product, 22 against 2.2 ms for the output head. Both orders
  gave the host's bytes on the card; the stripes are the law because a card can run them.
- RMS norm: `r = 1 / sqrt(sumsq(x) / n + eps)`, `y = (x * r) * g`.

## L-5 Products against coded weights (exact form)

Decided 2026-12-11 (edition 2): a product of a tensor stored as Q8_0, Q4_K, Q5_K, Q6_K or IQ4_XS with
an activation vector is a sum of integers. BF16 and F32 tensors keep the float form (decode by L-2,
then the L-4 fold), and so does every lookup of a stored row (the token embedding). The rows of a
coded tensor are whole weight blocks (32 elements for Q8_0, 256 for the others).

Activation codes, per 32 elements (`df_act32_quant`): `amax = max |x|`.

- A block with a non-finite element: codes 0, scale NaN. Every product that reads it is NaN, and the
  refusal of L-1 sees it.
- `amax < 2^-100`: a zero block, codes 0 and scale 0.
- Otherwise `inv = 127 / amax`, `d_x = amax / 127`, `q = clamp(rne(x * inv), -127, 127)` with
  `rne(v) = (v + 12582912) - 12582912`. Above the threshold `inv` and `d_x` are finite and normal.

Term `k` of a row is its `k`-th run of 32 elements. Its integer sum, exact in 32 bits in any order:

- Q8_0: `s = sum(w8 * q)`; weight scale `d_w` is the block's binary16 scale, widened exactly.
- IQ4_XS: `s = ls * sum(kv * q)`, `ls` the sub-block scale minus 32, `kv = kvalues_iq4nl[code]`; `d_w = d`.
- Q4_K, Q5_K: `s = sc * sum(code * q)`, and the offset term `m = mcode * sum(q)`; `d_w = d`, and `dmin`.
- Q6_K: `s = sc_a * sum over the first 16 of ((code - 32) * q) + sc_b * the same over the last 16`; `d_w = d`.

Every `s` and `m` is below 2^24 in magnitude (the largest case is 16,646,144, Q6_K), so its conversion
to binary32 is exact. Term `k` goes to stripe `k mod 32` of the L-4 reduction:
`p = fma((float)s, d_w * d_x[k], p)`, then for Q4_K and Q5_K `p = fma(-(float)m, dmin * d_x[k], p)`.
Stripes start from `+0`, take their terms in ascending `k`, and combine in the L-4 tree. `d_w * d_x[k]`
and `dmin * d_x[k]` are one binary32 multiply each. `df_int_matvec` in `src/df_ref.c` is the definition.

Why this form. Integer sums are equal in any order, so a CPU lane, `dp4a` and the integer tensor
cores of a card give the same value with no rule about schedule; only one or two fused steps per 32
elements are ordered, and they use the stripes a warp or four 8-lane registers already run. One scale
per 32 is the precision of stock's own card path (below). The serial fold of the draft measured on
2026-12-11 (`m2 --exact N`, an earlier commit) differs from this form only in the order of those
fused steps.

Edition 1 (2026-12-10 to 2026-12-11) kept binary32 activations: decode the block by L-2, then the
L-4 fold. `m2 --edition 1` still runs it, for comparisons; it is not a law run. On a file with no
coded tensor the two editions are the same computation.

The kit (`m1`) still carries edition 1's exact-block kernels with one scale per 256 elements
(`act_quant`, `iq4xs_exact`, `q4k_exact`); they leave when the kit takes the edition 2 kernels of each
backend. Measured on the fixture against a binary64 dot of the decoded weights and the unrounded
activations (synthetic activations): edition 2 form 5.1e-3 relative rms on IQ4_XS and 4.7e-3 on Q4_K,
and 7e-8 and 1.3e-7 against a binary64 dot of the codes; float form 4e-7 to 8e-7. End to end
(evidence at M2): the float form equals the F32 decode bit for bit, and stock's 8-bit activations move
the top token at 20 of 128 positions over 4 real layers.

8-bit activations on the whole real file (2026-12-11, `m2 --act-quant N`, an experiment outside the
law: inputs to every coded tensor rounded by the rule above with one scale per N elements, then the
float form; first 256 ids of the 4,566-token prompt, next-token logits at every position, against
the float form): N = 32 moves the top token at 12 of 256 positions (median relative rms gap of the
logits 1.25e-1, mean KL 2.1e-2 nats); N = 256 at 18 of 256 (1.47e-1, 2.5e-2). The two differ from
each other at 18 of 256. Most moved picks are near ties; five have the float form above 0.5 on its
own pick. For scale: stock against itself on this file (one token per call against one batch) moved
10 of 128, and the float form against stock 14 of 128 (evidence at M2).

Those counts are not a measure of quality. The draft exact form (`m2 --exact N`, serial fold) and the
rounded float form above differ only in the last bits of each product, and they still disagree with each
other at 11 of 256 top tokens (N = 32, median gap 9.9e-2): the model's discrete picks turn any
last-bit change into gaps of this size. Against the text itself (`tools/nll.py`, mean negative
log-likelihood of the token that follows, first 1,024 ids of the prompt, 1,023 scored): float form
0.7468 nats (top token right at 832); exact form with one scale per 32, +0.0057 (standard error
0.0074; 836 right); one scale per 256, -0.0052 (0.0087; 829 right). No difference is measured.
CPU speed of the scalar exact form on the development PC under outside load, 12 threads: 2.1 to 2.4 tokens per
second against 1.74 for the AVX2 float form.

Stock rounds the same way on a card. In llama.cpp at 60caf033b, `ggml-cuda/quantize.cu`
(`quantize_q8_1`: `d = amax / 127`, `q = roundf(x / d)`, one scale per `QK8_1 = 32` elements) feeds
both the one-column kernels (`mmvq.cu`) and the batched ones (`mmq.cu`), and
`ggml_cuda_should_use_mmq` returns true for every coded type on an NVIDIA card with integer tensor
cores. So one scale per 32 is the precision of stock's card path; the float form of this law is
finer than stock.

## L-5b Rotation by H_64 (edition 3)

`df_fwht64_f32` (`src/df_common.c`) maps each run of 64 elements to `(1/8) H_64` times it, `H_64` the
Sylvester-Hadamard matrix: stages `s` = 1, 2, 4, 8, 16, 32 in that order, each pair `(a, b)` to `(a + b, a - b)`
in binary32 with no fused step, then `* 0.125f`, which is exact because 1/8 is a power of two. The matrix
is symmetric and its own inverse, so a converter can store `W H` and the product reads `H x`.

Where it applies, when `datum.gt.routed_hadamard` is true:

- Before the routed gate and up products of a layer whose gate and up tensors are edition 3: once per
  position on the FFN input `cur` (`n_embd` wide), and every selected expert reads the result. The router
  `ffn_gate_inp` and the shared expert read `cur` as it is.
- Before the routed down product of a layer whose down tensor is edition 3: on each selected expert's
  `h = silu(g) * u` (`n_ff_exp` wide). The down product's output is not rotated.

When `datum.gt.engram_hadamard` is true and the n-gram table is DF_GT1_E128, DF_GT2_E128 or DF_GT4_E128, each decoded row
is rotated (both runs of 64) before the n-gram layer reads it.

The rotation is a property of a tensor, so a file may hold edition 3 tensors in some layers and edition 2
types in others. Gate and up of one layer are both edition 3 or neither, because they read one input.

## L-6 Elementwise functions

One algorithm per function, written in L-1 and L-3 operations only. No libm, no special-function
unit. `exp` (`df_exp1`): results `+0` at or below -104 (NaN passes through), `+inf` at or above 89;
else `k = rne(x * log2e)`, two-step reduction by `fma` with a split `ln 2`, a degree-6 polynomial
by Horner with `fma`, and the scale `2^k` applied as two exact powers of two. Constants are hex
literals in the source. `softmax`: first largest element `m`, `exp(x - m)`, the L-4 sum, divide.

The kit's `act_quant` (edition 1, one scale per 256) on a block that holds a non-finite value is
outside the law. The edition 2 rule of L-5 defines that case.

Pinned at M2 (`src/df_math.c`, `src/df_trig.c`):

| Function | Rule | Worst error found |
|---|---|---|
| `sqrt`, `1/x`, `fabs`, compare, clamp | the IEEE 754 operation, one rounding | exact by definition |
| `sigmoid(x)` | `1 / (1 + exp(-x))` | 2.15 ulp on [-80, 80]; 0 below about -88.72, where `exp(-x)` is `+inf` |
| `silu(x)` | `x / (1 + exp(-x))` | 2.18 ulp on [-80, 80] |
| `log1p(t)`, `t` in [0, 1] | `t - t*t/2` by one `fma` below 2^-12; else the fdlibm kernel on `u = 1 + t` with its correction term, constants as hex literals | 0.81 ulp |
| `softplus(x)` | `max(x, 0) + log1p(exp(-abs(x)))` | 1.52 ulp |
| `sin`, `cos` | the correctly rounded binary32 value, by integer arithmetic: 288 fraction bits, 2/pi to 384 bits, Taylor series, a rounding test that widens on failure. Domain: magnitude below 2^32; beyond it is a refusal. | 0 ulp on 276,996 inputs against 400-bit mpmath |
| RoPE base step | the constant `0x1.356656p-1f`, the correctly rounded 1e7^(-1/32). The loader refuses any other `freq_base` or rotated width until its constant is pinned. | exact |

## L-7 Selection

Top-k: larger value first, then lower index. Comparisons only.

Sampling (edition 3.2, draft; `df_sample` in `src/df_common.c`). Settings: a seed (unsigned
64-bit), a temperature `T`, `top_k` from 1 to 256 and `top_p`. `T` and `top_p` are read as whole
millionths (at most six decimals); `T` is that count divided by 10^6 in binary32, one rounding.
`T = 0` or `top_k = 1` is the argmax by the top-k rule. Otherwise the token at position `q` is drawn
from the logits `l` of position `q - 1`:

1. `i_0 .. i_{K-1}`: the `top_k` largest logits by the top-k rule.
2. `w_j = floor(exp((l[i_j] - l[i_0]) / T) * 2^24)`, `exp` of L-6, the subtraction and the division
   in binary32 with one rounding each; `w_0 = 2^24`.
3. The shortest prefix `i_0 .. i_{m-1}` whose sum `S` meets `S * 10^6 >= top_p * (w_0 + ... + w_{K-1})`,
   in integers (`top_p` in millionths, 1 to 10^6).
4. `r` = SplitMix64's finalizer on `seed + (q + 1) * 0x9E3779B97F4A7C15`, all modulo 2^64;
   `u = ((r >> 32) * S) >> 32`.
5. The pick is the first `i_j` whose running sum `w_0 + ... + w_j` exceeds `u`.

A draw depends on the seed, `q` and the logits of `q - 1` alone, so MTP drafts drawn by the same rule
leave a run's tokens and bytes those of a run without drafts. `ask` with one prompt a line draws
prompt `n` (counted from 0) with seed `+ n`, the answer that prompt gets alone with that seed.

## L-8 Refusal

A backend that cannot give the reference bytes on the probe set does not run. A failed driver
call, a missing instruction form, or a digest that differs is a refusal with a message.

## L-8b Edition 3 refusals

`df_model_load` refuses a file set in which any of these holds (`df_gt_check`, `gt_load` in `src/df_model.c`):

1. A block scale `d` is not `+0` or a positive finite binary16.
2. `reserved_zero` is not 0.
3. A sub-block scale `ls` is -128.
4. A trit byte is 122 .. 134 as an unsigned byte, which is no PT5 code.
5. A padding trit after the last weight of a plane is not 0 (the last byte of a 256 plane lies in -1 .. 1,
   of a 128 plane in -13 .. 13).
6. A DF_GT4_E128 nibble is 0, which is no code.

and when the set holds any edition 3 tensor: `datum.gt.law_edition` is not 3; `datum.gt.hadamard_block` is
not 64; `datum.gt.routed_hadamard`, `datum.gt.engram_hadamard` or `datum.gt.source_sha256` is missing;
`n_embd` or `n_ff_exp` is not a multiple of 64; an edition 3 type sits in a tensor other than a routed
expert bank (DF_GT1_XS, DF_GT2_XS) or the n-gram table (DF_GT1_E128, DF_GT2_E128, DF_GT4_E128); a tensor's data does not
start at a multiple of 4 bytes; or a layer's gate and up are not both edition 3 or both not.
The scan reads every edition 3 block once at load.

A backend with no kernels for the edition 3 types refuses the file. The CUDA and Metal backends read GT1_XS
and GT2_XS rows as stored, a run of 32 trits at a time, and form the same integer s = ls * sum(w * q) as
`df_int_block`; they refuse any other edition 3 product. The n-gram table rows are decoded and rotated on
the host, as on the CPU. The Metal kernels run on an Apple M4 (see the evidence table).

## L-9 Mods (edition 3.2, draft)

A mod is a file in the GGUF container layout, named `*.mod.dpf`, given ahead of a model's files; a mod after a model file is
refused. It changes no operation of this law: a patch mod writes experts into the base before any backend
reads them, and a splice mod adds experts that the router may choose. Mods mount in the order given.
`df_mod_mount` in `src/df_mod.c` is the definition.

Keys: `datum.mod.version` (U32) 1; `datum.mod.name`, printable ASCII without spaces, 1 to 71 bytes;
`datum.mod.base_sha256`, 64 lowercase hex digits, the SHA-256 of the set's first file that is not a mod;
optional `datum.mod.engram_sha256`, the same for the set's second file (the n-gram table file of a release
set), checked when the set has a second file; `datum.mod.mode`, `patch` or `splice`; `datum.mod.layers`,
U32 array, strictly ascending, each below the layer count (the MTP block counts); `datum.gt.law_edition` 3.
A mod pins no other mod. Hashing reads each pinned file once per load (about 2 minutes for a 15.7 GB file
on one core).

Tensors, for each listed layer L, K experts (K from `ffn_down_exps.weight`):

| Tensor | Type and shape | Mode |
|---|---|---|
| `blk.L.mod.ffn_gate_exps.weight`, `blk.L.mod.ffn_up_exps.weight`, `blk.L.mod.ffn_down_exps.weight` | DF_GT1_XS or DF_GT2_XS, the base bank's shape with K experts | both |
| `blk.L.mod.ffn_gate_inp.weight` | F32 [n_embd, K], finite, no -0.0 | splice; patch, optional |
| `blk.L.mod.expert_ids` | I32 [K], strictly ascending in 0 .. n_expert - 1 | patch |
| `blk.L.mod.gate_margin` | F32 [K], each 0 or more (+inf allowed), no -0.0 | splice |
| `blk.L.mod.scale_ids` | I32 [S], strictly ascending in 0 .. n_expert - 1 | patch, optional |
| `blk.L.mod.ffn_gate_exps.scales`, `blk.L.mod.ffn_up_exps.scales` | I8 [10 n_embd / 256, n_ff_exp, S] | patch, with `scale_ids` |
| `blk.L.mod.ffn_down_exps.scales` | I8 [10 n_ff_exp / 256, n_embd, S] | patch, with `scale_ids` |

Patch: for each id, the loader copies the mod's gate, up and down rows (and router rows, if given) over
that expert of layer L in a copy of the bank (and of the router) made at load; layer L reads the copy,
and the mapped files are never written. Only the banks and routers a patch writes are copied. A patch
writes only into a file the mod pins. The types are the base bank's. The set then gives the bytes of
base files with those rows written in.

Scales: a patch mod may also give, for the base experts in `scale_ids`, a record of 10 bytes for every
block of their gate, up and down rows, in the order of the blocks: d (binary16) and ls[8], the block's
bytes 0 to 1 and 4 to 11 in L-2b. A layer of a patch mod holds whole experts, scales, or both; K counts
the whole experts only. The banks must be GT1_XS or GT2_XS with rows of whole blocks. Each record must
pass L-8b rules 1 and 3 as its block would. The set gives the bytes of base files with each record
written over its block; the pages are not written: the CPU puts the records into a copy of the expert's
rows as it reads them, and a card into the copy of the bank it uploads. An expert takes whole rows or
scales from one mod, never both and never from two mods.

Splice: the router of each spliced expert gives z_k (an L-4 dot of the layer input, as for the base
router), and s_k = z_k - margin_k. Let b be the base logit of the layer's n_used-th pick. If no s_k > b,
the layer is the base's layer. Otherwise the n_used picks are the largest under the key (base pick: its
logit; spliced expert with s_k > b: s_k), larger first; ties: a base pick before a spliced expert, base
picks in their order, spliced experts in mount order. The weights are the softmax (L-6) of the n_expert base
logits followed by every z_k of the layer, entered or not, taken at the picks and normalized as for the base
(so a large z_k behind a large margin lowers the picks' sum, down to the base's floor of 2^-14). A spliced
expert reads H_64 x and H_64 h (L-5b), so its base must be edition 3 with `datum.gt.routed_hadamard` true.
Spliced experts of one layer: at most 256.

Refusals, besides L-8b on every edition 3 block of a mod: a key above missing or out of its range; a
mod tensor that is no part of its layers and mode, or a name twice; a part with another type, shape, or
data not at a multiple of 64 bytes; a pin that is not the file's SHA-256 (`--allow-base-mismatch` runs the
set and prints that the run is not a law run); a set of only mods; a mod after a model file; a splice mod
over a base that is not edition 3 with `routed_hadamard`; in a patch, a type other than the base bank's, a
router patch over a router that is not F32, a write into a file the mod does not pin, an expert written
by two mods, scales over a bank that is not GT1_XS or GT2_XS or not in a pinned file, a record that fails
L-8b rule 1 or 3, `.scales` without `scale_ids`, or an expert in both `expert_ids` and `scale_ids`. Tools that read the base itself (`gtcal`) refuse mods. Backends: every system runs patch and scales
mods (no private view of a file is taken); the CUDA and Metal backends run a patch mod on its bank copies,
put a bank with a mod's scales on the card from a copy, and refuse splice mods until they have their kernels.

## Evidence at edition 3 (`sh check.sh`)

| Check | Result |
|---|---|
| `src/m1gt.c`: H_64 on 1,024 vectors of 64 (subnormals, signed zeros, scales to 2^100), the four ternary decoders on canonical blocks with edge scales, and the exact GT1_XS and GT2_XS products (64 rows of 2,048 against 64 vectors, one with a zero block); scalar and AVX2, gcc 13.3 at -O0 and -O2, clang 18 at -O3 | one digest per check, pinned as `fwht64`, `gt_decode`, `gt1_exact`, `gt2_exact` |
| Synthetic model with edition 3 experts (`fixtures/tiny_gt.gguf` in front of `tiny.gguf`, written by `tools/make_tiny_gt.py`: GT1_XS and GT2_XS banks, a merged gate and up, layers with only one rotated boundary and one with none, n-gram table GT1_E128), 300 positions, scalar and AVX2, 1 to 4 threads, token by token and layer by layer | one logits digest, `bb215928...743a86`; with the table as GT2_E128 (`tiny_gt_e2.gguf`), `092b9119...5f07d8`; as GT4_E128 (`tiny_gt_e4.gguf`), `9665ec4e...6b27f8` |
| The same file with `routed_hadamard` or `engram_hadamard` false | other digests, so both rotations are on the path |
| 15 byte patches: 12 of `tiny_gt.gguf` (`fixtures/tiny_gt.refuse`) and 3 of `tiny_gt_e4.gguf` (`fixtures/tiny_gt_e4.refuse`), one per refusal | each refused with its reason |
| NEON as AArch64 code under qemu-user, gcc 13.3 at -O2: `src/m1gt.c`, and both synthetic models at 1 and 4 threads, token by token and layer by layer | the same digests (emulated arithmetic, so a check of the code, not of a chip) |
| CUDA device kernels compiled for the CPU with the warp operations emulated (`-DDF_EMU`), `tiny_gt.gguf` in front of `tiny.gguf`, 300 positions x 8 layers, against scalar: token by token with `--fuse 0`, `5`, `8` and `13`, and layer by layer in passes of 7 and 33 positions on the tensor cores and of 33 without | equal at every position and layer; logits digest `bb215928...743a86`, grid root `15b68175...1520a9`; with the GT2_E128 table, `092b9119...5f07d8`; with the GT4_E128 table, `9665ec4e...6b27f8` |
| The same emulation with the rotation of h before the routed down product left out | differs at position 0, layer 0 |
| PTX law check on `ptx/df_fwd.ptx` with the GT decode and `k_fwht64` | every float instruction is on the list and carries `.rn` |
| MTP synthetic model (`fixtures/tiny_mtp.gguf` in front of `tiny.gguf`, written by `tools/make_tiny_mtp.py`: layer 8 is the MTP block), 20 prompt ids and 40 greedy tokens: plain steps, and `df_generate` with D 1, 3 and 7, the block's own drafts and drafts that are the greedy tokens with every fifth one wrong, step and layer by layer, scalar and AVX2, 1 and 4 threads; NEON under qemu-user | one logits digest, `1b1e3edb...e72b875`; with forced drafts, D 3: 16 trunk passes for 40 tokens, D 7: 8 |
| The CUDA emulation (`-DDF_EMU`) on the MTP synthetic model: `df_card_generate` with D 0, 1, 2, 3 and 7, the block's own drafts and the forced ones, in steps and in passes of 4 to 9 positions, `--fuse 0` and `7`, a stop token; and with the edition 3 trunk and an edition 3 MTP layer; and at the real model's widths (`make_tiny.py wide`: state 128, the packed recurrent kernel), 32 positions | the logits digest of plain steps and the grid root of plain steps; the drafts' logits (`draft digest`) equal the CPU's for every D and flag set; with the rollback left out, another digest |
| PTX law check on `ptx/df_fwd.ptx` with the snapshot stores, `k_copy` and `k_mtp_pair_b` | every float instruction is on the list and carries `.rn` |
| Metal: the GT run decoder of `src/df_metal.metal` (`gt_words`) compiled as C++ against `tools/gt_codec.py`, 200 random blocks of each of GT1_XS and GT2_XS | every weight equal |
| Metal on an Apple M4 (macOS 27, Apple clang 21), the card leg of `check.sh`: `tiny_gt.gguf` in front of `tiny.gguf`, 300 positions x 8 layers against scalar, token by token and in passes of 33 positions | equal at every position and layer; logits digest `bb215928...743a86`, grid root `15b68175...1520a9` |
| The same Metal check on a copy of the shader with one constant changed: the `k_fwht64` scale 0.25, the GT2_XS offset 3, or the GT1_XS offset 0 | each differs, at layer 0 or 1 of position 0 |
| Metal on an Apple M4: `df_card_generate` on the MTP synthetic model with D 0, 1, 2, 3 and 7, the block's own drafts and the forced ones, in steps and in passes of 4 to 9 positions, `--fuse 0` and `7`, a stop token; and with the edition 3 trunk and an edition 3 MTP layer | the logits digest of plain steps and the grid root of plain steps; the drafts' logits equal the CPU's for every D and flag set; with the rollback left out, another digest |
| Metal on an Apple M4 (24 GB): the real 35B file with its MTP block (`blk.40`, Q5_K experts, staged as a spillover layer), check prompt and 27 greedy steps: MTP off; `df_card_generate` with D 3; forced drafts with D 3 and 7 | logits digest `747fcc60...9282e9` in every run, with 12 to 14 drafts rejected and rolled back; draft digests equal the CPU's: `25b2a7c3...f9fe32`, `069d8b9d...728902`, `d553c406...bb123d` |
| The CUDA emulation: converter records from `gtcal tap-card` (the card in passes of 7 or 32 positions, a fresh context per sequence of 32) against `gtcal tap` (CPU steps), 9 sequences of `fixtures/tiny.ids`: edition 2 layers 0, 3, 5; edition 3 layers 1, 2, 7; the MTP block alone | the same bytes |
| Real release pair (`Qwen4-35B-A3B-GT1.dpf` `72538268...ea5f36` with `Qwen4-35B-A3B-GT1-engram.dpf` `c7810a76...54c34`), check prompt and 27 greedy steps (`check.sh` step 4): x86-64 AVX2 (24 threads) and RTX 3090 Ti CUDA on WSL, Apple M4 NEON and Apple M4 Metal on macOS (24 GB Mac mini), and with MTP drafts (D 3, 16 of 33 kept) on x86-64 CPU, Apple M4 NEON, RTX 3090 Ti CUDA and Apple M4 Metal | one logits digest in every run, `439cbeac...af63a44`, pinned as `gt_model_logits` |
| Every edition 2 digest in `DIGESTS` | unchanged |

## Evidence for mods (edition 3.2, draft; `sh check.sh`, `sh run_m3.sh`)

| Check | Result |
|---|---|
| `fixtures/birth.mod.dpf` (splice, layers 0, 2, 4, 6, 3 experts each, down all zero, margins +inf) and `out.mod.dpf` (margins 1e6) in front of `tiny_gt.gguf` and `tiny.gguf`, written by `tools/make_tiny_mod.py`, 300 positions, AVX2, all threads | the base's logits digest `bb215928...743a86`, no expert enters |
| `in.mod.dpf` (margins 0), `patch.mod.dpf` (layers 1, 2, 7, experts 1 and 5, router rows at 7, pins `tiny.gguf` as the second file) and the two together: scalar, 1 thread, token by token; AVX2, 1 thread, token by token; AVX2, all threads, layer by layer | one digest each: `06dba8e1...2d04f1` (474 entries), `bba24751...3988d8`, `617c7b9b...cc4c29` |
| Copies of `tiny_gt.gguf` and `tiny.gguf` with `patch.mod.dpf`'s rows written in (`fixtures/mod_patch.equiv`), with no mod and with `in.mod.dpf` in front (`--allow-base-mismatch`) | `bba24751...3988d8` and `617c7b9b...cc4c29` |
| `scales.mod.dpf` (scales for layer 0's 8 experts and experts 2 and 6 of layers 2 and 3, the merged gate and up bank at 2; expert 3 of layer 2 whole) and `scales_patch.mod.dpf` (the same experts whole: the base's blocks with those records written in, and expert 3): scalar, 1 thread, token by token; AVX2, 1 thread, token by token; AVX2, all threads, layer by layer | one digest, `7bd0e77a...c5e5bf`; with `patch.mod.dpf`, in either order, `0d126e69...572505` |
| 38 cases: 28 byte patches of the mod files (`fixtures/mod.refuse`) and 10 sets (a wrong patch type, one expert patched twice, only mods, a wrong base, a mod after the model, a splice over an edition 2 base, scales over an IQ4_XS bank, one expert's scales from two mods, whole experts without a down bank beside scales, `.scales` without `scale_ids`) | each refused with its reason |
| CUDA emulation (`-DDF_EMU`): `scales.mod.dpf` in front of the base, token by token (`--fuse 0`, `13`) and in passes of 33 (tensor kernels) and 7 positions | equal to the CPU at every position and layer; `7bd0e77a...c5e5bf` |
| CUDA emulation (`-DDF_EMU`): `patch.mod.dpf` in front of the base, token by token (`--fuse 0`, `13`) and in passes of 33 positions with the tensor kernels | equal to the CPU at every position and layer; `bba24751...3988d8`, grid root `ce54e0c6...07c476`; `in.mod.dpf` refused by name |
| Every edition 3 and edition 2 digest in `DIGESTS` | unchanged |

## Evidence for sampling (edition 3.2, draft; `sh check.sh`, `sh run_m3.sh`)

| Check | Result |
|---|---|
| `tiny_mtp.gguf` in front of `tiny.gguf`, 20 prompt ids, 40 tokens drawn with `--temp 0.6 --top-k 20 --top-p 0.95 --seed 7`: plain steps; drafts D 3; drafts D 1, 3, 7 that are the drawn tokens with every fifth one wrong (kept and rolled back), prefill; scalar and AVX2 | one logits digest `a96282b6...703227`, tokens unlike the greedy run's; the block's drafts (D 3), drawn with their own positions, `ae5f26fe...a85cbe`. A draft drawn with a wrong position would change only how many drafts are kept, not a byte; the fixture's block drafts are never kept, so the rate is a check for the real model |
| `tools/check_sample.py`: the five steps above written again in Python (binary32 by numpy, `fma` exact in fractions), on the plain run's logits | 41 of 41 draws equal |
| `--temp 0`; `--temp 0.6 --top-k 1` with drafts D 3 | the greedy digest `1b1e3edb...2b875` |
| `ask`, three copies of one prompt on one load with seed 5, against three lone runs with seeds 5, 6, 7 (scalar, AVX2, card) | equal, `15d7af01...dded80` |
| CUDA emulation (`-DDF_EMU`): drafts D 3, and the drawn tokens as drafts with every fifth one wrong in passes of 7, against the CPU | equal at every position; `a96282b6...703227` |
| CUDA on an RTX 3090 Ti (WSL) and an A100-SXM4-80GB, the card legs of `check.sh`: the drafts D 3 drawn on the card, kept and rolled back, steps and prefill; `ask` with three seeds on one load | the drafts' logits and the drawn tokens equal the CPU's; `ask` at `15d7af01...dded80`. The Metal leg is written; its receipt is to come |

## Evidence at M1

| Check | Result |
|---|---|
| One digest per kernel, gcc 13.3 and clang 18.1 at -O0, -O2, -O3, scalar, scalar with `-mfma`, AVX2 (18 builds, Xeon) | pass |
| Same digests, gcc 11.4 (9 builds) and gcc 13.3 with clang 18.1 (18 builds), Ryzen 9 5900X (development PC) | pass |
| Decoders against gguf-py 0.17.1, 1,048,576 weights each | IQ4_XS bit-equal; Q4_K bit-equal |
| Decoders against gguf-py at 60caf033b, 2,048,000 weights each: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, BF16, F16 (M2) | all bit-equal |
| `exp`, AVX2 against scalar, all 2^32 inputs | 0 differ |
| Device kernels compiled for the CPU and run through the card wrappers (`-DDF_EMU`), gcc and clang | same digests |
| PTX law check (`tools/check_ptx.py`) on `ptx/df_kern.ptx` | every float instruction carries `.rn` |
| Device kernels on an RTX 3090 Ti (sm_86, driver 616.92), PTX loaded through `libcuda.so.1` in WSL and `nvcuda.dll` on Windows | the same digests (top-k runs on the host on this backend) |
| `exp` on the card against scalar, all 2^32 inputs | 0 differ |
| MSVC 19.44 at /O2 and /Od, scalar and AVX2 (same PC) | the same digests |
| Scalar and NEON as AArch64 code under qemu-user, gcc 13.3 at -O0, -O2, -O3 and clang 18.1 at -O2 | the same digests (emulated arithmetic, so a check of the code, not of a chip) |
| Scalar and NEON on Apple silicon (Mac mini M4, macOS 27.0.1, Apple clang 21.0.0 at -O0, -O2, -O3; `gcc` there is the same compiler, so 6 distinct builds run under two names) | the same digests |
| `exp`, NEON against scalar on the M4, all 2^32 inputs | 0 differ |

The fixture is one expert slice of real Qwen4 weights per format (`fixtures/MANIFEST.json` gives
the GGUF offsets and SHA-256 of each) and 64 activation vectors of exact integers from xorshift64*.
A build with contraction forced on did not change a digest on this fixture, so the fixture does
not by itself witness L-3; the compile flags and the PTX check do.

## Evidence at edition 2 (`sh run_m2.sh`)

| Check | Result |
|---|---|
| Synthetic model, 300 positions, exact form: gcc 13.3 and clang 18.1 at -O0, -O2, -O3, 1 and 3 threads, token by token and layer by layer, n-gram table in a second file (scalar kernels in every build) | 22 runs, one logits digest, `775c4437...b22126` |
| The same weights stored as F32, and the quantized file under `--edition 1` | 8 runs, one digest, `935dfaa6...a8c2a3` (the edition 1 digest) |
| The scalar reference under AddressSanitizer and UndefinedBehaviorSanitizer, synthetic model and the fixture rows with zero, tiny, NaN and infinite blocks | clean; a NaN block gives NaN outputs |

| The card kernels in the exact form (`dp4a` four-way byte dot steps, a warp per row, lane `s` the terms `k = s mod 32`; codes written by `k_act32` before each stage), compiled for the CPU with the warp reductions emulated: synthetic model, 300 positions x 8 layers, token by token and prefill with 7 and 64 positions in a pass (`sh run_m3.sh`) | equal to the CPU at every position and layer; logits digest `775c4437...b22126`, grid root `459a1d51...eac87d` |
| That emulation under AddressSanitizer and UndefinedBehaviorSanitizer, 14 positions, token by token and prefill | clean, equal |
| Tensor-core kernels (`_m`, cards from sm_80 on, `ptx/df_fwd80.ptx`): in a prefill pass a warp takes 16 rows of Q8_0, Q4_K, Q5_K or IQ4_XS weights through the 32 positions of a pass group with `mma.sync` m16n8k32 on signed bytes. The instruction gives the term sums `dp4a` gives (integers, exact in any order); each lane folds its four (row, position) sums per multiplication in the order of L-5, stripes in the order of the L-4 tree, five partial sums held at a time. The codes of a group lie side by side (`k_act32_m`), and a term's loads are issued before its products. The FFN of a pass takes its (position, pick) pairs expert by expert (`k_ffn_grp_m`), so a tile of an expert's rows serves up to 32 pairs; the order of the pairs changes no value. The mixer's up product (Q6_K: a half of a run per multiplication, the other half's weights as zeros, so the two half sums meet their integer scales as in `dp4a`) runs the same way (`k_up_mix_m`). In that emulation, with the instruction emulated from the fragment layout a card reports: 7, 33 and 64 positions in a pass, against `--tensor 0`, with 16, 8 or 4 products held per lane (`-DDF_MG=4`, `2`, `1`; 4 is the build), and under the sanitizers | equal to the CPU at every (position, layer); the same grid root; clean |
| Sparse attention logits and values of a prefill pass with a warp per (KV head, cell) and (KV head, element): a key or a value is read once for the query heads that share its KV head, each head's fold as before, and a value warp takes four elements (a single step keeps a warp per head); in that emulation, token by token and prefill, and under the sanitizers | equal to the CPU at every (position, layer); clean |
| PTX law check on `ptx/df_fwd.ptx` (`469c3b12...a8b02506`, target sm_61 for `dp4a`) and `ptx/df_fwd80.ptx` (`16ca3963...c6d0ca11`, target sm_80) | every float instruction is on the list and carries `.rn` |
| RTX 3090 Ti, tensor-core kernels for the shared tensors (PTX `9d3c9d6e...9f4c8ae8` with `06b031ea...0743e249`): synthetic model, token by token and prefill with 1, 7, 33 and 64 positions in a pass, with and without `--tensor 1`; real file, 256 positions of prefill against the CPU (AVX2 build); real file, 4,566 positions with 64, 128, 256 and 512 positions in a pass; check prompt and 250 greedy steps, five runs | equal at every (position, layer): 256 x 40 states, logits `67c8ce89...c2adbc`, grid root `89dd5f1d...f5dd97`; one logits digest for the 4,566 positions at every setting, `d0a650f6...86b3ba`; 305 to 346 positions per second against 255 with `--tensor 0`; decode `e41f35c2...648ab3` in all five, 123 tok/s |
| RTX 3090 Ti, the FFN experts on the tensor cores and a term's loads issued first (PTX `d4ef36d7...985cad6e` with `1b41fb7e...d2c1e754`, and the builds at `-DDF_MG=2` and `1`): synthetic model, 12 cases; real file, 256 positions of prefill against the CPU for each build; real file, 4,566 positions with 128, 256, 512 and 1,024 positions in a pass; check prompt and 250 greedy steps, three runs | equal at every (position, layer) for each build, the digests above; `d0a650f6...86b3ba` in all 11 runs of the 4,566 positions; 506 to 517 positions per second at 512 or 1,024 in a pass. The timed kernels sum to 1.73, 1.91 and 2.30 ms per position at 16, 8 and 4 products per lane, so 16 is kept; decode `e41f35c2...648ab3`, 121 tok/s |
| RTX 3090 Ti, the mixer's up product on the tensor cores and the value warp of four elements (PTX `793c9722...00d62d2e` with `fc53efe7...80590480`): synthetic model, 8 cases; real file, 256 positions of prefill against the CPU; real file, 4,566 positions with 512 and 1,024 positions in a pass, three runs each; check prompt and 250 greedy steps, three runs | equal at every (position, layer), the digests above; `d0a650f6...86b3ba` in all 8 runs; 658 to 668 positions per second at 512 in a pass and 724 to 731 at 1,024 (the first run after a checked run is slow and left out); decode `e41f35c2...648ab3`, 122 to 123 tok/s |
| RTX 3090 Ti, the binary32 rows of a tensor stage as a launch over a table of their own, and Q6_K rows in a stage's tensor-core launch (PTX `469c3b12...a8b02506` with `16ca3963...c6d0ca11`): synthetic model, 8 cases; real file, 256 positions of prefill against the CPU; real file, 4,566 positions with 512 and 1,024 positions in a pass, three runs each; decode, 250 greedy steps | every digest as pinned and equal to the CPU at every (position, layer); 640 to 682 tok/s with 1,024 in a pass while another program's compiles loaded the CPU (731 on the quiet run of the build before); decode 118 |
| RTX 3090 Ti, a tile's warps (one per group of 32 positions) side by side and 256-thread blocks for a pass's launches (tensor PTX `950b579c...86866a13`): synthetic model at 7, 33 and 64 positions in a pass; real file, 256 positions against the CPU; real file, 4,566 positions, 1,024 in a pass, alternated with the build before on a PC loaded by another program; decode | every digest as pinned and equal to the CPU at every (position, layer); 742 to 757 tok/s against 693 to 699; the attention input products take 0.17 ms per position against 0.26; decode 116 |
| RTX 3090 Ti, two earlier forms that shared a weight read on `dp4a` (a warp per row taking up to 16 positions, PTX `8708cec2...14fb17`; a thread per (output, position), 32 positions to a warp, PTX `e03f9556...7d188d`): synthetic model; real file, 256 positions of prefill against the CPU; real file, 4,566 positions at several pass sizes | equal at every (position, layer); one logits digest for the 4,566 positions at every setting, the token by token one. Both slower than a warp per (output, position) (146 to 200 and 95 to 105 against 237 to 257 positions per second) and removed |
| RTX 3090 Ti, PTX `649e2bed...a0a940` (the kernels before the pass twins): synthetic model, 300 positions, token by token and prefill with 64 positions in a pass, checked against the CPU | equal at every (position, layer); logits `775c4437...b22126`, grid root `459a1d51...eac87d` |
| RTX 3090 Ti, the same PTX: real file, check prompt and 27 greedy steps, checked against the CPU (AVX2 build) | equal at every (position, layer), 32 x 40 states and the logits; logits `747fcc60...9282e9`; grid root `2febc435...ef682c` |
| Real file (Qwen4-35B-A3B UD-IQ4_XS), check prompt and 27 greedy steps, CPU: MSVC 19 x86-64 (24 threads), Apple clang 21 on an M4 (1 thread), gcc 13.3 Linux arm64 (9 threads) | one logits digest, `747fcc60...9282e9`, pinned as `model_logits` |

| AVX2 kernel of the exact form (`df_avx2.c` `int_matvec`: the eight run sums of a 256 block in one vector, four accumulators by block index mod 4, the two fma steps per term, the tree), synthetic model in the 30 runs of `run_m2.sh` | the same digests; 465 against 120 tok/s for the scalar kernel on one thread |
| That kernel against the scalar one on 2,000 random rows of the five coded types, with all-ones, 0x80 and 0x7F/0x81 bytes and zero blocks; gcc -O0 and -O2, clang -O2, and under the sanitizers | every finite output byte-equal; an output that is NaN in one is NaN in the other; clean |

| NEON kernel of the exact form (`df_neon.c` `int_matvec`: the integer sums by 16-lane byte products, the float steps of the scalar kernel), built for aarch64 and run under qemu-aarch64: the random-row test above at -O0 and -O2, and the synthetic model, 20 positions | every finite output byte-equal to the scalar kernel; the model digest equals the x86 one |

| NEON kernel on an M4: real file, check prompt and 27 greedy steps, Apple clang 21 (1 thread) and gcc 13.3 Linux arm64 (9 threads) | `747fcc60...9282e9`; 7.96 s against 48.0 s for the scalar kernel on macOS |
| Apple Metal 32-lane `simdgroup` kernels on an M4 (`src/df_metal.metal` + `src/df_metal.m`, 24 GB Mac mini, `#pragma clang fp contract(off)`, `fastMathEnabled = NO`, integer subnormal `ldexp`/`div`, Tuckerman-checked `sqrt_rne`, zero-copy `MTLStorageModeShared` GGUF mapping with spillover expert staging and `mmap` `Q8_0` Engram): 11 M1 kernels; synthetic model 300 positions x 8 layers token by token and prefill `--batch 33` against `ref`; real 35B file, check prompt and 27 greedy steps | all 11 M1 digests equal; synthetic 2,400 cells equal (`775c4437...b22126`, grid root `459a1d51...eac87d`); real 35B file `747fcc60...9282e9` (`1.94 s` decode, `13.90 tok/s`) |

The tables below this section are edition 1.

## Evidence at M2 (the forward pass, edition 1)

| Check | Result |
|---|---|
| Synthetic model of the architecture (8 layers, every storage type of the real file), 300 positions: gcc 13.3 and clang 18.1 at -O0, -O2, -O3, scalar and AVX2, 1 and 3 threads | 22 runs, one logits digest |
| The prompt fed layer by layer (`df_prefill`: every position through layer 0, then layer 1, ...) instead of token by token, 4 builds | the same digest; so is a greedy continuation after it |
| The same weights decoded by gguf-py and stored as F32 | the same digest |
| The n-gram table in a second file | the same digest |
| Against stock llama.cpp (60caf033b, CPU, F32 cache) on the F32 file, 300 positions | worst relative rms gap 3.8e-6 (3.1e-6 on the development PC), same top token at all 300; 7.9e-6 under the chain order. Stock against itself (one token per call against one batch) differs by up to 2.7e-5. |
| Model with the real widths (2048 wide, 16 heads, 4 layers, 16 experts), 300 positions, against stock (chain order; not rerun) | worst gap 4.3e-6, same top token at all 300 |
| The same model under AddressSanitizer and UndefinedBehaviorSanitizer | clean |
| The same script on the development PC (Ryzen 9 5900X, WSL, gcc 13.3 and clang 18.1) | 22 runs, the same digest; 3.1e-6 from stock |
| The same model on Apple silicon (Mac mini M4, Apple clang 21), scalar and NEON | the same digest |

Real file (Qwen4-35B-A3B UD-IQ4_XS with its n-gram table, development PC, 2026-12-10):

| Check | Result |
|---|---|
| 5 prompt tokens and 27 greedy steps: scalar with 24 threads, AVX2 with 24 threads, AVX2 with 7 threads (gcc 13.3, WSL) and AVX2 with 24 threads (MSVC 19.44, Windows) | one logits digest, `50d3e29a...9c8c20` (`733c6f50...0e8931` under the chain order, same generated ids); the text is the list stock wrote in the M0 baseline |
| First 4 layers of the real file with its embedding and head (`tools/cut_model.py`), 128 positions: the stored types against the same weights as F32 | the same digest, `e17fab3e...ce89f4` |
| That cut against stock llama.cpp on the F32 copy | worst relative rms gap 1.25e-6, median 4.3e-7, same top token at 128 of 128 (7.7e-6 under the chain order) |
| Stock on the quantized cut against stock on the F32 copy | median gap 4.9e-2, worst 3.6e-1, same top token at 108 of 128 |
| All 40 layers, 128 positions, against stock on the quantized file (chain order; not rerun) | median gap 1.6e-1, same top token at 114 of 128 |
| Stock against itself on the quantized file, one token per call against one batch | median gap 1.1e-1, same top token at 118 of 128 |

Stock on a CPU rounds the activations to 8 bits in every product against quantized weights
(`vec_dot_type` Q8_0 or Q8_K). On a quantized file stock therefore sits far from itself on the
same weights stored as F32 (synthetic: median gap 7e-2, top token equal at 268 of 300; real
weights, 4 layers: 4.9e-2 and 108 of 128), while the float form of L-5 gives the F32 bytes
exactly. Stock on quantized weights is a loose witness; the F32 copy is the tight one. The whole
real model has no F32 copy that fits a disk here, so its 40 layers are witnessed tightly on the
first 4 and loosely end to end.

## Evidence at M3 (the card forward pass, `sh run_m3.sh`, edition 1)

The CPU pass is the referee: `m3 --grid --check` compares the residual after every layer of every
position, and the logits, byte for byte.

| Check | Result |
|---|---|
| PTX law check on `ptx/df_fwd.ptx` (28 kernels) | every float instruction is on the list and carries `.rn` |
| Device kernels compiled for the CPU with the warp reductions emulated, synthetic model, 300 positions x 8 layers, against scalar and against AVX2 | equal at every position and layer; logits digest `935dfaa6...a8c2a3`, the M2 digest |
| The same with the n-gram table in a second file, and with greedy steps after the prompt | equal |
| Model with the real widths, 16 positions x 4 layers | equal |
| The emulation under AddressSanitizer and UndefinedBehaviorSanitizer, 14 positions | clean, equal |

On the RTX 3090 Ti (development PC, driver 616.92, PTX `afe8fb7d...109134`, MSVC 19.44 through `nvcuda.dll`
unless noted, 2026-12-11 UTC), each run with `--grid --check`:

| Check | Result |
|---|---|
| Synthetic model, 300 positions x 8 layers, through `libcuda.so.1` (WSL, gcc 13.3), queued launches and recorded graph | equal to the CPU at every position and layer; logits digest `935dfaa6...a8c2a3`, state digest `975847ee...9a69b4`, the emulation's |
| First 4 layers of the real file, 128 positions | equal; logits digest `e17fab3e...ce89f4`, the CPU's |
| The same cut, 4,566 positions (sparse selection active past position 2,051) | equal at every position and layer; logits digest `11904f5a...8c11`, the CPU's |
| Real file, all 40 layers, 5 prompt tokens and 27 greedy steps | equal at 32 positions x 40 layers; logits digest `50d3e29a...9c8c20`, the CPU's; the same 27 ids |
| Card memory, real file | 18.38 GiB held (weights and state), 3.8 GiB free with the desktop on the card |
| Decode speed, real file, 5 prompt tokens and 250 greedy steps, five runs alternated with the build before it | 116.0 to 118.2 tok/s, mean 117.6, one logits digest (`0f1b4818...a2ae99`) in every run of every build; 628 launches per step, replayed as one recorded graph. Stock: 125 tok/s. At the bar (113). |

A step on the real file is 8.5 ms: 8.0 to 8.3 ms waiting for the card's graph, 0.04 ms of host
work (the token row and the n-gram rows; the RoPE tables of the next position are computed during
the wait), 0.15 ms of copies in and out, 0.03 ms to start the graph.

The speed came in ten measured rounds from 25 tok/s (852 queued launches per step), each with
the digests above unchanged: the step as one recorded graph; one launch per stage; weights laid
out on the card so a lane reads the codes of its terms in one word (same values, same
operations); a product kernel per storage family, which needs fewer registers per thread, so a
multiprocessor holds more warps; block scales decoded once per warp and passed between lanes by
shuffle; block outputs added into the residual streams by the kernel that computes them.

## Not claimed

- PTX: the rule that `.rn` instructions are not fused or reordered by the driver's compiler is
  taken from the PTX ISA document ([NVIDIA-PTX-ISA-9.5], instruction text not quoted here). The
  card run agrees on one card and one driver; it is a probe, not a proof for other cards.
- Metal: its shading language specification permits round toward zero and flushed subnormals with no
  query, so `src/df_metal.metal` disables contraction and fast-math, scales subnormal `exp` and
  `softmax` quotients in integer arithmetic, and verifies `sqrt` by a Tuckerman `fma` residual test.
  Like the PTX card run, the M4 Metal run (`receipts/mac-mini-m4-metal.json`) is a verified probe on
  that GPU and OS, not a proof for arbitrary Metal devices.
- Float tensor cores are outside the law (products there truncate and do not normalize partial
  sums; Fasi, Higham, Mikaitis, Pranesh 2021). Integer tensor cores are exact and allowed for L-5.
