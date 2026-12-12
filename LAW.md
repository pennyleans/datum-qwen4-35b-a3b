# detfloat arithmetic law

Status: edition 2, 2026-12-11. Edition 1 (2026-12-10) kept binary32 activations in every product;
edition 2 changes L-5 only: products against coded weights are exact integer sums. Every digest of a
model with coded tensors is an edition 2 digest; edition 1 digests are marked as such where they remain.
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

## L-5, edition 3 (draft, not the law)

This draft asks for row sums that are integers from end to end, so that no step of a
product is ordered. `m2 --edition 3` and the build flavor `-DDF_ED3` run this draft; every digest
named elsewhere on this page is an edition 2 digest. The draft becomes the law only by a new status
line here, with its own digests.

Activation codes, per run of 32 elements (`df_act3_quant`): the run's scale is `m * 2^h`, `m` in
4..7, the least such with `amax <= 127 * m * 2^h` (`amax = max |x|`). With `amax = f * 2^E`, `f` in
[0.5, 1): `f <= 635/1024`: `m = 5, h = E - 10`; `f <= 762/1024`: `(6, E - 10)`; `f <= 889/1024`:
`(7, E - 10)`; `f <= 1016/1024`: `(4, E - 9)`; else `(5, E - 9)`. Codes `q = rne(x * (R[m] * 2^-h))`,
`R[m]` the binary32 nearest `1/m` (bit patterns `0x3E800000`, `0x3E4CCCCD`, `0x3E2AAAAB`,
`0x3E124925` for `m` 4, 5, 6, 7): the scale is one binary32 (`R[m]` with its exponent lowered by
`h`), the product one multiply and one rounding, `|q| <= 127`. A run with `amax < 2^-100`: codes 0,
`h = -110`, `m = 4`. A run with a non-finite element: codes 0, `h = 127`. `G` is the largest `h` of
the vector.

Weights, per row (`df_row_unit3`): `ex` is the binary exponent (as `frexp` gives it) of the row's
largest block scale in magnitude (`d`, and `dmin` for Q4_K and Q5_K; for Q8_0 the scales of its
32-element blocks). Each block scale becomes `W = rne(d * 2^(15 - ex))`, a 16-bit integer
(`Wmin` from `dmin`). A non-finite scale: the row's outputs are NaN.

A row (`df_int3_matvec`). Run `k` has edition 2's integer sum `s` (its sub-block scale included)
and, for Q4_K and Q5_K, the sum of its codes `M = sum(q)` and its offset code `mcode`. With
`r = G - h[k]`, `c = min(r, 31)` and `K = 2 * m[k]` (8, 10, 12 or 14):

- `a = (s * K) >> c` and `Mk = (M * K) >> c`, arithmetic shifts (floor): the run's sums on the
  vector's unit `2^(G - 1)`. `|s| < 2^24`.
- `S = sum over runs of W * a - Wmin * (mcode * Mk)`, in 64-bit integers. `|a| < 2^28`, so the 8
  runs of a block sum in 32 bits before `W` multiplies, and `|S| < 2^53` for rows up to 16,384
  elements, the bound the upload checks. The sum is exact in any order and any grouping.
- `y = ((float)S * 2^(G - 1)) * 2^(ex - 15)`: one conversion (round to nearest even) and two exact
  scalings. `G = 127` or a non-finite scale: `y` is NaN, and the refusal of L-1 sees it.

What changes against edition 2: the activation scale of a run moves in quarter steps (the largest
code of a run lies above 101, where edition 2 reaches 127), small block scales of a row round to 16 bits on the row's unit, runs far under the
vector's largest lose low bits, and one rounding per output replaces one per run. What it buys: no
float step and no order rule inside a product, so a card may sum a row in any tiling with integer
state alone.

Measured (2026-12-12, CPU, the first 2,048 ids of the 4,566-token prompt, `tools/nll.py`, mean
negative log-likelihood of the next token against edition 2 on the same ids): +0.0046 nats, standard
error 0.0038 (edition 2: 0.6188 nats); the top token equals edition 2's at 1,993 of 2,048
positions. Share of runs by `r`: 0.112 at 0, 0.493 at 1, 0.284 at 2, 0.083 at 3, 0.020 at 4, 0.0083
above (the runs that lose bits). An earlier form that kept 14 bits under the unit measured +0.0033
(0.0039). All 4,566 tokens of the real prompt against edition 2: the power-of-two draft +0.0043
nats (standard error 0.0022), quarter steps +0.0024 (0.0024). Synthetic model: logits digest
`5bb1d9ea25f6db5acbe32f945d53dbe15e071f8d8cbbb1fa1dca14397d5b2223` on gcc -O0 and -O2, clang -O3,
with threads, by pass, and from the device kernels in host emulation (`ED=3 sh run_m3.sh`).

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

`log` for the sampler is still to pin.

## L-7 Selection

Top-k: larger value first, then lower index. Comparisons only. Sampling will be integer
arithmetic on a counter-based generator (M2).

## L-8 Refusal

A backend that cannot give the reference bytes on the probe set does not run. A failed driver
call, a missing instruction form, or a digest that differs is a refusal with a message.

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
- Metal is not a law backend: its shading language permits round toward zero and flushed
  subnormals with no query. It can only pass or fail the probe.
- Float tensor cores are outside the law (products there truncate and do not normalize partial
  sums; Fasi, Higham, Mikaitis, Pranesh 2021). Integer tensor cores are exact and allowed for L-5.
