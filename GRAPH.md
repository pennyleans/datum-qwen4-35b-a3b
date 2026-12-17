# Qwen4-35B-A3B forward graph, as stock llama.cpp builds it

Source read: ggml-org/llama.cpp at 60caf033b (build 13104, the stock build this model was served with), `src/models/qwen4exp.cpp`.
This page is the map M2 implements (`src/df_model.c`). Shapes are ggml order (`ne[0]` fastest).
Header values were read from the file with `tools/dump_header.py`.

## Constants for this file (GGUF header)

`n_embd` 2048, 40 trunk layers + 1 MTP layer (`nextn_predict_layers` 1), 4 hyper-connection
streams of low rank 256, 256 experts, 8 used, expert FFN 512, shared expert FFN 512, 16 heads of
256, 2 KV heads, RMS epsilon 1e-6 as binary32, vocab 248,320.
Indexer: 4 heads, key length 128, top-k 2048, compress ratio 4 on the sparse layers.
RoPE: 64 rotated elements, sections [11, 11, 10, 0], `freq_base` 1e7.
Linear layers: state 128, 16 key heads, 32 value heads (inner 4096), conv kernel 4.
PLE: layer 1, n-gram size 3, 8 heads per n-gram (16 heads of 128), conv kernel 4, EOS 248044,
image token 248056; the table is 160,003,584 rows of 128 as Q8_0 in its own 21.8 GB file.
The file lists `attention.recurrent_layers`: false at 3, 7, .., 39 (sparse, QSA) and at 40, so
30 linear layers and 10 sparse. There is no `expert_weights_scale` and no `attention.scale` key.
There is no output norm tensor: the final hyper-connection mixer is the output norm.

## Trunk

```
res_hc = hc copies of tok_embd[token]                       # [n_embd, hc, T]
for il in 0..39:
    if is_ple(il): res_hc = ple(res_hc, il)                 # one layer only, and it is a linear layer
    (cur, inject) = hc_mix(res_hc, hc_attn_*)               # [n_embd, T], [hc, T]
    cur = linear_attn(cur) if is_recr(il) else qsa_attn(cur)
    res_hc = hc_combine(res_hc, cur, inject)
    (cur, inject) = hc_mix(res_hc, hc_ffn_*)
    cur = moe_ffn(cur) + shared_expert(cur)
    res_hc = hc_combine(res_hc, cur, inject)
(cur, _) = hc_mix(res_hc, hc_head_norm, hc_head_down, hc_head_up)   # no inject
logits = output . cur                                       # output may be the tied tok_embd
```

## hc_mix(x, w_norm, w_down, w_up, w_inject | w_down_inject)

1. `xn = rms_norm(x over ne[0] = one stream, eps) * w_norm` (`w_norm` is `[n_embd, hc]`, already
   folded to `1 + w` by the converter); flatten to `[hc * n_embd, T]`.
2. If the merged `w_down_inject` exists: `li = (w_down_inject . xn) * (1/hc)`; the first
   `rows - hc` rows are `lo`, the last `hc` rows are `inject`. Else `lo = (w_down . xn) * (1/hc)`
   and `inject = (w_inject . xn) * (1/hc)`.
3. `gate = w_up . silu(lo)` (`[hc * n_embd, T]`).
4. `mixed = (1/hc) * sum over streams of xn * sigmoid(gate)`. The unfused path sums streams
   `c = 0, 1, ..` left to right, then scales.

## hc_combine(residual, block_out, inject)

`w = 2 * sigmoid(inject)` (`[hc, T]`); `residual[:, s, t] += block_out[:, t] * w[s, t]`.

## QSA layer (sparse attention), `build_layer_attn`

- `Qfull = wq . cur`, `[2 * head * n_head, T]`, per head `[q | gate]`. `q = rms_norm(q) * attn_q_norm`.
- `k = rms_norm(wk . cur per KV head) * attn_k_norm`; `v = wv . cur`. No norm on `v`.
- IMRoPE on `q` and `k` (`rope.dimension_sections`, 4 sections); see RoPE below.
- `kq_scale = 1 / sqrt(head)` unless `attention.scale` is set.
- Selection (`build_qsa_sel`), when the layer's compress ratio `kpool > 0`:
  - `k_raw = index_k_proj . cur` (`[idx_dim, T]`), cached raw per cell.
  - Cells group into blocks of `kpool` in sequence order. Pooled key of a completed block =
    mean of its raw keys (sum of slices `i = 0..kpool-1` left to right, times `1/kpool`), then
    `rms_norm * index_k_norm`, then RoPE at the position of the block's first member.
  - `qi = rope(rms_norm(index_q_proj . cur per indexer head) * index_q_norm)`.
  - `score[pool, t] = sum over indexer heads h = 0, 1, .. of relu(qi_h . pooled) * (1/sqrt(idx_dim))`,
    then `+ mask` (0 on visible pools, -inf elsewhere). See Selection below.
  - Keep the top `min(n_pool, top_k / kpool)` pools (`ggml_top_k`, unordered) plus the incomplete
    tail block (up to `kpool - 1` newest cells). Mask is 0 on kept cells, -inf elsewhere.
    Stock leaves ties unspecified; ours is L-7 (higher score, then lower index).
- Attention over kept cells: standard GQA softmax attention (see Attention below), output
  `[head * n_head, T]`, then `* sigmoid(gate)`, then `wo .`.
- Stock may rotate q, k, v by a Hadamard matrix before a quantized KV cache. Ours keeps an exact
  binary32 cache, so no rotation and no q4_0 cache: a declared difference from stock.

## Linear layer (Gated DeltaNet), `build_layer_attn_linear`

Sizes: `head_k_dim = head_v_dim = ssm.state_size`, `n_k_heads = ssm.group_count`,
`n_v_heads = ssm.time_step_rank`, `d_inner = head_v_dim * n_v_heads`,
`conv_channels = 2 * head_k_dim * n_k_heads + d_inner`.

1. `qkvz = wqkv_z . cur` (merged; first `conv_channels` rows are `qkv`, the last `d_inner` rows `z`),
   or separate `wqkv`, `wqkv_gate`.
2. `ba = ssm_beta_alpha_cat . cur` (first `n_v_heads` rows `beta`, next `n_v_heads` rows `alpha`).
   `beta = sigmoid(beta)`; `gate = softplus(alpha + ssm_dt) * ssm_a`.
3. Causal depthwise conv over `qkv` with kernel `ssm_conv1d` (`[d_conv, conv_channels]`) and
   `d_conv - 1` columns of per-sequence history (`ggml_ssm_conv`), then `silu`.
4. Split into `q` (`[head_k_dim, n_k_heads]`), `k`, `v` (`[head_v_dim, n_v_heads]`).
   `q`, `k` are L2-normalized (`build_gdn_l2_norm`, eps = norm eps; form below).
5. Gated delta rule over the state `[head_v_dim, head_v_dim, n_v_heads]` (form below).
6. `out = rms_norm(out) * ssm_norm * sigmoid(z)` (sigmoid, not the SiLU of Qwen3.5), then `ssm_out .`.

## FFN, `build_layer_ffn`

- Router: `ffn_gate_inp . cur` (F32, 256 rows), softmax gating, top 8 (`build_moe_ffn` with
  `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`, normalize flag true, `expert_weights_scale`): softmax
  over all 256, then top 8, then renormalize. Exact form below.
- Expert: `down . (silu(gate . x) * (up . x))`; gate and up may be one merged `ffn_gate_up_exps`.
- Shared expert: the same FFN with `*_shexp` weights, times `sigmoid(ffn_gate_inp_shexp . cur)`
  (one value per token). `cur = moe_out + shared`.

## PLE (n-gram hash embedding), one layer

- Host hash per token `p`, for `n = 2..ngram_size`:
  `mixed = (t[p] * m[0]) ^ (t[p-1] * m[1]) ^ .. ^ (t[p-n+1] * m[n-1])` in uint64;
  for each of `heads_per_ngram` heads `h`: `row = mixed % vocab[h] + offset[h]`.
  A predecessor that is missing or EOS, and everything before it, reads as EOS. The token's own
  EOS does not cut its window.
- `emb` = the gathered rows, heads slowest, `[head_dim * n_heads, T]` (optionally times a scalar scale).
- `key = grouped_norm(ple_key . emb, ple_norm_key)`, `query = grouped_norm(res_hc, ple_norm_query)`,
  grouped norm = RMS over one stream times a `[n_embd, hc]` weight.
- `s = sum over n_embd of key * query` per stream, times `1/sqrt(n_embd)`;
  `gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))`.
- `gated = (ple_value . emb) broadcast over streams * gate`.
- `conv_out = silu(depthwise causal conv of grouped_norm(gated, ple_norm_conv))`, kernel
  `ple_conv1d` (`conv_kernel` taps), dilation `ngram_size`, history `(kernel - 1) * dilation`
  columns per sequence: `out[c, t] = sum_k w[k, c] * x[c, t - (K - 1 - k) * dil]`.
- `res_hc = res_hc + (gated + conv_out)`.

## MTP block (layer 40), draft only

`h_norm = rms_norm(h over all hc * n_embd) * hnorm`; `e_norm = rms_norm(tok_embd[token]) * enorm`
broadcast over streams; `res_hc = eh_proj . [e_norm ; h_norm]` per stream; then one QSA layer with
its FFN, and its own head mixer (`nextn.hc_head_*`), then the shared `output`. Tensors:
`blk.40.nextn.{eh_proj, enorm, hnorm, hc_head_norm, hc_head_down, hc_head_up}` and the usual QSA layer
tensors under `blk.40`. llama.cpp at `60caf033b`, `src/models/qwen4exp.cpp` (`graph_mtp`).

Index. Cell i of the block's caches holds the pair (the trunk's residual streams after layer 39 at
position i, the token at position i + 1); its output predicts the token at i + 2. The block runs at
index i with RoPE position i, so its caches follow the trunk's positions one behind. Once the block is
on (`df_ctx_mtp`), feeding the token at position q also runs the block at index q - 1 on its true
pair; nothing is read from cells that a later feed has not written yet.

Drafts (`df_generate`). The cycle starts with y0, the trunk's pick at position p - 1, not yet fed,
and h0, the trunk's residual streams at p - 1. Draft d (1 .. D) runs the block at index p + d - 2 on
(h, token), where draft 1 uses (h0, y0) and draft d > 1 uses the block's own residual streams and
draft d - 1. One trunk pass then feeds [y0, draft 1 .. draft D] at p .. p + D, layer by layer
(`df_prefill`'s order), keeping a copy of the recurrent state (Gated DeltaNet state and conv history,
n-gram conv history) after each position. The pass keeps the longest run of drafts the trunk itself
picks (L-7), a of them, emits the trunk's logits at p .. p + a, puts back the copy after p + a, and
starts the next cycle at p + a + 1 with the trunk's pick there. QSA caches need no copy: a cell or a
pool past p + a is written again before any position reads it. Every emitted token is the trunk's
own pick on fed tokens the trunk picked, so the tokens and logits are those of plain steps; drafts
change only the count of trunk passes.

On the card (CUDA and Metal, `df_card_generate`) the cycle is the same, with three choices of schedule. Draft 1
is the block at index p - 1 on its true pair, so it also writes the block's caches there for good, and
after the trunk pass the block runs only at the kept indices p .. p + a - 1 (the CPU pass runs it at
p - 1 again and at every index of the pass). The recurrent state of all layers lies in one region; the
pass's recurrent kernels also write it after each position but the last to a snapshot region, and one
copy puts the kept snapshot back. A recorded CUDA step graph is not used while the block is on. Draft logits
and kept tokens are byte-equal to the CPU pass (`check.sh`, card leg).

## Functions the graph needs beyond M1

`sigmoid`, `silu`, `softplus`, `sqrt`, `sgn`, `relu`, `abs`, clamp, RoPE `sin`/`cos`, softmax,
RMS norm, L2 norm, top-k. All are pinned in LAW.md L-6. RoPE angles depend only on position and
dimension; the step computes them once per position.

## Declared differences from stock (ours is not bit-equal to llama.cpp, by design)

- Exact binary32 KV, indexer and recurrent caches; the stock server here ran q4_0 KV with Hadamard rotation.
- One reduction order (L-4); stock's order depends on backend, batch split and thread count.
- Top-k ties by L-7.
- Products against quantized weights round the activations to 8 bits with one scale per 32 elements
  and sum integers exactly (L-5, edition 2). Stock rounds the same way on a card through
  `quantize_q8_1`, and on the CPU through `vec_dot_type`; its float steps after the integer sums
  are in its own order, so the bytes differ.
- So M2 is judged against stock by closeness (logit error, top-1 agreement against a stock CPU run
  with an F32 cache), and against itself by bytes. The tight comparison is on weights stored as
  F32, where stock keeps float activations too (LAW.md, evidence at M2).

## Op-level facts read so far (ggml CPU backend, `ops.cpp`, `vec.h`, `models.h`, `llama-graph.cpp`)

- `rms_norm(x, eps)` over `ne[0]`: `sum` of `x*x` accumulated left to right in binary64, `mean = sum/n`,
  `scale = 1/sqrtf(mean + eps)`, `y = x * scale` (fused form: `x * scale * w`). Ours: L-4 striped
  binary32 sum of squares, `(x * r) * w`. A declared difference.
- `build_gdn_l2_norm(x, eps)` = `rms_norm(x, eps/n) * (1/sqrt(n))`, `n = ne[0]`.
- `silu(x) = x / (1 + expf(-x))`; `sigmoid(x) = 1 / (1 + expf(-x))`.
- `ssm_conv`: `out[c, t] = sum over i0 = 0..d_conv-1 of s[t + i0, c] * w[i0, c]`, binary32, left to right,
  no fma in the scalar path. `s` is `[d_conv - 1 history + T, channels]`.
- Gated delta rule, per value head `h` (key head `h % n_k_heads`), per token, state `S` (`S_v x S_v`,
  stored as rows `j`):
  1. `S *= expf(g)` (`g` one scalar per head and token: `softplus(alpha + dt) * a`);
  2. `delta[j] = (v[j] - dot(S[j], k)) * beta`;
  3. `S[j] += k * delta[j]`;
  4. `out[j] = dot(S[j], q) * (1/sqrt(S_v))`.
- `top_k`: `std::partial_sort` by value descending, then the first two indices swapped; order is
  declared unimportant and ties are unspecified. Ours: L-7.
- MoE (`build_moe_ffn`, softmax gating, `norm_w` true): `probs = softmax(gate_inp . x)` over all
  256; pick the 8 largest `probs`; `weights = probs[picked] / sum(picked probs)` (plus
  `expert_weights_norm_eps` in the divisor when the file sets it; otherwise the divisor is clamped
  below at 6.103515625e-5). Then `weights *= expert_weights_scale` when that is neither 0 nor 1.
  Expert `e`: `h = silu(gate_e . x) * (up_e . x)` (`ggml_swiglu_split`; merged `gate_up_exps` holds
  the gate rows first, then the up rows), `y_e = (down_e . h) * weight_e`. The 8 outputs are summed
  left to right in the order `ggml_top_k` returned them, which is unspecified in stock. Ours: the 8
  picked experts in L-7 order (higher probability, then lower index), summed left to right.
  The amax rescale before `down` (`llm_arch_mmid_down_bf16`) does not apply to this architecture.

## Attention (`build_attn_mha`)

Per head `h` and query token `t`, over cached cells `c`:
`a[c] = softmax_c((k[c] . q) * kq_scale + mask[c])`, `out = sum_c a[c] * v[c]`. KV head of head `h` is
`h / (n_head / n_head_kv)`. The stock server here ran the flash path (F16 K and V, backend-defined order);
ours: the dot is the L-4 reduction over the head dimension, the softmax is the M1 form (max, pinned
exp, L-4 sum, divide), and the value sum is the L-4 reduction over kept cells in ascending cell order.

## Selection (`llama-memory-hybrid-idx.cpp`, `ggml_top_k_mask`), one sequence appended in order

- Pool `j` holds positions `pos_min + j * kpool .. pos_min + (j + 1) * kpool - 1`. It exists once its
  last member is cached. Its pooled key is rotated at the position of its first member.
- Token at position `p` sees every complete pool whose last member is at or before `p` (its own
  block included when `p` closes it).
- A picked pool with score -inf is dropped, so no pool beyond the visible ones is ever kept.
- Tail: the `(p - pos_min + 1) % kpool` newest cells `p, p - 1, ..`, the token itself included.
- Position rows fed to RoPE are `[t, y, x, z]`. Text tokens carry `[p, p, p, 0]`; a pooled key
  carries `[p0, y(p0), x(p0), p0]` (slot `z` is `p0`, not 0). With this file's sections
  [11, 11, 10, 0] no rotated pair takes the `z` angle, so the difference never reaches a value.
  The loader refuses a file whose fourth section is not 0.

## RoPE (`ggml_rope_multi`, IMROPE for this architecture)

- `theta_scale = powf(freq_base, -2 / n_rot)`. For pair `i = 0, 1, ..`: the four running angles
  start at the four position values and each is multiplied by `theta_scale` after every pair
  (a chain of binary32 products, not a power).
- Pair `i` has `sector = i % (s0 + s1 + s2 + s3)` and takes the `y` angle when `sector % 3 == 1` and
  `sector < 3 * s1`, the `x` angle when `sector % 3 == 2` and `sector < 3 * s2`, the `t` angle when
  `sector % 3 == 0` and `sector < 3 * s0`, else the `z` angle.
- `c = cosf(angle)`, `s = sinf(angle)` (libm, platform-defined). Rotation pairs element `i` with
  element `i + n_rot / 2`: `y0 = x0 * c - x1 * s`, `y1 = x0 * s + x1 * c`. Elements past `n_rot` pass through.
- The indexer's own parameter set (`get_rope_params_indexer`: NEOX, one position) is not what
  `build_qsa_sel` calls; it calls `build_rope`, the same IMRoPE as the main heads.
- Ours: the angle is the same product chain under L-1; `cos` and `sin` are the correctly rounded
  binary32 values of the binary32 angle, computed in integer arithmetic on the host into a table per
  position (L-6: one algorithm, no libm). The rotation is four products and two sums, no fma.

## Remaining elementwise forms in stock

- `softplus(x) = x if x > 20 else log1pf(expf(x))`.
- `swiglu(g, u) = silu(g) * u`.
- Norm with weight (`build_norm`, RMS): `rms_norm(x) * w`.

## Scope notes for M2

- The tokenizer is integer and string work with no float in it. M2 takes token ids as input (ids
  for the test prompts come from a stock run with `--verbose-prompt`); our own tokenizer is M4 work.
- One sequence, one token per step. There is no batch axis, so there is no batch split to change bytes.
- The MTP layer (40) loads when the file set holds it (`blk.40.nextn.eh_proj`); without it a set runs as before.
- Stock attaches the n-gram table file as an extra shard (`--ple FILE`); ours takes it as a second path.
