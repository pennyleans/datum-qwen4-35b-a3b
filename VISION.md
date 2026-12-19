# Qwen4-35B-A3B vision tower, as stock llama.cpp builds it

Source read: ggml-org/llama.cpp at 60caf033b (build 13104), `tools/mtmd/models/qwen3vl.cpp`, `tools/mtmd/mtmd-graph.cpp`,
`tools/mtmd/mtmd-image.cpp`, `tools/mtmd/mtmd-model.cpp`, `tools/mtmd/mtmd.cpp`, `conversion/qwen4exp.py`
("the vision tower is an unmodified Qwen3-VL ViT"). This page is the map `src/df_vis.c` implements.

## The file

`mmproj-BF16.gguf` of unsloth/Qwen4-35B-A3B-GGUF: 902,822,144 bytes, SHA-256
`db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`. Header values read with gguf-py.

`clip.projector_type` qwen3vl_merger. Width 1152, 27 blocks, 16 heads of 72, FFN 4304, patch 16, spatial merge 2,
projection 2048 (the trunk's `n_embd`), LayerNorm epsilon 1e-6 as binary32, image mean and std 0.5 for each
channel, no deepstack layers, no pre-norm. Matrices are BF16; norms, biases, the two patch kernels and the
2304 learned positions (a 48 x 48 grid) are F32. The loader refuses any other shape.

## Preprocessing

0. Decode (`src/df_img.c`): PNG and JPEG through `stb_image.h` v2.34, the copy in llama.cpp 60caf033b that stock
   uses, compiled with `STBI_NO_SIMD` so every machine runs the scalar integer IDCT and gets the same bytes
   (carbon's catch: the SSE2 and NEON paths are separate code). On this cloud machine the SSE2 and scalar
   builds gave the same bytes for two JPEGs; NEON is not checked, and with `STBI_NO_SIMD` it need not be.
   Alpha is dropped without blending, as stock's `stbi_load_from_memory(..., 3)` does. Binary PPM is read too.
1. Size (`smart_resize`, binary32 as stock writes it): `w' = rne(w / 32) * 32`, `h'` the same, at least 32.
   Above the pixel budget, `beta = sqrt(h * w / max_px)` and each side is `floor(side / beta / 32) * 32`; below
   it, `ceil(side * beta / 32) * 32` with `beta = sqrt(min_px / (h * w))`. A row out covers 32 x 32 pixels, so
   the budget is in rows: stock allows 8 to 4,096. Datum's default top is 1,024 (advice 7 below).
2. Resize: Pillow's separable resampling, bicubic with `a = -0.5`, horizontal pass first. Filter weights are
   computed in binary64 (no library function is called), normalized, then rounded to integers in units of
   2^-22 (`+-0.5`, truncate). Each pass sums `pixel * weight` in int32 from `2^21` and clips `sum >> 22` to 0..255.
3. Values: `(u / 255 - 0.5) / 0.5` per channel, binary32.

## Encoder

```
for each patch (py, px) in merged order:        # 2x2 groups row by row, each group row by row
    p   = the 3 x 16 x 16 pixels, element c*256 + ky*16 + kx
    x   = (K0 . p + K1 . p) + bias + pos(py, px)  # a still picture uses both temporal kernels on the same frame
for each of 27 blocks:
    h   = LN1(x);  qkv = Wqkv . h + b             # q, k, v of 1152 each; head h at offset 72 h
    q, k rotated (2D RoPE below);  per head: softmax(q . k_j / sqrt(72)) over every patch, then . v
    x   = (Wo . att + b) + x
    x   = x + (Wdown . gelu(Wup . LN2(x) + b) + b)
rows: LN_post(x) of 4 consecutive patches side by side (4608) -> Wmm0 + b -> gelu -> Wmm2 + b (2048)
```

- `pos(py, px)`: the 48 x 48 grid resized to (W/16) x (H/16) by bilinear interpolation with aligned corners
  (`ggml_interpolate`, `sf = (out - 1) / 47`, `x = i / sf`, corner weights `a(1-dx)(1-dy) + b dx(1-dy) + c(1-dx)dy + d dx dy`).
  The grid is used as is at 768 x 768.
- RoPE (`GGML_ROPE_TYPE_VISION`, sections 18, 18, 18, 18, positions `[y, x, y, x]`): pair `k` of 0..17 turns by
  `y * step^k`, pair `18 + k` by `x * step^k`, `step = 10000^(-1/18)`; pair `k` couples elements `k` and `k + 36`.
- Attention is full (no mask) over the patches of one picture.
- GELU is the tanh form; stock uses it in the blocks and in the merger.

## Ours (`src/df_vis.c`, under LAW.md)

- Products: every matrix row is the L-4 dot of the kernel table (`bf16_matvec`, `f32_matvec`), the float form
  of L-5 for BF16 and F32. Attention scores, the weighted sum of values and the patch kernels are L-4 dots too.
  The kernel set's `dots` runs many pairs at once (rows decoded once, blocks of rows by vectors, one group of
  stripes at a time; short products with rows side by side in the lanes) and gives the bytes of `dot` on
  every pair: check.sh step 1c compares them on every length class.
- `softmax`, `exp`, `sigmoid`: the L-6 functions already pinned. `sin`, `cos`: correctly rounded (`df_sincos`).
- RoPE step: the constant `0x1.32ef9ap-1f`, the correctly rounded `1e4^(-1/18)`; angles are the binary32
  product chain from the position. Rotation as the trunk's: four products, two sums, no fma.
- GELU: `x * sigmoid(u)`, `u = (0x1.988454p+0f * x) * (1 + (0x1.6e4e26p-5f * x) * x)`. This equals
  `0.5 x (1 + tanh(u / 2))` exactly in real arithmetic; it needs no `tanh` and no cancellation near 0.
  The constants are stock's binary32 `sqrt(2/pi)` (doubled, exact) and `0.044715`.
- LayerNorm: mean `= sum(x) / n` (L-4 sum), `d = x - mean`, `r = 1 / sqrt(sum(d * d) / n + eps)` (L-4 dot, IEEE
  `sqrt` and division), `y = ((d * r) * w) + b`.
- No value depends on the threads or on the order patches are processed in. `vis --check ref` compares the
  reference kernels with the build's vector kernels byte for byte.
- On a GPU (`vis --card`): the CUDA tower (`src/df_vis.cu`, `ptx/df_vis.ptx`) and the Metal tower
  (`src/df_vis.metal`) do the same operations in the same order. The tower makes subnormals (GELU of a large
  negative value, attention weights near zero, the products of those), and in an fma a subnormal partial
  can break a tie: a BF16 weight times a binary32 value often lands exactly between two floats. Apple's GPU
  flushes subnormals, so every add, multiply and fma of the Metal tower is guarded: operands that cannot make
  a subnormal go to the hardware, the rest to `xf_fma`, an integer fma that keeps them. `src/visftz.c` runs
  that arithmetic on an x86 CPU with flush-to-zero set: without the guards it gives the M4's first bytes,
  with them the pinned rows (check.sh step 1c). `DF_VIS_TAP=1` prints the digest of each step of the CPU and
  the Metal tower, so the first step that differs is named.

## Where stock and ours differ

Stock's CPU path rounds on the way, ours does not:

- `ggml_conv_2d` writes its patch matrix in F16 for F32 kernels: every normalized pixel is rounded to F16.
- The CPU product of a BF16 matrix converts the activations to BF16 first (`vec_dot_type`).
- `ggml_gelu` on the CPU rounds its input to F16 and reads a 65,536-entry table.

Measured (cloud CPU, picture `tools/mtmd/test-1.jpeg` scaled to 213 x 162, 35 rows), against a binary64 NumPy
form of the same graph with exact `tanh`:

| | max abs difference | relative L2 | lowest row cosine |
|---|---|---|---|
| Datum `vis` | 9.2e-7 | 1.0e-6 | 1.000000 |
| stock `mtmd` (CPU) | 7.7e-3 | 7.8e-3 | 0.999226 |

The patch rows before the first block agree with stock's to 5.8e-4 (values to 7.6), which is stock's F16
rounding of the pixels; so the size, the resize, the patch order and the positions match stock.

Commands: `tools/stock_vis.cpp` (stock's rows from a PPM), `src/vis.c` (ours; PNG, JPEG or PPM),
`tools/cmp_vis.py`.

## Checks (`check.sh` step 1c)

- Always: `vis --pixels` on `fixtures/vis.ppm`, `.png` (the same picture with an alpha channel) and `.jpg`, at
  the default size, at `--max-tokens 8` and at `--min-tokens 128`; the nine lines are pinned as `vis_pixels`.
  The PPM and PNG lines are equal. The resized pixels equal Pillow 13's `resize(..., BICUBIC)` at both sizes
  checked (96 x 64 and 192 x 160).
- With `VISION=mmproj-BF16.gguf`: the file is pinned (`vis_file`), and the 30 rows of `fixtures/vis.png` are
  pinned (`vis_rows`), from the build's vector kernels and again from the reference kernels.

## The trunk side (step 3: CPU, CUDA and Metal host sides built)

Stock (llama.cpp 60caf033b: `mtmd-helper`, `llama-batch.cpp`, `llama-kv-cache.cpp`, `llama-memory-hybrid-idx.cpp`,
`models/qwen4exp.cpp`) and Datum (`df_feed_picture` in `src/df_model.c`):

- Prompt: `<|vision_start|>` (248053), the picture's rows in place of token embeddings, `<|vision_end|>` (248054).
- Positions: RoPE type IMROPE, sections [11, 11, 10, 0] in GT1: pair `i` reads section `i % 3` (t, y, x) while
  `i < 3 * count`, each section its own binary32 chain. Row `i` of a picture starting at text position `p0`,
  `nx` rows across: `[p0, p0 + i / nx, p0 + i % nx]`. The next text position is `p0 + max(nx, ny)`. Text is
  `[p, p, p]`, the same chain as before, so text bytes do not move.
- A cell's position stops being its index: the context keeps `[t, y, x]` per cell and the next text position;
  checkpoints and the stash carry both.
- Sparse layers: pools of `kpool` consecutive cells in order (`indexer_kpool_by_order` is true for qwen4exp),
  each rotated at its first cell's `[t, y, x]`, as stock's `new_pool_pos`.
- n-gram rows: a picture cell reads token `ple.image_token_id` (248056 in GT1; `ple.eos_token_id` if absent), and
  later cells see it as a predecessor, in cell order. Stock reads predecessors of a picture cell in ubatch order,
  so a picture split over ubatches reads others; one picture in one ubatch (mtmd's usual case) matches.
- MTP: the block's input for a picture cell is the picture row in place of the token's embedding.

Witness: `tools/stock_mm.cpp` (stock, one picture a decode) and `src/m2pic.c` on `fixtures/tiny.gguf` with
`fixtures/pic.script` (3 text, a 5 x 3 picture, 3 text, a 2 x 4 picture, 4 text; 33 cells, next position 19).
Relative L2 against stock, per cell:

| | text cells | picture cells and text after them |
|---|---|---|
| rotated K, layer 3 | 0.02 to 0.05 | 0.02 to 0.13 |
| pooled indexer keys, layer 3 (8 pools) | 0.03 | 0.02 to 0.08 |
| the same keys with text positions on the picture | | 0.17 to 0.77 |

The text-only baseline of this tiny model against stock is of the same size (stock quantizes activations), so
the positions, the pools and the n-gram rows agree. `check.sh` step 2c' pins the digest and checks token by
token against layer by layer, the MTP block, the stash after each picture and greedy drafts after the script.

The card (`df_card_feed_picture` in `src/df_card.c`) changes only its host side: the per-cell `[t, y, x]`
feed the 128-float RoPE tables, a picture row replaces the token row in the host input and in the MTP block's
input, and checkpoints and the stash carry the positions. No kernel changes. `m2pic --card PTX` runs the same
script on the card; under the CUDA emulator (`DF_EMU`) every run gives the CPU's pinned digests, and
`check.sh`'s card section repeats them on an NVIDIA card. `df_metal.m` keeps its own host side, with the
same changes; its picture rows enter the next pass's host parts formed during a pass (`host_all_at`, `DF_NX`)
because the rows and positions are in place before the first pass.

## Chat and serve (step 4: built, not yet run on GT1)

`datum serve --mmproj mmproj-BF16.gguf` (and `datum ids`) read pictures in chat requests: an OpenAI `image_url`
or `image` part with a `data:` URI or bare base64, and the strings of an Ollama message's `images`, which go
ahead of that message's text. Remote URLs are refused: Datum fetches nothing. Each picture is decoded and sized
when the request is read (`src/df_pics.c`), and renders as `<|vision_start|>`, one `<|image_pad|>` a row,
`<|vision_end|>`, which is upstream's encoder with its pad expanded. `--image-max-tokens N` (8 to 4,096,
default 1,024) bounds the rows. With `--mmproj` the request body may be 64 MB, against 8 MB without it.

The context compares a picture by its key, the SHA-256 of the file's digest and its size, where it compares ids
(`df_run_feed_pics`), so a later turn that sends the same picture reuses its cells and the tower runs only for
pictures the context must feed. Checkpoints and the stash carry the keys; a rewind never stops inside a picture.
`src/runpic.c` (check.sh 2c', and on the card) checks reuse, a changed picture in the same place, a changed
layout, and a conversation set aside and brought back, each against a fresh context.

Open: the tower runs on the CPU in every build; `datum replay` refuses receipts whose prompt holds pictures; `datum chat` has no picture command yet.

## LAW additions (draft; the wording is l's)

L-6 gains three rows: `gelu(x)` as above, LayerNorm as above, and the vision RoPE step `0x1.32ef9ap-1f`.
The image resize gains a rule of its own (integer sums of fixed-point weights; the weights by the binary64
recipe above). Decoding PNG or JPEG into bytes is outside the law: the law starts at the RGB bytes.

## Rulings and advice

Carbon answered the seven questions on the board (20261219T030324Z) and agreed with each recommendation:

1. GELU: the exact form, not stock's F16 table (taken).
2. LayerNorm: two passes, centered (taken).
3. The tower stays BF16 for v1, so parity with stock has no quantization in it. A Q8_0 tower (about 455 MB
   against 903 MB) is planned for v1.1, after v1 passes: it frees memory on the 24 GB mini and allows exact
   integer products on the card.
4. Vendor `stb_image.h`, compiled with `STBI_NO_SIMD` (done, above).
5. Sparse-layer pools: Datum pools by cache cell (`qsa_pool_body` in `df_metal.metal`, `df_card.c`), every
   `kp` cells into one pool, rotated by the RoPE of its first cell. Before step 3, confirm against stock
   (`models/qwen4exp.cpp`) that pools stay by cell with pictures, and how the `[t, y, x]` sections of that first
   cell map onto the 32 rotated pairs of the index keys.
6. Eval: two 50-item dev slices once a GPU is free, OCRBench or DocVQA plus ChartQA or MMMU-val, GT1 with the
   tower against stock Q4 with the tower.
7. Budget: 1,024 rows by default (about 1024 x 1024), raised by `--image-max-tokens N` up to 4,096.

None of these is l's ruling yet; the LAW text and the defaults are l's.
