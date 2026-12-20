# Does Glimmer 1.5 Q4_K preserve the trained INT4 values?

In the first 65,536 weights of layer 0's MLP down projection, all four-bit codes matched. **2,112 BF16 values differed.** This is a counterexample to exact weight equivalence. The sample does not estimate whole-model error, quality, or inference parity.

Run from this folder with Python 3.10+ and its standard library.

```sh
python3 check_int4.py                 # offline scalar example only
python3 check_int4.py --range         # 173,839 bytes over HTTPS, no files saved
python3 check_int4.py --local model-00001-of-00004.safetensors Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

The last two modes verify the tensor directory, sampled byte hashes and exact discrepancy counts. A pass means we reproduced the discrepancy. Any unexpected result exits nonzero. Checks cover sampled ranges only. They do not authenticate entire files.

## Pinned inputs and byte ranges

| File | Revision | Tensor | Start in bytes | Length in bytes |
|---|---|---|---:|---:|
| [INT4 shard 1](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) | a40eef96 | layer 0 down_proj.weight_offset | 42937440 | 512 |
| INT4 shard 1 | a40eef96 | layer 0 down_proj.weight_scale | 43975776 | 512 |
| INT4 shard 1 | a40eef96 | layer 0 down_proj.weight_packed | 1508508768 | 32768 |
| [GGUF text](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) | 916bf4e6 | blk.0.ffn_down.weight | 1723529632 | 36864 |

## First difference

At zero-based flat index 770 (row 0, column 770), both codes are 8. The fourth 256-weight block begins at index 768. Using the [native layout](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/packed_quant_config.json) and [GGML dequantize_row_q4_K](https://github.com/ggml-org/llama.cpp/blob/9a618ae3ffc12abc4a205b6413cd7935d1c617c1/ggml/src/ggml-quants.c), we get

```text
native   (8 - 7.15625) * 0.0029392242431640625          = 0.0024799704551696777 -> BF16 0x3b23
GGUF     8 * 0.0029392242431640625 - 3 * 0.00701141357421875
                                                         = 0.00247955322265625   -> BF16 0x3b22
```

[Meta describes the one-time offset rounding](https://dev.meta.ai/docs/muse-glimmer/quantization). Comparing packed codes alone misses it. We round both reconstructed values to BF16, ties to even, to test trained weight equality. This is a scalar comparison. Runtime activations, caches and accumulation order are separate checks.
