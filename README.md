# Datum

Deterministic inference for Qwen4-35B-A3B. Datum runs the model from its stock GGUF files under a
written arithmetic law, and every tested machine computes the same bits.

On the check prompt and 27 greedy steps, an x86-64 CPU (MSVC 19), an Apple M4 (Apple clang 21 on
macOS, gcc 13.3 on Linux), and an RTX 3090 Ti give one SHA-256 over every logit:
`747fcc60be5c613058e041a35053bc97e88568082be74787f8cfddd6c19282e9`.

[LAW.md](LAW.md) fixes every arithmetic operation. `sh check.sh` checks a machine against the
digests pinned in [DIGESTS](DIGESTS).

**Status: in development. There is no release yet.** Receipts for each tested machine and speed
measurements against stock llama.cpp come with the first release.

## Check it

```
sh check.sh
```

This builds with the local C compiler (gcc or clang), runs the law's 11 kernels and a small
synthetic model, and compares each result with its pinned digest. It takes a few minutes and needs
no Python and no CUDA toolkit. Where an NVIDIA driver is present (Linux or WSL), it also runs the
synthetic model on the GPU from the PTX text in `ptx/`. Each step prints PASS, SKIP, or FAIL.

With the real model:

```
sh check.sh Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf Qwen4-35B-A3B-engram-Q8_0.gguf_file
```

The two files are the stock ones, about 42 GB together. Their SHA-256 values are `model_file` and
`table_file` in DIGESTS, and the check stops on any other file. It then runs the tokenizer, the CPU
pass, and the GPU pass where there is one, and each must give its pinned digest.

## Ask it

```
sh ask.sh MODEL.gguf TABLE.gguf_file "your question"
```

`ask.sh` decodes greedily and takes one question per run. It prints the answer and the
digests of the prompt and answer token IDs. Add `-d` to print the logits digest too.

## The law

- IEEE binary32, rounded to nearest even, with a fused multiply-add only where LAW.md names one.
- Float reductions in 32 stripes, then one fixed tree.
- Products with quantized weights as exact integer sums over signed-byte activations, with one
  scale per 32 values.
- Elementwise functions as fixed instruction sequences, with no math library.
- Ties broken by a fixed rule.
- A refusal with a message, never a result, on a NaN or on a backend that cannot give the
  reference bytes.

`src/df_ref.c` defines the reference bytes. Every other backend (AVX2, NEON, and the GPU) must
produce those bytes or stop.

## Layout

| Path | Contents |
|---|---|
| `src/df_ref.c` | The scalar reference, which defines the bytes |
| `src/df_avx2.c`, `src/df_neon.c` | CPU backends |
| `src/df_fwd.cu`, `ptx/` | GPU kernels, and the PTX text built from them that the GPU runs |
| `src/df_card.c` | GPU host code, which loads the PTX through the driver |
| `src/df_model.c`, `src/df_tok.c` | The forward pass, and text to tokens and back |
| `src/m1.c`, `src/m2.c`, `src/m3.c` | Drivers for the kernels, the CPU pass, and the GPU pass |
| `check.sh`, `ask.sh` | The commands above |
| `DIGESTS` | Every pinned digest |
| `fixtures/` | Weight slices, prompts, and the small synthetic model |

## License

Datum is source-available under PolyForm Noncommercial 1.0.0 ([LICENSE.md](LICENSE.md)). The model
weights and the weight slices under `fixtures/` keep the upstream Apache-2.0 license. Third-party
sources are listed in [THIRD-PARTY.md](THIRD-PARTY.md).
