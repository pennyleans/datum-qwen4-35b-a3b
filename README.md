# Datum

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Qwen4--35B--A3B--Datum-141413?logo=huggingface)](https://huggingface.co/i64systems/Qwen4-35B-A3B-Datum)
[![downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fi64systems%2FQwen4-35B-A3B-Datum&query=%24.downloads&label=downloads&color=141413)](https://huggingface.co/i64systems/Qwen4-35B-A3B-Datum)
[![release](https://img.shields.io/github/v/tag/pennyleans/datum-qwen4-35b-a3b?label=release&color=141413)](https://github.com/pennyleans/datum-qwen4-35b-a3b/tags)
[![logits SHA-256](https://img.shields.io/badge/logits%20SHA--256-747fcc60-D62828)](DIGESTS)
[![tested](https://img.shields.io/badge/tested-x86%20%C2%B7%20Arm%20%C2%B7%20RTX%203090%20Ti-141413)](receipts/)
[![license](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-141413)](LICENSE.md)

Datum is a deterministic and fast inference runtime for Qwen4-35B-A3B. It runs the stock GGUF files unchanged under the written arithmetic rules in [LAW.md](LAW.md): quantized weight products execute as exact integer sums over signed-byte activations, binary32 sums reduce across 32 stripes into one fixed tree, and elementwise functions run fixed instruction sequences with no math library. Integer addition produces the same sum in any order, so AVX2, NEON, `dp4a`, and the GPU's integer tensor cores compute identical weight products.

On the check prompt (`The capital of France is`) and 27 greedy steps, an x86-64 CPU (MSVC 19), an Apple M4 (Apple clang 21 on macOS, gcc 13.3 on Linux), and an RTX 3090 Ti produce one SHA-256 digest over every logit: `747fcc60be5c613058e041a35053bc97e88568082be74787f8cfddd6c19282e9`.

The model files and same-session prefill and decode measurements against stock `llama.cpp` on the RTX 3090 Ti are on the Hugging Face Hub at [i64systems/Qwen4-35B-A3B-Datum](https://huggingface.co/i64systems/Qwen4-35B-A3B-Datum). [DIGESTS](DIGESTS) pins every expected digest, and `receipts/` holds one receipt from each tested machine and from the RTX 3090 Ti speed run against stock `llama.cpp`.

## Verify it

```
sh verify.sh
```

`verify.sh` fetches the two stock model files from the Hub (about 42 GB together; a stopped download resumes) and runs `check.sh` on them. If copies already sit on disk, point `verify.sh` at them:

```
MODEL=... TABLE=... sh verify.sh
```

To check the local build and arithmetic rules without downloading the model files, run `check.sh` with no arguments:

```
sh check.sh
```

This builds the runtime with the local C compiler (`gcc` or `clang`), runs the 11 kernels from [LAW.md](LAW.md) and a small synthetic model, and checks every result against [DIGESTS](DIGESTS). It finishes in under a minute and needs no Python and no CUDA toolkit. Where an NVIDIA driver is present on Linux or WSL, it also runs the synthetic model on the GPU from the committed PTX text in `ptx/`. Each step prints `PASS`, `SKIP`, or `FAIL`.

`check.sh` also takes the two model files directly:

```
sh check.sh Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf Qwen4-35B-A3B-engram-Q8_0.gguf_file
```

It checks their SHA-256 values against `model_file` and `table_file` in [DIGESTS](DIGESTS) first and stops on any other file. It then runs the tokenizer, the CPU pass, and the GPU pass where an NVIDIA driver is present, and each pass must match its pinned digest.

## Ask it

```
sh ask.sh MODEL.gguf TABLE.gguf_file "your question"
```

`ask.sh` decodes greedily and answers one question per run. It prints the answer together with the digests of the prompt and answer token IDs. Add `-d` to print the logits digest too.

## The law

- Binary32 values use IEEE round-to-nearest-even arithmetic, and a fused multiply-add appears only where [LAW.md](LAW.md) names one.
- Binary32 reductions add into 32 stripes and combine through one fixed tree.
- Quantized weight products run as exact integer sums over signed-byte activations with one scale per 32 values.
- Elementwise functions run fixed instruction sequences with no math library.
- Ties break by one fixed rule in [LAW.md](LAW.md).
- Datum stops with an error message and returns no result if a NaN appears or if a backend cannot produce the reference bytes.

`src/df_ref.c` defines the reference bytes. The AVX2, NEON, and GPU backends must produce those bytes or stop.

## Layout

| Path | Contents |
|---|---|
| `src/df_ref.c` | Defines the reference bytes in scalar C |
| `src/df_avx2.c`, `src/df_neon.c` | Implements the AVX2 and NEON CPU backends |
| `src/df_fwd.cu`, `ptx/` | Holds the GPU kernel sources and the built PTX text that the GPU executes |
| `src/df_card.c` | Loads `ptx/` through the NVIDIA driver on the host |
| `src/df_model.c`, `src/df_tok.c` | Runs the forward pass and converts text to tokens and back |
| `src/m1.c`, `src/m2.c`, `src/m3.c` | Drives the kernel checks, the CPU pass, and the GPU pass |
| `verify.sh` | Fetches the two model files from the Hub (or uses local copies) and runs `check.sh` |
| `check.sh`, `ask.sh` | Runs the digest checks and single-question greedy decoding |
| `speed.sh` | Runs stock `llama.cpp` and Datum in turn on the same files and writes a speed receipt |
| `DIGESTS` | Lists every pinned SHA-256 digest |
| `receipts/` | Holds one receipt per release run across tested machines and the RTX 3090 Ti speed run |
| `fixtures/` | Holds weight slices, prompts, and the small synthetic model |

## License

Datum is source-available under PolyForm Noncommercial 1.0.0 ([LICENSE.md](LICENSE.md)).

Required Notice: Copyright i64 systems (https://github.com/pennyleans/datum-qwen4-35b-a3b)

The model weights and the weight slices under `fixtures/` keep the upstream Apache-2.0 license. Third-party sources are listed in [THIRD-PARTY.md](THIRD-PARTY.md).
