![Datum. Inference you can verify.](assets/datum.png)

# Datum for Qwen4-35B-A3B

[Quick start](#quick-start) · [Performance](#performance) · [Verification](#bit-exact-verification) · [Arithmetic](LAW.md) · [Receipts](receipts/) · [Apache-2.0](LICENSE)

Datum is an open-source inference runtime for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). It runs the original GGUF files and lets you check a GPU’s output on a CPU.

On our reference prompt, an x86 CPU, an Apple M4 (both NEON CPU and Metal GPU in 24 GB unified memory) and an RTX 3090 Ti agreed bit for bit on all **7,946,240 logits** across 32 positions.

## Quick start

With GCC or Clang on Linux, macOS or WSL, run the local check. It builds Datum, tests 11 kernels and runs a small model included in the repository. No model download, Python installation or CUDA toolkit is required.

```sh
git clone https://github.com/pennyleans/datum-qwen4-35b-a3b datum
cd datum
sh check.sh
```

A successful run ends with `PASS`. Each step reports `PASS`, `SKIP` or `FAIL`. To require a GPU check, run `CARD=1 sh check.sh`.

### Run the full model

Save [UD-IQ4_XS part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) and the [Q8_0 n-gram table](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file) in `models/`. The two files total 42.28 GB. Datum uses the Q8_0 table in place of part 2.

```sh
model=models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
table=models/Qwen4-35B-A3B-engram-Q8_0.gguf_file
MODEL="$model" TABLE="$table" sh verify.sh
```

`verify.sh` checks both file hashes, then runs the tokenizer and the model on the CPU and, when available, the NVIDIA CUDA or Apple Metal GPU. Use `CARD=0` for CPU only or `CARD=1` to require both.

### Ask a question

```sh
sh ask.sh -e off "$model" "$table" "What is the capital of France?"
```

Datum answers one question per run with greedy decoding. Add `-c` to run on the CPU or `-d` to include a digest of the logits. A custom question has its own digest.

## Performance

Datum and stock `llama.cpp` alternated on one NVIDIA GeForce RTX 3090 Ti with the same model files. Each result is the mean of five runs in tokens per second.

| Workload | Datum | llama.cpp |
|:---|---:|---:|
| Prefill · 4,566 tokens | **3,470** | 3,355 |
| Decode · 255 steps | **136.1** | 127.2 |

Both kept all layers on the GPU and the n-gram table in system memory. The [benchmark receipt](receipts/speed-3090ti.json) includes the commands, individual timings and a separate set of runs with a 16-bit KV cache.

## Bit-exact verification

The check starts with `The capital of France is` and takes 27 greedy steps. At each of the 32 positions, Datum feeds all 248,320 next-token scores into a single hash. The expected SHA-256 is the `model_logits` entry in [DIGESTS](DIGESTS).

```text
747fcc60be5c613058e041a35053bc97e88568082be74787f8cfddd6c19282e9
```

[View the CPU and GPU receipts](receipts/). They cover x86-64 with AVX2 on WSL, Apple M4 with NEON on macOS and Linux, Apple M4 with Metal zero-copy unified memory + `mmap` Engram on macOS (24 GB Mac mini), and the RTX 3090 Ti on WSL. The comparison is between Datum runs on these systems. Other runtimes can produce different scores from the same weights.

The published 0.1.0 measurements come from [41728589](https://github.com/pennyleans/datum-qwen4-35b-a3b/commit/41728589c24ecb2b1f1ff06826c6fde3f732e21d76edc297c8b6817ff2198975). Version 0.2.0 adds the Apple Metal 32-lane `simdgroup` backend (`src/df_metal.m`, `src/df_metal.metal`) with zero-copy `MTLStorageModeShared` GGUF mapping and 24 GB unified-memory expert staging; all fixtures and reference digests are unchanged.

## How it works

Changing the order of floating-point additions can change the last bits of a score. Datum computes quantized weight products as exact integer sums, then combines binary32 values in a fixed order. Each reduction uses 32 groups and a single addition tree. The same rounding and tie-breaking rules apply on every backend.

[LAW.md](LAW.md) specifies the arithmetic. [GRAPH.md](GRAPH.md) describes the forward pass. The [scalar C implementation](src/df_ref.c) defines the reference bytes.

| Path | Contents |
|:---|:---|
| [src/df_avx2.c](src/df_avx2.c) · [src/df_neon.c](src/df_neon.c) | x86 and Arm CPU kernels |
| [src/df_fwd.cu](src/df_fwd.cu) · [ptx/](ptx/) | NVIDIA GPU kernels and compiled PTX |
| [src/df_metal.m](src/df_metal.m) · [src/df_metal.metal](src/df_metal.metal) | Apple Metal 32-lane `simdgroup` kernels and zero-copy unified-memory runtime |
| [src/df_model.c](src/df_model.c) · [src/df_tok.c](src/df_tok.c) | Model execution and tokenization |
| [fixtures/](fixtures/) | Reference inputs, weight slices and the small test model |
| [speed.sh](speed.sh) | Paired benchmark against stock llama.cpp |

## License

Copyright 2026 i64 systems. Datum 0.2.0 is licensed under the [Apache License 2.0](LICENSE). The Qwen weights and fixture slices retain their upstream Apache-2.0 license. See [NOTICE](NOTICE) and [third-party licenses](THIRD-PARTY.md).
