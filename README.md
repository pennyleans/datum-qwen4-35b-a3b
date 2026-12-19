![Datum. Inference you can verify.](assets/datum.png)

# Datum *GT* · Fast Deterministic Inference for Qwen4-35B-A3B

[Quick start](#quick-start) · [Performance](#performance) · [Quality](#quality) · [Verification](#bit-exact-verification) · [FAQ](#frequently-asked-questions) · [Arithmetic](LAW.md) · [Receipts](receipts/) · [Apache-2.0](LICENSE)

**Fast Deterministic Inference.** Datum runs [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) at **133.4 tok/s on an RTX 3090 Ti** and **14.23 tok/s on a 24 GB M4 Mac mini**, with **SHA-256-verified bit-for-bit reproducibility** across every tested backend: an x86-64 CPU (AVX2), an Apple M4 CPU (NEON), an Apple M4 GPU (Metal) and an NVIDIA RTX 3090 Ti (CUDA). Across 32 reference positions and **7,946,240 output logits**, all four produce the identical SHA-256 digest (`439cbeac`), in plain greedy decoding and with speculative multi-token prediction (`MTP`, `D = 3`) drafts.

- **All 40 layers GPU-resident on a 24 GB Apple M4 Mac mini (`1.88x` faster decode):** On 24 GB unified memory, stock 4-bit `UD-IQ4_XS` keeps 11 expert layers outside GPU memory and stages their active experts from RAM every step (`7.56 tok/s`). **Datum *GT*** ([`Qwen4-35B-A3B-GT1`](https://huggingface.co/i64systems/Qwen4-35B-A3B-GT1)) packs routed experts into balanced-ternary (`PT5`) and Hadamard-rotated (`(1/8) H_64`) blocks, holding all 40 trunk layers in **16.36 GiB** on the M4 GPU with **zero spilled layers** and decoding at **14.23 tok/s** (one timed round each).
- **133.4 tok/s on a single 24 GB RTX 3090 Ti in 4.46 GiB less VRAM:** Holds **16.65 GiB** of VRAM instead of `21.11 GiB` for stock 4-bit `UD-IQ4_XS`, decoding at 98% of the Datum 0.1.0 stock baseline (`133.4` vs `136.1 tok/s`) with `3,131 tok/s` integer Tensor Core prefill (`3,470` in 0.1.0). On unmodified stock `UD-IQ4_XS` files, Datum 0.1.0 **beat stock `llama.cpp`** (`136.1` vs `127.2 tok/s` decode; `3,470` vs `3,355 tok/s` prefill).
- **Matches 4-bit stock on HumanEval+ in 27.25 GB:** Ties stock `UD-IQ4_XS` on **HumanEval+ (`145/164`, 88.4%)**, **beats it on LiveCodeBench (`143/342` vs `139/342`)** and scores `286/378` vs `291/378` on MBPP+ (held-out NLL `+0.0295` nats), from a **27.25 GB** release pair (`-35.5%` vs 42.28 GB stock `UD-IQ4_XS` + `Q8_0`), in C, CUDA and Metal with no Python or `llama.cpp` runtime dependency.

## Quick start

With GCC or Clang on Linux, macOS or WSL, run the local check. It builds Datum, tests 15 kernels, verifies synthetic Edition 2, Edition 3 and MTP models, checks 15 format refusals, and runs the chat server's checks on a synthetic chat model (with Python 3, when present). No model download, Python installation or CUDA toolkit is required.

```sh
git clone https://github.com/pennyleans/datum-qwen4-35b-a3b datum
cd datum
sh check.sh
```

A successful run ends with `PASS`. Each step reports `PASS`, `SKIP` or `FAIL`. To require a GPU check, run `CARD=1 sh check.sh`.

### Run Qwen4-35B-A3B-GT1 (24 GB Apple M4 Mac mini or 24 GB GPU)

`FILES=gt sh verify.sh` downloads [`Qwen4-35B-A3B-GT1.dpf`](https://huggingface.co/i64systems/Qwen4-35B-A3B-GT1) (15.73 GB) and [`Qwen4-35B-A3B-GT1-engram.dpf`](https://huggingface.co/i64systems/Qwen4-35B-A3B-GT1) (11.52 GB) into `models/` (27.25 GB total), checks both SHA-256 hashes and the tokenizer, and verifies the CPU and GPU outputs against `gt_model_logits`.

```sh
FILES=gt sh verify.sh
```

> [!NOTE]
> `Qwen4-35B-A3B-GT1` uses Datum arithmetic law Edition 3 block types (`DF_GT1_XS`, `DF_GT2_XS`, `DF_GT4_E128`) and requires **Datum 0.3.0** or later. Its files use the `.dpf` extension (Datum Packed Format: the GGUF container layout holding the [LAW.md](LAW.md) Edition 3 block types), so tools that expect standard GGUF blocks do not pick them up. Stock `llama.cpp`, Ollama and LM Studio cannot load these files. GPU execution holds 16.36 GiB on Apple Metal and 16.65 GiB on NVIDIA CUDA, tested on a **24 GB** Mac mini and a **24 GB** RTX 3090 Ti. `CARD=0 FILES=gt sh verify.sh` verifies on the CPU only; a 16 GB machine has not been tested.

### Run the stock GGUF files

`sh verify.sh` fetches the stock [UD-IQ4_XS part 1](https://huggingface.co/i64systems/Qwen4-35B-A3B-Datum) (20.52 GB) and [Q8_0 n-gram table](https://huggingface.co/i64systems/Qwen4-35B-A3B-Datum) (21.76 GB) into `models/` (42.28 GB total), or checks existing copies passed through `MODEL` and `TABLE`.

```sh
model=models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
table=models/Qwen4-35B-A3B-engram-Q8_0.gguf_file
MODEL="$model" TABLE="$table" sh verify.sh
```

Use `CARD=0` for CPU only or `CARD=1` to require both CPU and GPU checks.

### Ask a question

```sh
sh ask.sh -e off \
  models/Qwen4-35B-A3B-GT1.dpf \
  models/Qwen4-35B-A3B-GT1-engram.dpf \
  "What is the capital of France?"
```

Datum answers one question per run with greedy decoding. Pass the stock `UD-IQ4_XS` model and `Q8_0` table paths to query the stock files the same way. Add `-c` to run on the CPU or `-d` to print a SHA-256 digest of the logits.

### Chat and a local server (OpenAI and Ollama APIs)

```sh
gt="models/Qwen4-35B-A3B-GT1.dpf models/Qwen4-35B-A3B-GT1-engram.dpf"
sh datum.sh chat $gt     # a conversation in this terminal
sh datum.sh serve $gt    # OpenAI and Ollama APIs on http://127.0.0.1:11434
```

`datum.sh` builds Datum for this machine on first use (CUDA on an NVIDIA GPU, Metal on Apple silicon, the CPU otherwise) and keeps the model loaded between turns. In `chat`, answers stream as they are generated, the reasoning shows dimmed (`--hide-think` or `/think hide` keeps only a count), and each turn reuses the context of the one before. `/help` lists the commands: `/effort`, `/system`, `/temp`, `/retry`, `/save`, `/load` and `/receipt`. In both `chat` and `serve` the reasoning ends at 3,000 tokens (the 3,000th is `</think>`) and the answer follows; `--think-max N` sets another cap and `--think-max 0` removes it.

`serve` answers the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and the Ollama API (`/api/chat`, `/api/generate`, `/api/tags`), so apps and scripts built for either one connect by its address. When Ollama already holds port 11434, add `--port 11435`. The model loads at the first request that needs it and leaves memory, card and host, after 5 minutes with no request, as Ollama's does; the next request loads it again. `--keep-alive S` sets the wait and `--keep-alive 0` keeps it loaded. The server streams, takes tool definitions and returns tool calls, holds answers to a JSON schema (`response_format`, or Ollama's `format`), reuses the longest shared start of each prompt, and sets other conversations aside in host memory so that switching between chats does not process them again. With `--think-max 0` and temperature 0, its answer equals the answer of `ask.sh`, token for token. Every answer carries a receipt: SHA-256 digests of the prompt and answer tokens, with the sampler settings and seed. `--receipts DIR` writes one file per answer, and `sh datum.sh replay RECEIPT.json MODEL TABLE` generates the answer again and reports `MATCH` or `DIFFERS`. `sh datum.sh` alone lists every option.

#### Coding agents: opencode

[opencode](https://opencode.ai) uses `Qwen4-35B-A3B-GT1` through `datum serve` as an OpenAI-compatible provider, with its own tools (read, edit, shell and the rest) as tool calls. Start the server:

```sh
sh datum.sh serve --port 11435 --ctx 32768 $gt
```

Put this `opencode.json` in the project folder, then run `opencode` there:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "datum": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Datum (local)",
      "options": { "baseURL": "http://127.0.0.1:11435/v1" },
      "models": {
        "Qwen4-35B-A3B-GT1": {
          "name": "Qwen4-35B-A3B-GT1",
          "tool_call": true,
          "limit": { "context": 32768, "output": 16384 }
        }
      }
    }
  },
  "model": "datum/Qwen4-35B-A3B-GT1"
}
```

`limit.context` must match `--ctx`. On an RTX 3090 Ti under WSL, opencode 2.4.3 answered a question about a file (read, glob, read: 8 s) and fixed a failing test (read, edit, then `python3 test_calc.py` in the shell: 10 s). Each step after the first reused about 6,800 of 7,000 prompt tokens. At 32,768 positions the server holds 21.4 GB of the card's memory; 65,536 positions did not fit beside the Windows desktop. The default cap of 3,000 reasoning tokens bounds each step of a long agent loop.

## Performance

### Qwen4-35B-A3B-GT1 vs stock UD-IQ4_XS in Datum 0.3.0

`speed_gt.sh` runs Datum 0.3.0 on stock `UD-IQ4_XS` and on `Qwen4-35B-A3B-GT1` in turn with the same 4,566-token prompt, 255 greedy decode steps and shared `GT4_E128` n-gram table, and records the prompt and generation digests of every round (both receipts match the pins in [DIGESTS](DIGESTS)).

| System | Model | Prefill (tok/s) | Decode (tok/s) | GPU memory held | Spilled expert layers |
|:---|:---|---:|---:|---:|---:|
| **24 GB Apple M4 Mac mini** · Metal ([receipt](receipts/speed-gt-m4.json)) | `Qwen4-35B-A3B-GT1` | **19.59** | **14.23** | **16.36 GiB** | **0** |
| 24 GB Apple M4 Mac mini · Metal ([receipt](receipts/speed-gt-m4.json)) | Stock `UD-IQ4_XS` | 15.06 | 7.56 | 16.76 GiB | 11 (staged each step) |
| **RTX 3090 Ti 24 GB** · WSL ([receipt](receipts/speed-gt-3090ti.json)) | `Qwen4-35B-A3B-GT1` | 3,131 (3,040 to 3,182) | 133.4 (128.5 to 135.9) | **16.65 GiB** | n/a |
| RTX 3090 Ti 24 GB · WSL ([receipt](receipts/speed-gt-3090ti.json)) | Stock `UD-IQ4_XS` (paired WSL mount) | 2,615 (1,602 to 3,789) | 128.8 (118.5 to 135.8) | 21.11 GiB | n/a |

On a 24 GB M4 Mac mini, `Qwen4-35B-A3B-GT1` stays completely in unified GPU memory with zero spilled layers, nearly doubling decode throughput over stock `UD-IQ4_XS`, which keeps 11 expert layers outside GPU memory and stages their active experts every step. CUDA holds every layer on the card, so the spill column does not apply there. On the RTX 3090 Ti, the paired WSL run loaded stock's 20.52 GB file across a Windows mount; against the Datum 0.1.0 local-drive stock baseline below (3,470 prefill / 136.1 decode, native Windows, `Q8_0` table), `Qwen4-35B-A3B-GT1` decodes within 2% and prefills about 10% slower while holding 4.46 GiB less VRAM.

### Datum vs stock llama.cpp on stock UD-IQ4_XS

Datum and stock `llama.cpp` alternated on one NVIDIA GeForce RTX 3090 Ti with unmodified `UD-IQ4_XS` part 1 and the `Q8_0` n-gram table ([`receipts/speed-3090ti.json`](receipts/speed-3090ti.json), mean of five runs in tokens per second).

| Workload | Datum | llama.cpp |
|:---|---:|---:|
| Prefill · 4,566 tokens | **3,470** | 3,355 |
| Decode · 255 steps | **136.1** | 127.2 |

## Quality

`Qwen4-35B-A3B-GT1` stores routed expert `gate` and `up` banks as 9-level balanced ternary (`DF_GT2_XS`) in layers 10 to 34 and 3-level balanced ternary (`DF_GT1_XS`) in layers 0 to 9 and 35 to 40, routed `down` banks as `DF_GT2_XS`, and the 160M-row n-gram table as symmetric 4-bit `DF_GT4_E128`, each preceded by an exact `(1/8) H_64` Walsh-Hadamard rotation. Shared experts, attention, Gated DeltaNet, routers and embeddings remain unmodified stock `UD-IQ4_XS` tensors.

| Evaluation ([`receipts/r3/`](receipts/r3/)) | `Qwen4-35B-A3B-GT1` | Stock `UD-IQ4_XS` | Delta |
|:---|---:|---:|---:|
| Held-out NLL · 49,128 positions (nats, lower is better) | 0.9638 | 0.9344 | +0.0295 (SE 0.0029 pos / 0.0048 text) |
| HumanEval+ · `evalplus 0.3.1`, greedy | **145 / 164** (base 151) | 145 / 164 (base 152) | 0 (-1 base) |
| LiveCodeBench · `28fef95e`, greedy | **143 / 342** | 139 / 342 | +4 |
| MBPP+ · `evalplus 0.3.1`, greedy | **286 / 378** (base 330) | 291 / 378 (base 341) | -5 (-11 base) |

Qualifiers: the held-out NLL margin under the +0.035 gate bar is roughly one 24-text standard error; the 24 held-out texts were also scored in Gate G0 when selecting the `GT4_E128` n-gram table; stock LiveCodeBench was re-measured on the same 342 tasks under the same greedy harness (`-e off`).

## Bit-exact verification

The full-model check starts with `The capital of France is` and takes 27 greedy steps. At each of the 32 positions, Datum hashes all 248,320 next-token scores into a single SHA-256 digest (**7,946,240 logits** total), pinned in [DIGESTS](DIGESTS):

```text
gt_model_logits  439cbeac0a3b110079d28bcc643948a52ed5857fc59bf97d1b8a0ebb7af63a44
model_logits     747fcc60be5c613058e041a35053bc97e88568082be74787f8cfddd6c19282e9
```

[View the CPU and GPU receipts](receipts/). They cover x86-64 with AVX2 on WSL, Apple M4 with NEON on macOS and Linux, Apple M4 with Metal zero-copy unified memory on macOS (24 GB Mac mini), and the RTX 3090 Ti on WSL. Other runtimes can produce different scores from the same weights.

Version 0.1.0 measurements come from [41728589](https://github.com/pennyleans/datum-qwen4-35b-a3b/commit/41728589c24ecb2b1f1ff06826c6fde3f732e21d76edc297c8b6817ff2198975). Version 0.2.0 added the Apple Metal 32-lane `simdgroup` backend (`src/df_metal.m`, `src/df_metal.metal`). Version 0.3.0 adds arithmetic law Edition 3 (`DF_GT1_XS`, `DF_GT2_XS`, `DF_GT1_E128`, `DF_GT2_E128`, `DF_GT4_E128`, the `(1/8) H_64` rotation and L-8b refusals), speculative MTP verification, the `tools/quant_gt.py` converter, and `Qwen4-35B-A3B-GT1`, with every Edition 2 result digest unchanged.

## How it works

Changing the order of floating-point additions can change the last bits of a score. Datum computes quantized weight products as exact integer sums, then combines binary32 values in a fixed order. Each reduction uses 32 stripes and a single addition tree. The same rounding and tie-breaking rules apply on every backend.

[LAW.md](LAW.md) specifies the arithmetic (Editions 1 to 3). [GRAPH.md](GRAPH.md) describes the forward pass. The [scalar C implementation](src/df_ref.c) defines the reference bytes.

| Path | Contents |
|:---|:---|
| [src/df_avx2.c](src/df_avx2.c) · [src/df_neon.c](src/df_neon.c) | x86-64 and Arm CPU kernels |
| [src/df_fwd.cu](src/df_fwd.cu) · [ptx/](ptx/) | NVIDIA CUDA kernels (PT5 word decode and integer Tensor Core prefill) and compiled PTX |
| [src/df_metal.m](src/df_metal.m) · [src/df_metal.metal](src/df_metal.metal) | Apple Metal 32-lane `simdgroup` kernels and zero-copy unified-memory runtime |
| [src/df_model.c](src/df_model.c) · [src/df_tok.c](src/df_tok.c) | Model execution (including MTP draft verification) and tokenization |
| [datum.sh](datum.sh) · [src/datum_serve.c](src/datum_serve.c) · [src/df_run.c](src/df_run.c) | Chat and the local server: one context across requests (prefix reuse, checkpoints, conversations set aside), the Qwen4 chat format with tools ([src/df_chat.c](src/df_chat.c)), JSON-schema output ([src/df_grammar.c](src/df_grammar.c)) |
| [tools/quant_gt.py](tools/quant_gt.py) · [src/gtcal.c](src/gtcal.c) | Edition 3 Hadamard + GPTQ + discrete-polish converter and calibration tap driver |
| [fixtures/](fixtures/) | Reference inputs, weight slices and synthetic Edition 2, Edition 3 and MTP test models |
| [speed.sh](speed.sh) · [speed_gt.sh](speed_gt.sh) | Paired benchmarks against stock `llama.cpp` and stock `UD-IQ4_XS` |

## Frequently asked questions

### Which Qwen4-35B-A3B quantization should I use on a 24 GB GPU (RTX 3090 Ti, RTX 3090, RTX 4090)?

In Datum 0.3.0 both fit fully on a 24 GB card; the choice is VRAM headroom against a little speed and quality. On the one card measured, a GeForce RTX 3090 Ti ([`receipts/speed-gt-3090ti.json`](receipts/speed-gt-3090ti.json)), **`Qwen4-35B-A3B-GT1`** ([`i64systems/Qwen4-35B-A3B-GT1`](https://huggingface.co/i64systems/Qwen4-35B-A3B-GT1)) holds **16.65 GiB of VRAM** instead of **21.11 GiB** for stock 4-bit `UD-IQ4_XS`, leaving **4.46 GiB more headroom**, and memory-maps the 11.52 GB `DF_GT4_E128` n-gram table in system RAM. It decodes at **133.4 tokens/s** and prefills at **3,131 tokens/s**, about 2% and 10% under the Datum 0.1.0 stock baseline (136.1 / 3,470 tokens/s). Against stock it ties on **HumanEval+** (`145/164`), scores `143/342` vs `139/342` on **LiveCodeBench** and `286/378` vs `291/378` on **MBPP+**, and adds **+0.0295 nats** of held-out NLL. Choose `Qwen4-35B-A3B-GT1` for the headroom; choose stock `UD-IQ4_XS` ([`i64systems/Qwen4-35B-A3B-Datum`](https://huggingface.co/i64systems/Qwen4-35B-A3B-Datum)) for slightly higher speed and scores, or for stock `llama.cpp`, Ollama or LM Studio. Only the RTX 3090 Ti has been tested.

### Can I run Qwen4-35B-A3B on a 24 GB Apple M4 Mac mini?

Yes, on a **24 GB** M4 Mac mini. With Datum 0.3.0 and **`Qwen4-35B-A3B-GT1`**, all 40 trunk layers hold **16.36 GiB** on the Apple M4 GPU with **zero spilled layers**, while the 11.52 GB `DF_GT4_E128` n-gram table is demand-paged with `mmap`. On the 4,566-token benchmark prompt ([`receipts/speed-gt-m4.json`](receipts/speed-gt-m4.json)), a 24 GB Apple M4 Mac mini prefills at **19.59 tokens/s** and decodes at **14.23 tokens/s** (nearly 2x the 7.56 tokens/s decode speed of stock `UD-IQ4_XS`, which on 24 GB keeps 11 expert layers outside GPU memory and stages their active experts every step).

### Will Qwen4-35B-A3B-GT1 fit on a 16 GB Mac or a 16 GB GPU?

Not in GPU memory. `Qwen4-35B-A3B-GT1` holds **16.36 GiB** on Apple Metal and **16.65 GiB** on NVIDIA CUDA, exceeding the GPU memory of a base 16 GB M4 Mac mini or a 16 GB graphics card (16 GB GPU residency is neither supported nor claimed). Full GPU residency has been tested on a **24 GB** Apple M4 Mac mini and a **24 GB** RTX 3090 Ti. `CARD=0` (`CARD=0 FILES=gt sh verify.sh` or `sh ask.sh -c`) runs on the CPU from memory-mapped files; a 16 GB machine has not been tested.

### Does Qwen4-35B-A3B-GT1 work with llama.cpp, Ollama, or LM Studio?

No. `Qwen4-35B-A3B-GT1` uses private GGUF tensor types (`1001` `DF_GT1_XS`, `1002` `DF_GT2_XS`, `1005` `DF_GT4_E128`) and the `(1/8) H_64` Walsh-Hadamard rotation specified in [`LAW.md`](LAW.md) Edition 3. Stock `llama.cpp`, Ollama and LM Studio cannot decode those blocks. Build and run it with Datum 0.3.0 (`FILES=gt sh verify.sh` or `sh ask.sh`), which compiles from C/Objective-C source in seconds with zero Python or `llama.cpp` runtime dependencies. For standard GGUF loaders, use [`i64systems/Qwen4-35B-A3B-Datum`](https://huggingface.co/i64systems/Qwen4-35B-A3B-Datum). Datum's own server (`sh datum.sh serve`) speaks the OpenAI and Ollama APIs, so apps built for either one can use `Qwen4-35B-A3B-GT1` through it.

### How close is Qwen4-35B-A3B-GT1 to stock 4-bit Qwen4-35B-A3B?

On greedy 0-shot coding evaluations (`-e off`, [`receipts/r3/`](receipts/r3/)), `Qwen4-35B-A3B-GT1` matches stock `UD-IQ4_XS` on **HumanEval+** (`145/164` vs `145/164`; base `151` vs `152`), scores **143/342** vs `139/342` on **LiveCodeBench**, and scores **286/378** vs `291/378` on **MBPP+** (base `330` vs `341`). Across 49,128 held-out positions of public code and technical prose (24 texts not in the calibration set), mean negative log-likelihood increases by **+0.0295 nats** (`0.9638` vs `0.9344`, paired SE `0.0029` by position / `0.0048` by text).

### How do I verify bit-exact reproducible output across GPU and CPU?

Run `FILES=gt sh verify.sh`. Datum hashes all **7,946,240 output logits** (`32 x 248,320`) across the reference prompt and 27 greedy steps. An x86-64 AVX2 CPU, an Apple M4 NEON CPU, an Apple M4 Metal GPU and an NVIDIA RTX 3090 Ti CUDA GPU all produce the identical SHA-256 digest `439cbeac0a3b110079d28bcc643948a52ed5857fc59bf97d1b8a0ebb7af63a44`, with or without speculative MTP drafts (`D = 3`).

## License

Copyright 2026 i64 systems. Datum 0.3.0 is licensed under the [Apache License 2.0](LICENSE). The Qwen weights and fixture slices retain their upstream Apache-2.0 license. See [NOTICE](NOTICE) and [third-party licenses](THIRD-PARTY.md).
