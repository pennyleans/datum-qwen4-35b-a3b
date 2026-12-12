# detfloat

Deterministic binary32 inference for Qwen4-35B-A3B on the stock GGUF: the same bytes on every
machine, checked by digest. Law: [LAW.md](LAW.md).

State: milestone M3 met on 2026-12-11. The law kit (M1); a CPU forward pass that gives one logits
digest across compilers, backends and thread counts, checked against stock llama.cpp (M2); a
forward pass with all weights and state on an RTX 3090 Ti (18.4 GiB), whose bytes equal the CPU's
at every layer of every position on the real file (M3). It decodes at 117.6 tok/s (five runs,
116.0 to 118.2) against stock at 125; the bar set for M3 was 113.
Evidence: [LAW.md](LAW.md).

Edition 2 of the law (2026-12-11): products against coded weights are exact integer sums
(LAW.md L-5). In this tree the scalar CPU reference and the card kernels run edition 2 (the card
kernels equal the CPU in emulation; no card run yet) and the synthetic model's digests are re-pinned.
Still at edition 1: the AVX2 and NEON product kernels (the forward pass uses the scalar ones
meanwhile), and every number below that names the real file or the card. `m2 --edition 1` reproduces
the edition 1 digests on a CPU.

## Layout

| Path | What |
|---|---|
| `src/df_ref.c` | Scalar reference. Defines the bytes. |
| `src/df_avx2.c` | AVX2 + FMA backend. |
| `src/df_neon.c` | NEON backend (AArch64). |
| `src/df_dev.h` | Device helpers shared by both kernel files. |
| `src/df_kern.cu` | Device kernels of the M1 kit, the reference again with one warp per output. |
| `ptx/df_kern.ptx` | The device kernels as PTX text (clang 18.1.3, `build_ptx.sh`). The artifact a card runs. |
| `src/df_cuda.c` | Card backend: loads the PTX through the driver library by name. No CUDA toolkit. |
| `src/df_emu.cpp` | The device kernels compiled for the CPU, to test them without a card. |
| `src/m1.c` | Harness: one SHA-256 per kernel. |
| `src/df_gguf.c` | GGUF reader (memory map, several files as one model). |
| `src/df_math.c`, `src/df_trig.c` | Pinned elementwise functions (L-6); `sin` and `cos` correctly rounded. |
| `src/df_model.c` | The forward pass: loader and one step per token. Map: [GRAPH.md](GRAPH.md). |
| `src/m2.c` | Driver: token ids in, one SHA-256 over all logits out. |
| `src/df_tok.c`, `src/df_unitab.h`, `src/tok.c` | Text to token ids and back, from the model file's own vocabulary: the stock rules for this model family, bytes and integers only. `tok MODEL.gguf encode` and `decode`. Sources: [THIRD-PARTY.md](THIRD-PARTY.md). |
| `src/df_fwd.h`, `src/df_fwd.cu` | The forward pass as 20 device kernels; layouts shared with the host. |
| `ptx/df_fwd.ptx` | Those kernels as PTX text, law-checked like `df_kern.ptx`. |
| `ptx/df_fwd80.ptx` | The tensor-core kernels of a prefill pass (`mma.sync` on signed bytes, cards from sm_80 on): the same source built with `-DDF_SM80`. A card loads it beside `df_fwd.ptx`; the bytes it gives are the same. |
| `src/df_card.c` | Card host: weights uploaded once, launches queued, one wait per token. |
| `src/df_fwd_emu.cpp` | The forward kernels compiled for the CPU, warp reductions included. |
| `src/m3.c` | Driver for the card pass; `--check` compares every layer of every position with the CPU pass. |
| `src/m3_probe.c` | Timing probe of the two reduction orders on a card (why L-4 is striped). |
| `tools/make_tiny.py` | Small random model of the architecture, for checks on any machine. |
| `tools/cut_model.py` | The first layers of a real file, as stored or decoded to F32, for the tight comparison with stock. |
| `tools/stock_ref.cpp`, `tools/cmp_logits.py` | Stock llama.cpp as a witness, and the comparison. |
| `tools/check_tok.sh`, `tools/stock_tok.cpp`, `tools/stock_tok.py` | The tokenizer against stock llama.cpp, token for token; the Python form loads a built library and needs no compiler. |
| `tools/gen_tok_cases.py`, `fixtures/tok.cases`, `tools/make_tok_variant.py`, `tools/gen_unitab.py` | The tokenizer's cases (a fixed function of the generator), test vocabularies with dropped merges and changed token types, and the generator of the Unicode class table. |
| `tools/check_math.py`, `tools/check_decode_all.py`, `src/dump_math.c` | Pinned functions against mpmath; every decoder against gguf-py. |
| `src/exp_all.c` | `exp` of a backend against the reference over all 2^32 inputs. |
| `fixtures/` | One expert slice of real weights per format, with GGUF offsets and hashes. |
| `tools/` | Fixture extraction, decoder witness against gguf-py, PTX law check. |

## Run

```
sh run.sh            # every local compiler and mode; one digest per kernel or it fails
sh run_cuda.sh       # the PTX kernels on this machine's NVIDIA card against the reference
sh run_cuda.sh OUT exp   # plus exp over all 2^32 inputs on the card
sh build_ptx.sh      # rebuild both PTX files and check every float instruction carries .rn
sh run_m2.sh         # the forward pass on a synthetic model: every local build, one logits digest
STOCK=<llama.cpp at 60caf033b> STOCK_BUILD=<its build dir> sh run_m2.sh   # plus the stock comparison
sh run_m3.sh         # the card forward pass against the CPU pass: in emulation, and on a card if one is here
sh check.sh [MODEL.gguf TABLE.gguf_file]   # one command: kernels, synthetic model, card, real model; writes receipt.json
sh tools/check_tok.sh <llama.cpp at 60caf033b> <its library dir>   # the tokenizer against stock
sh ask.sh MODEL.gguf TABLE.gguf_file "question"   # text in, text out: the card when there is one, else the CPU
```

Build outputs go to a temporary directory, never the repository.

## Reference digests (M1 fixture)

```
act_quant   720716eed1890700ba4d19bd8e9bbddac748a34c80b5cfdda1ab28aed97123a6
iq4xs_exact 8ca76ec95564e05f8554a0627f8a494070f5813a52374360a1cebac79b1d58e3
iq4xs_float 8bbf530a18e24de769a4952a2adb3dbf0875681ff3ccfb9402ab876bb9da8580
q4k_exact   032a7c00aa41d3b0d8268108e3ea1f03f786f8709533b3ff5ddd148ea6988816
q4k_float   067f68019e5eebc6af62ddbc564ca2855f0d52d9e15b8440c23967d2f145ed81
bf16_matvec 6c7488cb79e28b411868a2fb49990fde1f1eadc68478814a02433dc02da3ce0d
f32_matvec  7393ac233f543edc58c17a55afeb2cc0ed0fea443c2bcb760ef5f59a5748d9e6
topk        898be1101755803feb651b8992230f6361169800f3f7aed3fe6d8dc0e392423f
softmax     c2cb1084ec880e9abd9f032ee9631bb7134d7030c10da389a9d0d4a62384734c
rmsnorm     afbd5d526e24986e4c223bc21f76e06ef7281508704adf62d884586f5faa01de
exp         bad023fd56d647f8fbf9d132838d1d3cb2308960caadd6da5c6476b0079d56a8
```

## Reference digest (M2 synthetic model)

`tools/make_tiny.py OUT 1` with numpy 2.5.3 writes a file with SHA-256
`490f173617b541821fa5c3cc110d8a1af727f28578035df864d496f3e8fd11da`. On that file and the 300 ids
of `run_m2.sh`:

```
logits digest 775c4437d7e72da1c4a790e4c8607b778194dcbe9f99795b502c49099ab22126
```

Under edition 1 (`m2 --edition 1`), and for the same weights stored as F32 under either edition:
`935dfaa68b0296ee36803bd18bc5ce62237edab777b01bbbc7b2495e9ea8c2a3`.

Feeding the prompt layer by layer (`m2 --prefill`) gives the same digest. Against stock llama.cpp
on the same weights stored as F32: worst relative rms gap 3.8e-6 over 300 positions, same top
token at all 300. Evidence table: [LAW.md](LAW.md).

## Tokenizer (2026-12-10)

`sh tools/check_tok.sh` in the cloud (gcc 13.3, stock llama.cpp 60caf033b built for the CPU): equal to stock on
20,989 texts in four modes (begin and end tokens off or on, control tokens in the text off or on) and on the
bytes of all 151,936 tokens, for five vocabularies: the stock Qwen test vocabulary under the names `qwen4` and
`qwen35`, the same two with every third merge dropped and token types changed, and the stock `qwen35` test
vocabulary. The same outputs under gcc, clang and the address and undefined-behavior sanitizers.

On the real model's vocabulary (development PC, MSVC 19.44; `tools/stock_tok.py` loading the `llama.dll` of the stock
build 13104 that serves this model, commit 60caf033b, vocabulary only): equal on the 20,844 texts of
`fixtures/tok.cases` in the four modes and on the bytes of all 248,320 tokens. Pinned in `DIGESTS` as
`tok_ids` and `tok_bytes`; `check.sh` compares them when the model file is given. `tok encode` gives the
stored ids of both prompts used so far (5 and 4,566 tokens). The file names its pre-tokenizer `qwen4`, has
33 control tokens, no user-defined ones, and asks for no begin or end token.

`ask.sh` builds the prompt the way the model file's chat template lays out one question (the template's
system turn "Reasoning effort is set to high.", the user turn, `<|im_start|>assistant` and `<think>`), runs
greedy (L-7) and stops at `<|im_end|>` or `<|endoftext|>`. The layout is encoded with its control tokens and
the question alone with control tokens off, so typed text cannot become a control token (the rule the
template states for the upstream encoder). For the pinned question the ids equal the template rendered by
jinja2 3.1.6 and tokenized as a flat string (`fixtures/ask.ids`, development PC); the two forms differ only when a
question starts with white space or spells a control token. Not carried: several turns, a caller's system
message, tools, media, sampling other than greedy.

Two places where this tokenizer is stricter than stock, both outside the real vocabulary's use:
special tokens of equal length are tried in id order (stock sorts with an unstable sort, so the order is
whatever the C++ library gives; the real vocabulary's control tokens each open with `<`, close with `>` and
hold neither inside, so no two can overlap in a text and the order cannot matter there), and a vocabulary with a byte-type token is refused (stock fails on it
while loading).

## Real model (development PC and a Mac mini M4, 2026-12-10, edition 1)

Qwen4-35B-A3B UD-IQ4_XS with its n-gram table, the prompt "The capital of France is" (5 tokens,
`fixtures/model.ids`) and 27 greedy steps:

```
logits digest 50d3e29a94223b188bdf8ae9974aea8ae7180421f3de076b61f11c467e9c8c20
```

from the scalar backend and AVX2 with 24 and with 7 threads (MSVC 19.44, Windows), AVX2 under
gcc 13.3 (WSL), and the RTX 3090 Ti (`m3`, equal to the CPU at every layer of all 32 positions).

The same digest and the same 27 generated ids on a Mac mini M4 (24 GiB, the files copied from the PC,
SHA-256 equal on both machines: `model_file` and `table_file` in `DIGESTS`):

| System | Compiler | Backend, threads | Wall time |
|---|---|---|---|
| macOS (Darwin 27.0.0) | Apple clang 21.0.0 -O2, no OpenMP | NEON, 1 | 48.3 s |
| macOS | same | scalar, 1 | 51.4 s |
| Linux arm64 (Ubuntu 24.04 in OrbStack) | gcc 13.3.0 -O2 -fopenmp, static | NEON, 9 | 20.8 s |
| Linux arm64 | same | scalar, 1 | 68.3 s |

The times are not speed figures: the model is paged from disk on that machine.

The first 4 layers of the real file (`tools/cut_model.py`) agree with stock
llama.cpp on an F32 copy to 1.25e-6, same top token at 128 of 128 positions. Speed of this CPU
reference: 1.3 to 1.8 tok/s. Under the chain order in force before L-4 changed the digest was
`733c6f50...0e8931` and the gap 7.7e-6; the generated ids are the same in both orders.

## Stock baseline (M0, development PC, 2026-12-10)

Stock llama.cpp build 13104 (60caf033b), `llama-completion`, RTX 3090 Ti, the UD-IQ4_XS file with
the engram table on CPU, context 16384, q4_0 KV cache, flash attention on, temperature 0, no draft.

| Run | Prompt | Prefill | Decode | Peak VRAM |
|---|---|---|---|---|
| A, B | 4,566 tokens, 256 generated | 2,961 and 3,034 tok/s | 125.5 and 125.4 tok/s | 20.9 GiB |
| C, D | 5 tokens, 512 generated | n/a | 113.9 and 125.0 tok/s | 20.9 GiB |
| F2 | 5 tokens, 32 generated, CPU only (`--device none`) | n/a | 8.1 tok/s | 1.3 GiB |

Identical runs repeat byte for byte (A = B, C = D). Greedy output changes when anything about the
schedule changes: decoding the prompt as 1 + 4 tokens (`llama-cli`, the server's path) instead of
5 at once splits the text at generated token 5; the MTP draft splits it at token 20; CPU against
GPU splits it at token 5 to 10. `-ngl 0` still places one fused top-k mask on the card.
Decode spread between identical runs is about 10 percent. Bars from this: M3 decode at 0.9 of
stock is 113 tok/s.

## Card timings (M1, first cut)

One thread per output row, one launch per call, inputs copied to the card and results copied back
on every call. These measure the harness, not a tuned kernel. Microseconds per call on the 3090 Ti,
WSL driver then Windows driver: iq4xs_exact 364 / 201, iq4xs_float 270 / 223, q4k_exact 320 / 174,
q4k_float 84 / 61, bf16_matvec 274 / 207, f32_matvec 212 / 173.

## CPU timings (M1)

Microseconds per call, fixture size (one expert slice), -O2.

| Kernel | Ryzen 9 5900X AVX2 | Apple M4 NEON | Apple M4 scalar |
|---|---|---|---|
| act_quant | 1.75 | 0.96 | 1.21 |
| iq4xs_exact | 70.77 | 42.89 | 226.70 |
| iq4xs_float | 618.04 | 339.44 | 1008.80 |
| q4k_exact | 71.85 | 34.11 | 45.74 |
| q4k_float | 528.49 | 139.41 | 706.97 |
| bf16_matvec | 47.45 | 30.33 | 194.90 |
| f32_matvec | 218.62 | 31.30 | 387.39 |
| softmax | 0.81 | 0.27 | 0.36 |
| rmsnorm | 0.79 | 0.30 | 0.88 |
| exp | 3.25 | 2.00 | 2.47 |

At this size the card loses to both CPUs on most kernels: its times are launch and copy, not
arithmetic. top-k is too short to time in this harness on any backend.
