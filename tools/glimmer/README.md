# Datum · Glimmer text prototype

Run one question at a time using the [Muse Glimmer 1.5 30B INT4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf). Private research build. The single-question CLI starts each question with empty history. For the resident OpenCode server with tools, streaming and hot prompt reuse, see [OpenCode](OPENCODE.md). Neither frontend accepts images. For opt-in speculative decoding on a 24 GB card, see [the DFlash-2 experiment](DRAFT.md).

## Try it

Use Linux or WSL with Python 3.12, a C17 compiler, OpenSSL 3, curl and CUDA. Build from this directory. Set ARCH to 80 for A100, 86 for RTX 3090 Ti or 120 for RTX 5060 Ti. Blackwell needs a toolkit that understands sm_120.

```sh
python3 -m venv build/env
. build/env/bin/activate
python -m pip install -r chat/requirements.txt
MODEL="$HOME/glimmer-int4"
python fetch.py "$MODEL"
ARCH=86 ./build.sh
python ask.py --model "$MODEL" --verify
python ask.py --model "$MODEL" --tokens 2048
```

The pinned download is about 14.4 GB. It includes three text shards, text assets, model terms and configuration. The runtime checks shard digests on load. The text frontend checks its assets before rendering. No network is needed after setup. Type one question per line. Use `/quit` to free the GPU. To send a longer prompt, pass it as one quoted argument. Use `--ctx 131072` for a long session. Leave room for the requested generation budget.

`--verify` compares the prompt and all 154 generated IDs through the first stop to a fixed sample. It checks one path. It cannot establish general model quality. The raw ID driver emits all model channels. Use `ask.py` to show only a complete final message addressed to the user. Never run generated code on the host without review.

## What do we keep?

* We preserve Meta's packed four-bit codes, adjacent half-precision scales and fractional offsets. See [Meta's recipe](https://dev.meta.ai/docs/muse-glimmer/quantization), [the pins](pins.json) and [the sample comparison with GGUF](inspect/README.md).
* All 52 layers use dynamic signed eight-bit activation codes. A group of 256 contributes the integer dot product plus the sum of activation codes times the offset, multiplied by the weight scale. Groups are combined in a fixed order before applying the activation scale. Multi-row CUDA prefill uses integer tensor cores where supported. Decode uses packed byte products. The CPU implementation has its own scalar and AVX2 paths.
* The 39 local layers keep BF16 keys and values in rings with room for the current tile. The 13 global layers retain the full sequence in groups of 32 four-bit values. At prefill we reuse each ring key across 16 heads. For long global layers we transpose one layer of values into eight chronological stripes, keeping the original sums in order. The score tile covers 32, 16 or 8 queries depending on batch, context and free memory. At 128K the 32-query path needs 532 MiB for scores and stripes combined, up 404 MiB from the original 8-query path. The 8-query fallback skips transposition. The context budget is shared between input and decoding.
* The arithmetic target here is Datum's grouped A8 implementation. The diagnostic flag `--arithmetic bf16` rounds individual reconstructed INT4 weights to BF16 and uses a different reduction. It still uses A8 activations and the hybrid cache. The independent full-precision reference requires Meta's separate [BF16 weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa). A four-layer comparison to NumPy can look close while a later rounding boundary changes the final choice. Keep full-depth checks.

## Reproduce the checks

```sh
python layout_test.py
python chat/test_chat.py "$MODEL"
python test_verify_panel.py
./cpu/build.sh check
./cpu/build.sh
python ask.py --model "$MODEL" --runtime cpu/build/glimmer_cpu --verify
ARCH=86 ./build.sh tensor_test
build/tensor_test --cpu
```

The independent NumPy tests are in `oracle`. For a full short trace, use new output directories and feed the same token IDs to both executables.

```sh
printf '200000 42 998\n' > three.ids
for pair in 'cpu/build/glimmer_cpu host' 'build/glimmer card'
do
  set -- $pair
  "$1" --model "$MODEL" --ctx 8 --tokens 1 --batch 3 --trace "$2" --all-logits \
     <three.ids >"$2.ids" 2>"$2.log"
done
python parity.py host card three.ids
```

To collect the fixed context probes, create the same input file on each machine.

```sh
mkdir -p panel
python chat/chat.py --model "$MODEL" --reasoning-effort low --ids-only \
    --prompt "$(cat fixtures/bus.txt)" > panel/fixed.ids
for n in 3841 16129 130817
do
  python long_prompt.py "$MODEL" "$n" >> panel/fixed.ids
done
build/glimmer --model "$MODEL" --ctx 131072 --batch 64 --tokens 256 --progress --force \
    <panel/fixed.ids >panel/panel.ids 2>panel/panel.log
```

`--force` continues after a stop solely to fix the timing workload. The last prompt contains 130,817 IDs. Its first choice comes from prefill, followed by 255 decode steps for 131,072 occupied positions. Score only through the first stop. Prefill includes the first choice and a digest of the final prompt logits. Both phase rates exclude model loading. Compare the full forced sequences separately.

For the private paired audit, put the GPU files in `5060/` and `3090/` under one evidence directory alongside `fixed.ids`. Include the natural-stop bus runs as `cpu-bus.ids`, `cpu-bus.log`, `smoke.ids` and `smoke.log` from x86 and the A100. Run `python verify_panel.py PATH --model "$MODEL"`. It checks row hashes and derives an affine expression for each returned function without executing it. A syntactically valid program outside this narrow proof subset needs independent review.

## Can prefill run faster without changing the answer?

The wide feed-forward projections stage 64 tokens and 32 channels in shared memory. We move the next 256-input group while processing the current group. Each integer dot, offset correction and group subtotal keeps its original order. Partial tiles use the earlier kernels. The decode path still uses direct packed products.

Run the following on a dedicated GPU. The last command uses the same fixed ID file as the archive probes.

```sh
for target in read_k_test stripe_test tensor_test sweep
do
  ARCH=86 ./build.sh "$target"
done
build/read_k_test 4
build/stripe_test
build/tensor_test "$MODEL" 8
build/sweep "$MODEL" <panel/fixed.ids
```

The offline sweep tries ten feed-forward projection schedules. Labels give the maximum batch, up/gate tile width and down tile width. Zero means the earlier unstaged kernel. We check every logit at all 177 positions of the bus prompt against a direct feed-forward control. We check the last prompt logits of a 512-token prefix on every timing pass. Each eligible entry runs six times in rotating, reversing order. We check the leading candidate against the saved last-logit digest of the 3,841-token archive prompt. This check only nominates a candidate. It never rewrites production dispatch. Confirm a candidate separately at full depth, with decode and coding tasks.

Compare two runs from the same device and configuration. Give the file stems for the two pairs of .ids and .log files. Differences in any generated ID or any recorded last-prompt logit hash fail the comparison. The first difference index starts at zero.

```sh
python test_compare_prefill.py
python compare_prefill.py panel/fixed.ids before/panel after/panel
```

## Prior work

[QServe](https://arxiv.org/abs/2405.04532) discusses low-bit weights with integer activation products. [Marlin](https://github.com/IST-DASLab/marlin) demonstrates why placement and reuse matter for small batches. [Glimmer Turbo](https://github.com/NevermindNilas/glimmer-turbo) explores Glimmer-specific kernels and drafting. These are design references. Timings here must come from this implementation.

## Save a shared prefix

Build the separate `prefix` driver for a little-endian CUDA host. It consumes one full line of token IDs per request, just like the ordinary driver. For restoration, send the same prefix IDs followed by any new IDs. The driver verifies the old tokens and runs the model only on the new ones. Each line starts from the saved state. Load and transfer time still count toward the user experience.

```sh
ARCH=86 ./build.sh prefix
ARCH=86 ./build.sh prefix_test
build/prefix_test
python test_verify_resume.py
mkdir -m 700 example-prefix
head -1 panel/fixed.ids >example-prefix/request.ids
build/prefix save example-prefix --model "$MODEL" --ctx 4096 --batch 128 --tokens 256 --force \
    <example-prefix/request.ids >example-prefix/save.ids 2>example-prefix/save.log
build/prefix restore example-prefix/*.gkv --model "$MODEL" --ctx 4096 --batch 64 --tokens 256 --force \
    <example-prefix/request.ids >example-prefix/replay.ids 2>example-prefix/replay.log
python verify_resume.py example-prefix/request.ids example-prefix/save \
    example-prefix/request.ids example-prefix/replay
```

The `.gkv` filename is the SHA-256 of the complete file. Preserve that name and compare it against a trusted digest before copying or restoring. The hash detects damage. It does not establish who created the state. Keep snapshots, prompts and logs private. The state is unencrypted and contains model activations.

The first line identifies the edition, attention layout and byte order. The next three lines pin the source shards. A little-endian 32-bit prefix length and the 64 ASCII hex characters of its ID digest follow. Each layer contributes its live cache in chronological order, using up to 2,048 local positions or all global positions. The last 202,048 binary32 values are the logits at the prefix boundary. Restore checks the bounds, content address, edition, shard identities and token prefix, then rebuilds the local ring for the new batch size.

The verification log records the post-cap top-two gap at each step, in logits. Step numbers start at zero. A tie keeps the lower token ID. A small gap points to a decision worth checking and says nothing about whether the answer is correct. The reported minimum in a forced run includes the timing tail. The replay checker also reports the minimum through the first stop. This diagnostic driver has its own timing, including host-side ranking. Use the normal executable for throughput.

## Can we recover after rejecting a proposed token?

After saving the four fixed probes one at a time in the same directory, use their 4K and 128K snapshot paths with the corresponding 256-ID answers. The verifier deliberately substitutes a different ID at the first, middle and last position of successive draft blocks. It compares every accepted or corrected position with the single-step control, including all 202,048 logits. It advances only through the accepted prefix and the corrected token. Subsequent steps overwrite rejected slots. The local ring has enough extra room for one full speculative block.

```sh
ARCH=86 ./build.sh reject_test
build/reject_test "$MODEL" panel/fixed.ids panel/panel.ids "$SNAP4K" "$SNAP128K"
```

This test uses synthetic proposals and a greedy target. It measures neither a draft model's acceptance rate nor speculative decoding throughput.

### How many proposals need to survive?

```sh
ARCH=86 ./build.sh verify_cost
build/verify_cost "$MODEL" panel/fixed.ids panel/panel.ids "$SNAP4K" "$SNAP128K"
```

This microbenchmark uses a known 32-token continuation. It times one through 32 target rows, including host submission and synchronization but excluding draft generation, selection and result transfers. The target computes logits for every row. After warmup, five trials alternate order and compare all logits with the one-token control outside the timer. The ratio to one row is a lower bound on the average useful tokens per call needed to break even with this target path. A real draft and rejection handling add costs. The target-only rate assumes every proposal succeeds.

## Ask something new after a restart

For a single saved low-effort text prompt, keep the original prompt and generated ID files with the snapshot. Use only trusted inputs. This example follows the bus fixture above.

```sh
python followup.py --model "$MODEL" --snapshot example-prefix/*.gkv \
    --prefix example-prefix/request.ids --reply example-prefix/save.ids \
    --ctx 4096 --tokens 256 "How many buses for seven groups?"
```

The saved state ends just before the first answer. Each question reuses the same state and processes the recorded reply through its first turn boundary plus the new question. No forced timing tokens enter the new turn. The caller must supply the original IDs even on a cache hit. This command starts independent branches and prints complete final answers only.

To check a saved image offline against a trusted capture, run `python inspect_prefix.py example-prefix/*.gkv example-prefix/request.ids example-prefix/save`. It streams the cache, checks its digest, model identity and expected layout, then checks the boundary logits, first greedy choice and first score gap. Add `--index 0` to select the first record in a multi-row capture. This check does not rerun the model.
