# Can a smaller Datum GT keep its answers?

Private experiment, 20 December 2026. Keep the GT1 preview at `aa84eaf` and its original weights intact. The successor has separate CUDA prefill and decode prototypes. The placement experiments use the original GT1 checkpoint. The [four-pass selector](#what-changed-on-the-three-16-gb-cards) improved paired decode on all three GPUs. It met the prefill target on the 5070 Ti. All three saved 2,106 MiB of sampled VRAM at 64K, left more than 1 GiB free at a filled 96K and completed 128K. The cost is 4.13 GiB of pinned host RAM. The [earlier comparisons](#three-complete-panels-and-one-interrupted-panel) include an unexplained replay failure. This is development evidence. The confirmation set stays sealed.

## What counts

The controls and thresholds are in [targets.json](targets.json). Compare the same cache, prompt, GPU, driver, batch and number of generation steps. At 64K, aim to save 2,048 MiB with no slowdown in either phase. At 96K, aim for at least 1,024 MiB available on the board. At 128K, fill 131,072 positions with 130,817 input tokens and 255 decode steps. Run on a physical 16 GB RTX 4060 Ti, then repeat on the 5060 Ti and 5070 Ti.

Each task counts once. Keep the wins and losses by ID. Require no drop in each subject, no increase in held-out loss in any domain and three correct edits at every length. A second backend must reproduce the new format's generated IDs and final prompt logits. Full per-position logit identity needs a separate runtime conformance check. Keep contest, SWE and performance evidence separate. A passing panel alone cannot qualify a release.

## Rebuild

Use the private checkout with its Git history, Python 3.11+, NumPy, a C17 compiler with OpenMP, curl and access to the pinned public sources. Start in the repository root. `GT1` is the reference GGUF and `TABLE` is its companion n-gram table. The second argument may be the existing 24-row G0 `calib.ids` or a dash to regenerate it. Use a new directory each time.

```sh
t=tools/successor
work=../qualification
sh "$t/prepare.sh" "$GT1" - "$work"
python3 "$t/test_suite.py"
python3 "$t/qualify.py" "$work"
python3 "$t/qualify.py" "$work" --tok "$work/tok" --model "$GT1" \
    --reference "$t/receipts/3090/results" > "$work/pilot.json"
cmp "$work/pilot.json" "$t/receipts/baseline.json"
(cd "$t/receipts/3090" && sha256sum -c results/SHA256SUMS)
```

[PINS](PINS) fixes both the questions and grading keys. The long prompts use source files exported from the reference commit. Documents exclude calibration and G0 files by path and SHA-256. The filter checks file identity. It cannot establish absence from pretraining. The 19 passages cover English prose, French, code and algorithms, with 38,893 scored predictions. Use G0 during development. Open these passages with the confirmation set only after freezing the candidate.

## Paired runs

Rebuild each runtime at its pinned revision with `sh tools/successor/build.sh OUT`. Use matching PTX for INT8 KV. Run the tiny fixture check before loading a full model.

```sh
python3 "$t/smoke.py" "$work" "$PTX8"
python3 "$t/run.py" "$work" "$work/base" "$work/gpu" "$GT1" "$TABLE" cuda "$PTX8" dev
python3 "$t/run.py" "$work" "$work/trial" "$NEW/gpu" "$MODEL" "$TABLE" cuda "$NEW_PTX8" dev
python3 "$t/run.py" "$work" "$work/replay" "$NEW/cpu" "$MODEL" "$TABLE" cpu 8 dev
python3 "$t/qualify.py" "$work" --tok "$work/tok" --model "$GT1" --split dev \
    --reference "$work/base" --candidate "$work/trial" --replay "$work/replay"
```

For confirmation use `confirm` on all four commands with fresh output paths. On a remote inference machine send only the matching prompt files, binaries, weights and run script dependencies. Run the grader locally. Missing rows, changed hashes, misaligned prompts, truncation, leaked state across prompts and an absent replay prevent a pass. Receipts identify inputs and outputs. They assume a trusted runner.

- **Development** has 87 distinct prompts plus one unscored reset. **Confirmation** has 255 plus one reset. Both use the same problem types with distinct prompt hashes. This tests fresh instances of known patterns.
- **Short questions** cover arithmetic, ordering, instruction following, French, Japanese and six kinds of integer expressions. Strict answers retain the requested formatting. A secondary content diagnostic added after the pilot can reveal formatting failures. It cannot repair the score.
- **Long edits** rotate three facts through the 4%, 49% and 89% positions. A stale file appears near 94%. A patch must identify the active build and compute the right function. The judge interprets a bounded arithmetic subset on negative, zero and positive inputs. Three problems recur at 8K, 32K, 64K, 96K and 128K. Report by length. Never count these as 15 independent problems. The largest prompt has 126,976 tokens, 4,096 positions left and a 256-token answer budget.
- **Likelihood** uses the reference continuation and stable log-sum-exp over all vocabulary scores. Report token-weighted loss and uncertainty across documents. Equal top choices alone do not establish equal loss.
- **Other checks** include a six-language function-name exercise derived from [RepoQA](https://github.com/evalplus/repoqa), local A–C exercises adapted from [ABC487](https://atcoder.jp/contests/abc487/tasks) and [ABC488](https://atcoder.jp/contests/abc488/tasks), and six [SWE-bench-Live](https://huggingface.co/datasets/SWE-bench-Live/SWE-bench-Live) public issue descriptions at fixed base commits. These are spot checks. Keep full benchmark scores separate.

Use `run.py ... read` and `grade.py TOK GT1 WORK/read OUT/read.jsonl SCORED.json` for function names. Use `run.py ... december` then `audit.py judge TOK GT1 WORK/december/manifest.json OUT/december.jsonl IMAGE@sha256:DIGEST` on an isolated machine with a preloaded Python image and GNU timeout. The SWE export excludes solutions, hints and tests. Use identical agents, tool limits and fresh base checkouts. Submit patches to an isolated upstream judge. The December results below use a separate WASI judge. The SWE judge is pending.

## Memory and speed

Use an exclusive, single-GPU machine with enough host RAM. Stage the development pack for capacity checks. Each process measures from a fresh state. The first pair warms the machine. Three more alternating pairs determine the median of same-pair speed ratios. File loading is excluded. Run all lengths in one allocation.

```sh
python3 "$t/speed.py" "$work/dev-2" "$work/speed" "$TABLE" \
    --reference "$work/gpu" "$PTX8" "$GT1" --candidate "$NEW/gpu" "$NEW_PTX8" "$MODEL" \
    --batch 64 --long-batch 64
```

Keep failed runs. A lower batch is a separate observation. Memory sampling at 50 ms can miss brief peaks. Check allocator high-water marks before making a peak claim. Forced generation continues through stop tokens for capacity only. It earns no quality points.

## What we observed

On a 24 GB RTX 3090 the GT1 INT8 reference solved one synthetic edit at all five lengths. A separate full 128K run measured 1,392 prefill and 101.3 decode tokens/s, batch 768. That batch reached 17,718 MiB observed use. G0 reproduced 0.964049 nats over 49,128 predictions. See [raw results](receipts/3090/results) and the [pilot summary](receipts/baseline.json).

The first pilot repeated two coding prompts in 72 short trials. Its original inputs survive under `pilot-2` with schema version 1. Nine coding prompts also overlapped across the original development and unused confirmation panels. We replaced that generator before scoring confirmation. The 342 scored prompts in version 2 have distinct hashes. The pilot scored 2/12 on ordering and 0/12 on strict JSON array instructions, although 12/12 contained the correct sequence under the secondary diagnostic. Function-name retrieval scored 4/6.

The [archived smaller build](receipts/humaneval.json) solved 138/164 against GT1's 145/164 on HumanEval+. It gained four and lost eleven. Count a solve only when both base and additional tests pass. Recheck with `compare.py he GT1/score.json SMALL/score.json` beside their matching `he.ids` and `he.tasks` files. This comparison predates the successor.

## Four weights in ten bits

[QuIP#](https://arxiv.org/abs/2402.04396) motivated testing vector quantization. The prototype uses Datum's 64-value transform and a learned 4 KiB table of 1,024 four-byte vectors. One 256-weight block uses a 12-byte header, 64 low bytes and 16 bytes of high pairs. Fit on samples from layers 12 and 18. Compare on 393,216 weights from layers 24 and 30. This first screen used no activations.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 "$t/pack10.py" "$work/bf16" "$work/pack"
clang -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_86 -Isrc \
    -O2 -ffp-contract=off -fno-fast-math -S "$t/project.cu" -o "$work/project.ptx"
python3 tools/check_ptx.py "$work/project.ptx"
g++ -std=c++17 -O3 -ffp-contract=off -march=native -I/usr/local/cuda/include \
    "$t/project.cpp" -L/usr/lib/wsl/lib -lcuda -o "$work/project"
"$work/project" "$work/project.ptx" "$work/pack/codes.i8"
```

The [sample](receipts/pack/scores.json) gave 4.40% mean relative squared error, against 7.17% for five levels at the same size and 2.33% for nine levels at 116 bytes. The shared-table CUDA projection matched its CPU calculation for 327,680 rows and ran faster than the nine-level control in all four median comparisons on a shared RTX 3090 Ti. Synthetic weights and one activation vector test the kernel. End-to-end prefill, decode, model quality and memory remain open.

## What happens if every expert shares the same table?

The [second screen](receipts/balance/balance.json) samples one routed expert at each of ten layers. It covers 1,966,080 weights from 30 projections. Mean relative squared errors are weighted by projection type and GT1's precision mix across 40 trunk layers. Layers 12 and 18 train the table and stay out of the comparison. Layers 24 and 30 appeared in the first screen. This is exploratory.

| Layout | Expert blocks in MiB | Weight error |
| --- | ---: | ---: |
| Stored GT1 with activation calibration | 12,360 | 7.22% |
| GT1 precision mix, direct rounding | 12,360 | 6.17% |
| 8 bits per four weights | 9,120 | 8.86% |
| 9 bits per four weights | 10,080 | 6.24% |
| 10 bits per four weights | 11,040 | 4.40% |
| 10 bits only where GT1 uses nine levels | 10,200 | 8.41% |

The 9-bit choice saves 2,280 MiB in block storage before the 2 KiB table. GT1's 30 three-level projections grow by 20 MiB each and 90 nine-level projections shrink by 32 MiB each. This leaves more precision in the coarsest layers. GT1's calibrated weights minimize output error on activations and can trade higher weight error for better answers. Use the direct rounding row for the closest comparison here. The response test below checks this assumption.

```sh
p="$work/balance"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 "$t/balance.py" "$GT1" "$work/bf16" "$work/extra-bf16" "$p"
python3 "$t/tile.py" "$p/table_tile.h"
clang -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_86 -Isrc -I"$p" \
    -O2 -ffp-contract=off -fno-fast-math -S "$t/paired.cu" -o "$p/paired.ptx"
python3 tools/check_ptx.py "$p/paired.ptx"
g++ -std=c++17 -O3 -ffp-contract=off -march=native -I/usr/local/cuda/include \
    "$t/paired.cpp" -L/usr/lib/wsl/lib -lcuda -o "$p/paired"
for i in 1 2 3 4 5; do
    "$p/paired" "$p/paired.ptx" "$p/book-9.i8" > "$p/timing$i.csv"
done
```

The paired CUDA experiment reuses the trunk's gate and up projection tile. Only the weight reads and block stride change. On a shared RTX 3090 Ti, each format's 32-input integer tensor-core path matched its own single-input path over all 2,097,152 outputs at both thread counts. A separate CPU calculation checked every 256th row on all 32 inputs, or 8,192 values per format. The two controls use the existing three-level and nine-level arithmetic. Their synthetic weights differ from the table's.

| Phase | Threads | Three levels, µs | Nine levels, µs | 9-bit table, µs |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 64 | 241.4 | 503.0 | 403.1 |
| Prefill | 256 | 374.8 | 433.8 | 190.1 |
| Decode | 64 | 58.0 | 112.2 | 59.7 |
| Decode | 256 | 54.8 | 118.6 | 54.6 |

Each entry is the median of five run medians, each with 12 timed samples. Each sample times four prefill or sixteen decode launches. Threads refer to the CUDA block. The prefill input is already packed. This excludes routing, activation packing, down projections, KV traffic and all other model operations. Retain the slower 64-thread result. The 0.2 µs decode difference at 256 threads is too small to call a win.

## SWE spot check files

Each arm uses one settings file `settings.json` with `agent`, `judge`, `max_turns`, `token_limit`, `time_limit_s`, `kv`, `table` and `model`. Pin the agent and judge revisions. Record the two weight-file hashes in `model` and `table`. Use one line per issue in `attempts.jsonl` with `instance_id`, `base_commit` and `model_patch`. Keep unanswered issues as empty patches. Convert the independent judge's completed results into `verdicts.jsonl` with `instance_id`, `model_name_or_path` equal to the model hash, and boolean `resolved`. Retry infrastructure failures separately. Never give judge data to the model.

```sh
python3 "$t/swe.py" "$work/swe.jsonl" "$ARM" > "$ARM/predictions.jsonl"
python3 "$t/swe.py" "$work/swe.jsonl" "$BASE_ARM" --compare "$TRIAL_ARM"
```

The adapter requires all six issues and matching budgets. It packages patches and compares judge decisions. Repository repair and judging run separately.

## What changed on real inputs?

The [development run](receipts/activation/scores.json) used GT1 at `aa84eaf`, a 24 GB RTX 3090 in Alberta, driver 595.112.07 and INT8 KV. Both RTX 3090 hosts agreed on all 24 G0 rows, including each final prompt logit digest, hit count and loss sum. They scored 0.964049 nats per token over 49,128 predictions. No confirmation prompts or multilingual held-out passages were submitted.

| Test | Strict | Expected value found |
| --- | ---: | ---: |
| Arithmetic | 0/12 | 9/12 |
| Ordering | 2/12 | 2/12 |
| JSON arrays | 0/12 | 12/12 |
| French | 11/12 | 11/12 |
| Japanese | 5/12 | 12/12 |
| Code expressions | 12/12 | — |

GT1 passed all three synthetic edits at each of 8K, 32K, 64K, 96K and 128K. The last three inputs used 126,976 tokens apiece. Prefill averaged 1,299 tokens/s across those three at batch 768. These prompts reserve space for answers. See the separate full-window measurement above.

The six [December exercises](receipts/activation/all-cases.json) scored 3/6 on one attempt each, with 42/53 cases correct. Each case gets a fresh WASI instance, a read-only standard library, a 128 MiB linear memory limit and a fuel budget. The interpreter control runs first. The local prompts, limits and cases differ from official AtCoder judging. A solution that misses a single test fails that task.

```sh
r="$t/receipts/activation"
(cd "$r/control" && sha256sum -c SHA256SUMS)
python3 "$t/control.py" "$work" "$work/tok" "$GT1" > "$work/scored.json"
cmp "$work/scored.json" "$r/scores.json"
# Install wasmtime==51.0.0 in the test environment. The judge checks the archive digest.
curl -fLSs --retry 2 -o "$work/python-wasi.zip" \
  https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.14.11/python-3.14.11-wasi_sdk-24.zip
python3 "$t/judge_wasi.py" "$work/tok" "$GT1" "$work/december/manifest.json" \
  "$r/control/december.jsonl" "$work/python-wasi.zip" > "$work/december-scores.json"
cmp "$work/december-scores.json" "$r/all-cases.json"
```

The Alberta run used a single GPU process per batch. The development panel ran with a 131,072-token window and batch 768. G0 ran with 2,048 and 256. The December exercises ran with 4,096 and 256. The [receipt](receipts/activation/control/run.json) records the settings per batch. The questions and raw outputs are pinned separately. The raw results contain generated token IDs.

## Can we replace every routed projection?

**Keep the GT1 reference.** The 2,280 MiB block saving from uniform nine-bit indices costs too much accuracy in this test. We compared the full gate, up and down weights for 20 experts with upstream BF16, 62,914,560 weights in total. We held the routed inputs and scores fixed. The [report](receipts/activation/responses.json) includes every comparison.

| Precision of original gate and up | Experts | GT1 | Direct | Feedback | Refined | Feedback on gate and up only | Feedback on down only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Three levels | 8 | 10.91% | 12.80% | 10.01% | 10.19% | 6.28% | 14.29% |
| Nine levels | 12 | 3.63% | 14.63% | 13.49% | 13.88% | 9.10% | 8.37% |
| All | 20 | 6.54% | 13.90% | 12.10% | 12.40% | 7.97% | 10.74% |

For each expert, divide total squared output error by total BF16 output energy, weighting both by the squared route coefficient. Average those ratios equally across experts. Lower is better. The screen uses NumPy products and a float64 SiLU intermediate. It measures a local response. It cannot predict end-to-end loss, changed routing or answer quality. Feedback follows the conditional error update in [GPTQ](https://arxiv.org/abs/2210.17323) with four-column choices and 8% diagonal damping. The gate/up and down swaps are follow-ups after the uniform screen. Encoding three-level matrices with this table **adds** 80 KiB per expert projection. That limits how broadly we can apply the promising result.

The first four calibration sequences selected experts ranked 1 and 129 by frequency at ten layers. The next sixteen gave 25,822 retained training events. Eight disjoint G0 development sequences gave 7,761 retained events. Reservoirs hold up to 2,048 and 512 appearances per expert respectively. GT1 had a larger calibration set. This sample cannot establish the best achievable accuracy of the representation.

Two exploratory fits differed on three of 60 refined files. Two separate fits with one OpenBLAS worker each, NumPy 2.5.3 on this host, produced byte-identical reports and [all 60 files](receipts/activation/fixed.sha). Fix worker counts for this experiment. Portability of conversion is open. For the refined candidate on 32 inputs per expert, scalar CPU, single-input CUDA and 32-input tensor cores on the RTX 3090 Ti agreed on 327,680 hidden and 1,310,720 final values. Reconstructing GT1's original hidden values on the CPU also matched all 327,680 GPU tap values. See [parity](receipts/activation/parity.json). These checks cover the tested experts only.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p="$work/act"
sh "$t/build_expert.sh" "$p"
# Use the GT1 converter's 256-sequence calibration file and the G0 file from prepare.sh.
{ head -20 "$CALIB"; cut -d' ' -f3- "$work/loss.ids" | head -8; } > "$p/development.ids"
test "$(sha256sum "$p/development.ids" | cut -d' ' -f1)" = 3599c38409814e8d4f11e4c6ede137f82934f8d003fa1768b7ee30c1d099b1c9
mkdir "$p/results"
# Use absolute paths for the 24 GB capture.
(cd "$p/results" && ../capture "$PTX8" "$GT1" "$TABLE" < ../development.ids && \
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv >device.csv && \
    sha256sum *.bin routes.csv device.csv > SHA256SUMS)
"$p/routing" "$PTX8" "$GT1" "$TABLE" < "$p/development.ids" > "$p/picks.dat"
python3 "$t/census.py" "$p/picks.dat" "$p/results" > "$p/census.json"
python3 "$t/responses.py" "$GT1" "$p/results" "$p/bf16" "$p/fit"
python3 "$t/summarize.py" "$p/fit/responses.json" > "$p/summary.json"
python3 "$t/conformance.py" "$GT1" "$p/results" "$p/fit" "$p/expert" "$p/expert.ptx"
python3 -m unittest discover -s "$t" -p 'test_*.py'
```

## How often would a smaller GPU need host RAM?

The [simulation](receipts/activation/census.json) chooses the least-used experts from 40,960 calibration tokens. It replays 5,242,880 picks on 16,384 development tokens. The independent recorder reproduced selection, counts and sampled positions from the activation experiment. A fixed placement leaving 2,048.08 MiB in host RAM touches 1.59% of routes. With per-layer capacity held fixed, a least-recently-used cache could move 1.62 MiB per warm token on average, versus 6.70 MiB with fixed placement. The 95th percentiles were 5.98 and 21.08 MiB. We reset before each sequence and excluded the first 512 tokens per sequence from these averages.

These figures count weight payload only. They assume a backing copy is available, with no cost assigned to lookups, link contention, staging buffers, initialization or host memory. A physical 16 GB test must measure both transfer time and additional allocations. Keep hybrid placement labeled separately from an all-device result.

## What did actual transfers cost?

We tried a hybrid with a smaller host footprint. Frequent experts stay in device memory. A 4,224.64 MiB host bank backs the rest. GPU slots hold recently used experts from that bank. Keep every requested hit until the batch has finished. If all slots are in use, serve remaining misses from a separate buffer shared across layers. The calibration-only [placement](receipts/activation/warm.layout) holds 40 consecutive expert permutations (least to most frequent), 40 counts to remove and 40 counts to back in host memory. All entries are unsigned bytes.

An initial [probe](receipts/activation/probe.json) used the final 128 positions in each text. The observed overflow was only 10.48 MiB. An arbitrary batch could need more. The second layout removes 2,240.92 MiB and reserves 120.98 MiB for the entire largest displaced layer even if every expert is requested. That leaves **2,119.94 MiB of projected block savings** before other allocations and driver overhead. Peak VRAM remains unmeasured.

We replayed the [requests](receipts/activation/warm.dat) from all eight G0 texts on the shared RTX 3090 Ti, driver 616.92. We used 512 warmup tokens per text and timed all remaining 12,288. Each replay reads real GT1 expert bytes. One layer at a time fits in 192 MiB each of pinned host memory and GPU scratch. A CUDA event pair brackets the complete set of transfers per layer. The [timings](receipts/activation/warm.csv) alternate the two methods five times after one verification pass. Each method reproduced every byte of the 3,307 final occupied slots we checked across both batch sizes.

| Batch | Payload per token | Async DMA per token | CUDA copy kernel per token |
| ---: | ---: | ---: | ---: |
| 1 | 1.65 MiB | 71.8 µs | 130.4 µs |
| 128 | 1.48 MiB | 64.2 µs | 112.1 µs |

Each entry is the median across five sums over layers. Requests were known in advance. We skipped empty requests and excluded routing, host waits for newly discovered IDs, inference kernels and startup. No overlap with inference is assumed or measured. These transfer times cannot establish a speed change. Next, put live routing in the loop. Verify that the runner stays within its buffer and preserves logits on a full model. Keep the original candidate qualification rules intact for a new weight format.

```sh
python3 "$t/placement.py" "$p/picks.dat" "$p/results" "$GT1" "$p/warm.dat" > "$p/warm.json"
cmp "$p/warm.json" "$r/warm.json"
cmp "$p/warm.layout" "$r/warm.layout"
clang -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_86 \
    -O2 -ffp-contract=off -fno-fast-math -S "$t/refill.cu" -o "$p/refill.ptx"
g++ -O3 -std=c++17 -Wall -Wextra -I/usr/local/cuda/include "$t/refill.cpp" \
    -L/usr/lib/wsl/lib -lcuda -o "$p/refill"
(cd "$p" && sha256sum -c "$OLDPWD/$r/refill.sha")
"$p/refill" "$p/refill.ptx" "$GT1" < "$p/warm.dat" > "$p/warm.csv"
python3 "$t/transfers.py" "$p/warm.json" "$p/warm.csv"
```

The layout and request schedule are regenerated without an answer key. Only route IDs from calibration determine placement. For the earlier [short probe](receipts/activation/probe.csv), use `--cut 2112 --suffix 128` and a different output name. The transfer experiment uses CPU replay of the slot decisions. Both copy methods receive the same list. The first uses asynchronous host-to-device copies. The second launches one GPU kernel per nonempty layer request to gather bytes from mapped host memory.

## Live CUDA expert placement

The private `DF_EXPERT_TIER` experiment uses the original GT1 GGUF and INT8 cache. Each layer chooses experts as usual. A CUDA block records the first request for each ID across the entire pass. It protects hits and assigns misses to unused slots or the oldest unrequested experts. Extra requests share a scratch buffer across sequential layers. The GPU copies the three original packed projections from mapped, pinned host memory. Only the physical row indices change. A token's eight original IDs, probabilities and accumulation order stay intact. These two launches also run in the captured decode graph. The non-tier build reproduces both original INT8 PTX files byte for byte.

The [small-record stress test](receipts/live/stress.log) compares all 40 placement tables with an independent CPU queue. It requests up to 1,024 positions per pass, including every expert. It covers graph replay, simultaneous requests, eviction and scratch reuse. We check every requested gate, up and down record on every pass. Size is scaled for this test. Full-model results are a separate requirement.

```sh
t=tools/successor
live="$work/live"
sh "$t/build_live.sh" "$live"
g++ -std=c++17 -O3 -Wall -Wextra -Isrc -I"$live" -I/usr/local/cuda/include \
    "$t/live_test.cpp" -L/usr/lib/wsl/lib -lcuda -o "$live/live_test"
"$live/live_test" "$live/ptx/df_fwd.ptx"
python3 "$t/live_panel.py" prepare "$work" "$live"
cp "$work/gpu" "$live/base"
mkdir -p "$live/ptx8"
DF_FLAGS=-DDF_KV=8 sh build_ptx.sh "$live/ptx8"
cp "$t/physical.sh" "$live/execute"
# Stage the exact GT1 and selector files locally as base.dpf and table.dpf in $live.
(
  cd "$live"
  mkdir results
  sha256sum base.dpf > base.sha
  sha256sum table.dpf > table.sha
  sha256sum base tier ptx8/df_fwd*.ptx ptx/df_fwd*.ptx *.ids base.sha table.sha > manifest
  sha256sum -c manifest > results/manifest.log
  sha256sum -c base.sha table.sha > results/pins.log
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv > results/device.csv
  bash execute > run.log 2>&1
)
python3 "$t/live_panel.py" assess "$work" "$live/results"
```

The physical panel uses the same weights and different binaries. The original paired quantization test still requires new weights. Use a single physical GPU. Leave the frozen keys on the grading machine. The 14-row smoke panel takes ten short prompts, three 8K edits and a reset from the dev set. Four G0 documents test the full vocabulary loss. The two capacity runs use batch 256 and explicitly continue through stop tokens. The matched 64K measurements alternate the base and tier builds four times at batch 128, discarding the first pair for speed. Verify every ID and last prompt logit hash, including the 128K comparison to the earlier 24 GB reference. Record misses and failures as well as successes. This check does not confer a release pass.

### Can we start work while transfers run?

Build with `DF_TIER_PIPE=1 sh "$t/build_live.sh" "$live"`. In a tensor-core prefill pass, a nonblocking CUDA stream waits for the slot table. It copies the new gate and up records before the down records. The default stream works on resident gate groups first, waits for gate and up data, and handles the remaining groups. It waits for down data before using that projection. Each gate group covers whole blocks so all threads agree before the shared table barrier. Decode keeps its single graph. A second binary and both PTX files are required. Mixing versions fails symbol validation.

On the 5070 Ti the [stress run](receipts/live/overlap/stress.log) checked 381,513 records and the partition of every requested expert into resident and freshly fetched groups. Build the test with `-DDF_TIER_PIPE`. The scaled payload check exercises the split copies on one stream. Only the real forward pass exercises the overlap.

The [serial manifest](receipts/live/serial.manifest) uses the original prompts. The [overlap manifest](receipts/live/overlap/manifest) adds three 126,976-token edit prompts. Use `live_panel.py prepare WORK DEST --extra` before that run. The second and third devices use `bash execute 64 1` and `bash execute 64 2`. The first number sets the paired 64K batch and the second selects a 128K edit. Grade with `live_panel.py assess WORK RESULTS --extra --model GT1`. Each device gets one rotation. GT1 must match the same task on the 3090 reference. This is a cross-device check on three problems. It cannot estimate an overall coding success rate.

For an exploratory second schedule on the original 4060 Ti, start in a new directory with the overlap files and use the first run's device.csv, pins.log, control.jsonl and base0.jsonl in results. Run `bash execute 128 follow`. Grade with `live_panel.py assess WORK RESULTS --follow FIRST_RESULTS --model GT1`. It compares against the same control, tests edit 0, then times a single 64K pass. Keep this timing out of the alternating serial pairs.

### Would better slot allocation solve the speed problem?

We tried assigning slots by expected misses instead of frequency alone. The replay resets between documents and includes the first 512 tokens in the state, then excludes them from the average. We fitted the 40 layer capacities on 20 calibration documents only. A dynamic program assigns the same total slots within each contiguous run of equally sized weights. This preserves the physical arenas down to the last byte, including alignment. An unconstrained split across disjoint runs first cost an extra 512 KiB and was rejected.

The [replay](receipts/live/rebalance.json) agrees with the independent Python queue on the original layout at batches 1 and 128. Redistributing slots changed 36 layers. On 12,288 development tokens it reduced traffic from 1.651 to 1.628 MiB per token at batch 1 and 1.476 to 1.452 at batch 128. A 1–2% reduction in transferred bytes offers little relief for the observed speed gap. We kept the original layout in the physical runs.

```sh
g++ -std=c++17 -O3 "$t/traffic.cpp" -o "$live/traffic"
python3 "$t/allocation.py" "$live/traffic" "$p/picks.dat" "$p/results" "$live/rebalance.layout" >"$live/rebalance.json"
cmp "$live/rebalance.json" "$t/receipts/live/rebalance.json"
```

## What fits on a physical 16 GB card?

Same GT1 weights and INT8 KV throughout. This design trades host memory and PCIe traffic for GPU space. It reserves 4,429,856,768 bytes of pinned host memory for expert blocks in addition to other runtime allocations. It runs the actual model. There is no new quantization format in these tests. Device use and minimum free are samples 50 ms apart. They include driver and background use.

At batch 256 all three private runs matched every generated ID and the last prompt logit digest on both windows. The independent 24 GB RTX 3090 comparison covers 128K. The 4060 Ti used sequential transfers. The other two used overlap. These are individual capacity timings with forced continuation. Do not rank GPUs from them.

| Board | Window | Prompt | Decode steps | Prefill tok/s | Decode tok/s | Minimum free MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4060 Ti | 96K | 98,049 | 255 | 698.2 | 60.9 | 1,654 |
| RTX 4060 Ti | 128K | 130,817 | 255 | 657.4 | 58.6 | 1,194 |
| RTX 5060 Ti | 96K | 98,049 | 255 | 749.1 | 72.9 | 1,495 |
| RTX 5060 Ti | 128K | 130,817 | 255 | 700.4 | 69.7 | 1,035 |
| RTX 5070 Ti | 96K | 98,049 | 255 | 1,377.1 | 114.3 | 967 |
| RTX 5070 Ti | 128K | 130,817 | 255 | 1,275.7 | 107.2 | 507 |

The 5070 Ti started with 15,373 MiB free. It missed the 96K target by 57 MiB. In a separate [batch 128 run](receipts/live/5070-slim) it left 1,067 MiB free with identical logits at the last prompt position and identical picks. Prefill fell to 1,136.3 tok/s. Decode ran at 116.4 tok/s.

### Did the answers survive?

On the overlapping schedule each board solved one distinct synthetic 128K edit, with the three facts rotated between files. Each returned 31 picks including the stop token on 126,976 inputs. We checked the build number and evaluated the generated arithmetic on positive, negative and zero inputs. Each answer and final prompt digest matched the reference. The three short panels also matched the 3090 on 14 rows each. The likelihood probes matched on four documents and 8,188 predictions per board. We have kept confirmation sealed. These are development results.

The [first 5070 Ti GT1 control](receipts/live/5070-first) is a failure. Every answer ID matched and all 14 final prompt digests differed. Repeating the same control and reducing the context to 8,192 both yielded exact matches. The cause is unknown. The original 64K control ran out of device memory at batch 64 on this host. See [retry](receipts/live/5070-retry). Do not infer a matched speed win on that card. The [larger batch](receipts/live/5070-room) improved the successor's own 64K prefill from 864.1 at batch 64 to 2,004.8 at batch 768. Neither result supplies the missing GT1 control.

### What did the 4060 Ti give up?

The [serial 64K pairs](receipts/live/4060/report.json) used batch 128. Observed peak fell from 15,876 to 13,768 MiB. Median prefill fell from 784.3 to 595.6 tok/s. Decode fell from 67.6 to 63.9 tok/s. The median paired ratios were 75.94% and 94.55%. All four pairs agreed on picked IDs and final prompt logits. We excluded the first pair from speed.

In one [overlap trial](receipts/live/4060-pipe/report.json) prefill improved to 667.1 at batch 128. A [larger batch](receipts/live/4060-room) of 768 raised it to 1,091.9 while leaving 1,644 MiB free. Decode was 63.2 tok/s. This uses the extra room to change the batch size. It does not satisfy the fixed-batch speed requirement.

### Can the step use fewer launches?

Build with `DF_TIER_STEP=1 sh "$t/build_live.sh" "$live"`. This enables overlap too. The single-token pass uses one block to select slots and fill them. The GT1 down kernel handles eight GT2 products in four pairs with the shared Q8 projection last. The original fold order remains fixed. Under graph replay the [64K step](receipts/live/4060-step) used 832 launches instead of 872. A 4K probe used 792 instead of 832. On 2,048 decode steps the two builds matched every choice. It ran at 75.5 tok/s versus 78.7 for GT1. One 64K run reached 671.6 prefill and 64.7 decode at batch 128. At batch 768 it reached 1,094.2 and 64.0. These single runs do not clear either speed requirement.

For the scale test, prepare `generation.ids` with `python3 "$t/hardware.py" "$work" --generation "$live/generation.ids"`. Use a fresh staging directory with the step build, original GT1 control and pinned model pair. Place the matching control.jsonl, base0.jsonl, device.csv and pins.log in results. Use `step.sh` with `physical.sh` beside it. Keep the control and candidate timing probes separate from the trace probes. The original [step script](receipts/live/step.sh) records how the machine staged those same commands.

For full vocabulary parity, `sh "$t/build_trace.sh" "$live"` makes separate validation binaries. The only code that reads and hashes every decode vector lives in the private probe under `DF_LIVE_TRACE`. Generate trace.sha over trace-base, trace-tier, ptx8/df_fwd*.ptx, ptx/df_fwd*.ptx and sanity.ids in that order. Run `check_trace.sh` from the staging directory. For the CPU check create short.ids with `replay_live.py WORK --short OUT`, then use the CPU probe with six threads, INT8, a 16,384-token window, batch 128, stops 248046 and 248044, and loss mode 0. Its last prompt repeats the first.

### Same weights in a different runtime

To compare placement builds instead of quantizers, use the ordinary paired commands above and pass `--placement serial`, `--placement overlap` or `--placement step` to `qualify.py`. Use an unmodified CUDA control, the corresponding pinned CUDA candidate and the original GT1 model in all three arms. The grader verifies the executable and both PTX hashes for both CUDA runs and the same batch size. In addition to the ordinary quality checks it requires exact GT1 output IDs, final prompt logits, hit counts and loss sums. Omitting independent replay leaves checks open. The default comparison still requires a different checkpoint.

For a same-weight SWE comparison record `placement` as `control` and the chosen schedule, plus `backend`, `batch`, `binary`, `ptx` and `ptx80` in both settings files. Use the exact model label emitted by the packager for each judge result. The label binds that runtime to both model files. Identical checkpoints alone cannot distinguish the attempts. This is support for testing, with no SWE score claimed.

### What does a replay check?

Run `python3 tools/successor/replay_live.py WORK` against the archived [trace](receipts/live/4060-trace) and [CPU](receipts/live/4060-cpu) logs. The [result](receipts/live/replay.json) covers 260 CUDA choices. The first choice comes from prefill for each of 14 requests. Every one of those prompt-end vectors and all 246 subsequent full-vocabulary vectors hashed identically across the control and step builds. The x86-64 CPU matched the ten short prompts and one repeated prompt on every final prompt hash and all 167 choices. This checks a sample. It does not establish all-context or Metal parity.

To repeat the coding panel, stage the overlap binaries and manifest with their inputs as for the physical panel. Add `physical.sh`, `codepanel.sh`, `weights.sha` for base.dpf and table.dpf, then copy the pinned December and read questions as december.ids and read.ids. Put their hashes in code.sha in that order. Run `bash codepanel.sh` on one idle GPU. Keep the judge and answer keys off that host. The 16,384-token window uses batch 768. Preserve SHA256SUMS with the raw results. Run the local judge only inside the pinned WASI runtime.

### Did the 5060 Ti keep its speed?

At 64K and batch 64, the [four pairs](receipts/live/5060/report.json) all agreed on final prompt logits and every generated ID. The first pair warmed up each build. For the other three, the overlapping implementation used 13,720 MiB at peak against GT1's 15,826 MiB. Prefill fell from 481.3 to 456.2 tok/s. Decode fell from 80.6 to 76.6 tok/s. The median paired ratios were 94.34% and 95.01%. The memory saving clears 2 GiB. Both speeds miss their targets.

At [batch 768](receipts/live/5060-room) the same prompt ran at 1,046.6 prefill and 76.1 decode tok/s. That buys prompt throughput. The comparison against GT1 still uses batch 64.

### How fast can it fill 96K with at least 1 GiB free?

All three alternate settings used overlapping transfers and 98,049 prompt tokens plus 255 forced decode steps. Every choice and final prompt logit hash agreed. The measurements use a different batch per card. These single observations test the headroom target. They do not rank GPUs or establish a context recommendation.

| Card and trace | Batch | Prefill tok/s | Decode tok/s | Minimum free MiB |
| --- | ---: | ---: | ---: | ---: |
| [4060 Ti](receipts/live/4060-boost) | 768 | 998.2 | 60.8 | 1,088 |
| [5060 Ti](receipts/live/5060-boost) | 512 | 885.0 | 72.9 | 1,213 |
| [5070 Ti](receipts/live/5070-slim) | 128 | 1,136.3 | 116.4 | 1,067 |

The [physical report](receipts/live/hardware.json) includes both the common batch and these alternatives. Keep the 5070 Ti's failed first control and missing baseline in the report. The check requires the original mismatch to remain visible. To regenerate the reports from the frozen development inputs and archived GPU outputs, start in the repo root.

```sh
t=tools/successor
python3 "$t/hardware.py" "$work" --model "$GT1" >physical.json
cmp physical.json "$t/receipts/live/hardware.json"
python3 "$t/replay_live.py" "$work" >replay.json
cmp replay.json "$t/receipts/live/replay.json"
```

### Where did the decode time go?

`python3 tools/successor/latency.py` rechecks the pairs above. It compares the timing split with wall time to within 25 µs per step and excludes the first pair. In the [timing record](receipts/live/latency.json), each column is the median of the three per-pair differences. Independent medians need not add up.

| GPU | Extra wall time | Host input | Launch queue | Waiting for GPU |
| --- | ---: | ---: | ---: | ---: |
| 4060 Ti | 852.7 µs | 0 µs | 0 µs | 853 µs |
| 5060 Ti | 651.4 µs | 0 µs | 4 µs | 667 µs |

The extra time is concentrated in waiting for the GPU. This timer cannot distinguish a cache miss, an extra launch on the device, or the cost of reading weights indirectly. To separate those costs, use the same routed IDs on a card with enough memory for GT1. Compare a fully resident control with direct indexing, an all-resident identity slot map, the same map with empty planning and refill kernels, and real tiering. Compare token and logit digests before using the timings.

### Did it keep the same mistakes?

The [5060 Ti replay](receipts/live/5060-code/report.json) used the overlap build. The 3090 controls and that build agreed on the final prompt logit hash and every choice in all 13 requests. Six contest exercises, six code searches and one reset produced 1,034 choices and 1,021 graph steps from 114,809 input tokens.

The local WASI judge gave the same failures by case. Three of six programs passed every test. The totals were 42/53 individual cases and 4/6 function names. Both builds missed the Python and C++ searches. These adapted samples check whether moving data changed model behavior. The six SWE issues still need independent patch attempts and isolated judging.

With the pinned WASI environment above, use the recorded coding outputs and the same CPython archive as the reference.

```sh
python3 "$t/code_live.py" "$work" "$GT1" "$WASI_ARCHIVE" >coding.json
cmp coding.json "$t/receipts/live/5060-code/report.json"
```

### How much does looking up a weight cost?

We timed four identical 512-step continuations per process on an RTX 3090. Each program ran twice, first in the order below and then in reverse. Each row reports the median time per token over six requests, excluding the first in each process. All 28,672 decode steps matched the control choices. The prompt-end hashes also matched. This uses a 4,096-token allocation and batch 64. These numbers cannot replace the matched 64K pairs on 16 GB hardware.

| Step path | Median µs/token | Decode tok/s |
| --- | ---: | ---: |
| GT1 | 6,716 | 148.91 |
| All resident, index through a table | 6,847 | 146.05 |
| Add slot planning with no misses | 6,947 | 143.94 |
| Refill from an extra GPU copy | 6,964 | 143.60 |
| Refill from pinned host RAM | 7,099 | 140.87 |
| Combined step and specialized down projection | 6,986 | 143.14 |
| Resolve once, specialize gate and up | 6,874 | 145.47 |

The [paired differences](receipts/live/isolate/report.json) put the cost of indexing through a table at 130 µs and of switching the backing bank from GPU to host at 134 µs. These are differences between programs. The first difference includes any effect of using the combined weight arenas and separate PTX. The extra GPU copy is a diagnostic that exceeds the target footprint. Independent medians need not add up.

The new kernel writes eight physical gate indices and eight down indices into unused request space after planning. Every output row reuses those indices. The two gate widths have separate entry points, with the original order of operations inside each 32-lane reduction. The [trace](receipts/live/isolate/results/audit.log) matched the 4060 Ti control on all 246 full-vocabulary decode hashes. The [stress test](receipts/live/isolate/results/stress.log) checks physical IDs, row data, picks and evictions independently. The experiment is off by default.

To reproduce, build the three private variants into distinct fresh staging directories. Use the pinned base and PTX8 modules from the control build. Set `v` to a new absolute directory. Run these commands from the repository root.

```sh
t=tools/successor
r=$t/receipts/live
DF_TIER_RESOLVE=1 sh "$t/build_live.sh" "$v"
python3 "$t/isolate.py" "$v"
g++ -std=c++17 -O3 -Isrc -I"$v" -I/usr/local/cuda/include -DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE \
    "$t/live_test.cpp" -L/usr/lib/wsl/lib -lcuda -o "$v/live_test"
cp "$r/isolate.manifest" "$v/manifest"
cp "$t/isolate.sh" "$v/execute"
grep '^decode ' "$r/4060-trace/results/base.log" >"$v/trace.ref"
python3 "$t/hardware.py" "$work" --generation "$v/generation.ids"
python3 "$t/compare_isolate.py" "$work" >isolate.json
cmp isolate.json "$r/isolate/report.json"
```

For a fresh GPU replay, stage the serial, step and control executables as serial, step and base, with their modules in serialptx, stepptx and ptx8. Use the same sanity.ids, base.sha and table.sha as the original run. Verify the manifest, base.dpf and table.dpf as in the physical panel. Collect verification output in results/manifest.log and results/pins.log and save device.csv with the same fields. Run `bash execute` and capture the log with the wrapper's final exit status as `finished 0` on success. The comparison script accepts a separate `--folder` containing run.log and results. Derive functions.sh for the smaller follow-ups with `awk '/^\.\/live_test/{exit}1' "$t/isolate.sh" >functions.sh`. The SHA-256 pins cover all measured executables and inputs.

### Did the patch fix the bug?

GT1 and the resolve build wrote [identical patches](receipts/live/swe/report.json) on six pinned public SWE-bench-Live issues. They agreed on all six prompt-end logit hashes and 964 choices across 91,462 input tokens. Every patch applied to the specified commit and every edited file parsed. All six still await the [full repository judge](https://github.com/microsoft/SWE-bench-Live/blob/main/evaluation/README.md).

We ran [five focused checks](receipts/live/swe/smoke.json) after generation. All five reproduced the reported behavior before the edit. These checks are retrospective. The numbers below cannot be used as a benchmark score.

| Project | Check | Both edits |
|---|---|---|
| Pillow 9048 | Open an empty path as bytes and as text | Matched the built-in file error |
| Hypothesis 4532 | Bound a long function key and leave a short one intact | Both comparisons passed |
| Matplotlib 30423 | Form three coordinate arrays from the five reported lines | All 23 points preserved |
| cibuildwheel 2541 | Resolve an empty CIBW_ARCHS without a CLI override | Still returned an empty string |
| fsspec 1897 | Read the protocol through the cache wrapper | Still reported the underlying S3 aliases |
| mypy 19705 | Check newly referenced names statically | Added an unresolved reference to `normalize_type` |

The first two and the two failing behavior checks replay extracted functions under the bounded WASI judge. For cibuildwheel and fsspec we used small stand-ins for configuration sources and an underlying filesystem. For Matplotlib, we recognized two fixed array expressions and independently calculated the coordinates with NumPy. For mypy, Python symbol tables supply a warning only. We did not launch a repository, import an edited file or execute generated code on the host.

For each snapshot, rank 100-line Python excerpts at an 80-line stride with a lexical score, excluding test paths. Select from the first 65 excerpts that fit around the public issue and instructions. Use a single greedy reply with a 1,024-token cap inside 16,384 tokens. The process timeout of 240 seconds covers all six issues per build. Each reply must name a supplied file and a unique, exact replacement span. Keep every issue in the exported predictions, including an empty patch for any failed edit. Never feed judge data back into generation.

```sh
t=tools/successor
r=$t/receipts/live
repo=$work/repo6
python3 "$t/swe_checkout.py" "$work/swe.jsonl" "$repo"
python3 "$t/swe_context.py" "$work" "$GT1" "$repo" "$repo/panel"
python3 "$t/swe_review.py" "$work" "$GT1" "$repo" "$repo/submissions" >review.json
cmp review.json "$r/swe/report.json"
"$work/act/venv/bin/python" "$t/swe_smoke.py" "$work" "$repo" "$work/act/python-wasi.zip" >focused.json
cmp focused.json "$r/swe/smoke.json"
```

The review rechecks the archived GPU outputs. To generate fresh replies, stage `swe_panel.sh` as run.sh beside functions.sh, the control and resolve builds, their PTX, and the panel's issues.ids. Copy [swe.manifest](receipts/live/swe.manifest) as manifest. As for the timing panel, put device.csv and the weight verification log pins.log in ../results. Run `bash run.sh` on the GPU. Separately retain the exact output and log. Keep snapshots, prompts and generated patch files outside the source archive.

### Can we take a lookup out of the hot path?

We tested each change on the same 24 GB RTX 3090, driver 595.99.02, using GT1 and INT8 KV. These runs isolate costs. We still require three measured pairs after warmup on each 16 GB board.

The [combined router](receipts/live/fused/report.json) removed 40 launches per step by planning slots in the block that selects experts. Throughput **fell** from 145.59 to 140.77 tok/s. The two builds made the same decisions through 8,192 timed steps. Keep the operations separate.

In the [prefill experiment](receipts/live/groups/report.json), each group of up to 32 token and expert pairs carries both physical addresses and a refill bit in its existing 32-bit word. The resolve build still looks up addresses during prefill. We ran the three builds in both orders at batch 128 with 65,281 prompt tokens and 255 decode steps. Four shorter requests preceded each fill. Both 64K timings count. Peak memory includes other GPU use and comes from samples every 50 ms.

| Build | Peak MiB | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| GT1 | 16,022 | 1,038.17 | 114.73 |
| Resolve once per step | 13,916 | 997.05 | 112.48 |
| Also pack prefill addresses | 13,916 | 999.47 | 112.30 |

All 30 requests agreed with the 4060 Ti control on prompt-end hashes and picks. Both successors saved 2,106 MiB on this card and used about 4.13 GiB of pinned host RAM. The 0.24% increase in prefill relative to resolving once is too small to call a speed win. The address packing is experimental.

[Separate edge tests](receipts/live/edges.log) matched choices and probabilities bit for bit on 768 sets of logits including ties. The group checks compare the order, addresses, refill flag and padding across 48 inputs up to 1,024 positions, covering 8,391 groups and 102,624 selected rows.

### Can the GPU skip the job table?

The [direct variant](receipts/live/direct/report.json) supplies the weight, input and output pointers as launch arguments. It checks the GT1 row widths and strides at load time. We tested three block sizes in both orders. The new entry points leave the accumulation order intact. At 4K, with batch 64 for the short prompt and 512 decode steps per request, each median includes three warm requests in each direction. We checked all four requests per run for agreement. All 16,384 decisions matched the archived GT1 run.

| Method | Decode tok/s | Median paired change |
| --- | ---: | ---: |
| Resolve eight addresses | 145.42 | Reference |
| Direct, 256 threads | 146.14 | +0.61% |
| Direct, 128 threads | 147.12 | +1.29% |
| Direct, 64 threads | 147.48 | +1.53% |

The timed runs compare every generated ID and final prompt logit digest. A separate trace checks the complete vocabulary at 246 decode positions for the 128-thread version. We selected 64 threads for the combined test. Its separate trace covers that combination only.

The [eight-lane vote](receipts/live/hit/report.json) ranks misses in pick order and publishes the addresses of hits immediately. If all eight hit, the block can return before it reads the other ages. The paired change was −0.16%, 145.61 to 145.50 tok/s. This alone gave no measurable advantage. The GPU and independent slot simulation agreed on 381,513 payload comparisons, including tests that filled the shared overflow area.

The [combined run](receipts/live/combo/report.json) put the eight-lane vote and direct 64-thread kernels against GT1 on the same 24 GB board in both orders. GT1 reached 148.73 tok/s and the candidate reached 147.80. The paired median change was -0.57%. The candidate matched or beat GT1 on 0 of six warm comparisons. All 8,192 timed step choices matched. A separate check matched the full logit vector at all 246 sampled decode positions. This result covers a 4K configuration. The 64K prefill and decode targets on 16 GB remain open.

### Rebuilding these comparisons

Set `parent` to the isolation folder containing the control executable as base, PTX8 modules in ptx8, the resolve executable as tier with its modules in ptx, and live_test. The following commands verify hashes of all binaries, PTX, inputs and scripts. Use a new folder for each run. The separate validation binary is built with `DF_LIVE_TRACE`. The timed binaries contain no such instrumentation.

```sh
t=tools/successor
r=$t/receipts/live
for panel in fused groups direct hit combo
do
    python3 "$t/stage_follow.py" "$panel" "$work" "$parent" "$dest/$panel"
    python3 "$t/compare_follow.py" "$work" "$panel" >"$dest/$panel/report.json"
    cmp "$dest/$panel/report.json" "$r/$panel/report.json"
done
g++ -std=c++17 -O3 -Wall -Wextra -Isrc -I/usr/local/cuda/include \
  -DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE "$t/test_routes.cpp" \
  -L/usr/lib/wsl/lib -lcuda -o "$dest/test_routes"
"$dest/test_routes" "$dest/fused/ptx/df_fwd.ptx" "$dest/groups/ptx/df_fwd80.ptx"
```

The comparison command regrades the archived runs. For fresh timings on one GPU, place the fresh isolation results in `$dest/results`. Make the verified GT1 files base.dpf and table.dpf available in each staged directory and run `bash run.sh` from that directory. Capture stdout and stderr together into run.log. Preserve every output, even for a failing comparison. These measurements apply only to the exact archived hardware and builds.

### How much prefill work lands on padding?

The recorded development trace contains 5,242,880 choices, across 16,384 tokens and 40 layers. With batches of 128 we get 676,927 nonempty expert groups. Of these, 485,953 contain at most eight columns. The old kernel projects 32 columns even for one token. Choosing the next width among 8, 16 and 32 reduces scheduled columns from 21,661,664 to 8,572,968, a 60.4% reduction for these projections. Transfers, routing, attention and all useful columns remain. These counts alone tell us nothing about end-to-end speed.

We checked fixed and adaptive widths against the original GPU kernel on a local 3090 Ti. The synthetic tests include all partial widths, empty groups, both expert gate formats, the down projection and unwritten output guards. The microsecond samples include launch effects and desktop noise. The physical test uses the adaptive build with an eight-column fallback. Keep the common batch size fixed for paired timing.

```sh
t=tools/successor
for k in c0 c8 c16 s8 s16; do
    split=0
    case "$k" in s*) split=1 ;; esac
    DF_TIER_DIRECT=64 DF_TIER_HIT=1 DF_TIER_COLS="${k#?}" DF_TIER_SPLIT=$split \
        sh "$t/build_live.sh" "$dest/$k"
done
g++ -std=c++17 -O3 -Wall -Wextra -Isrc -I/usr/local/cuda/include -DDF_TIER_PIPE \
    "$t/test_columns.cpp" -L/usr/lib/wsl/lib -lcuda -o "$dest/test_columns"
"$dest/test_columns" "$dest"/{c0,c8,c16,s8,s16}/ptx/df_fwd80.ptx > "$dest/split.csv"
python3 "$t/columns.py" "$work/act/fetch/act1" | cmp - "$t/receipts/live/columns/report.json"
```

The last command replays the pinned activation trace and the archived timing rows. To reproduce the physical panel use the s8 build, the unchanged GT1 reference and the inputs from live_panel.py prepare with --extra. Run physical.sh on a single 16 GB device. Pass 128 0 on the 4060 Ti, 64 1 on the 5060 Ti or 64 2 on the 5070 Ti. Log the outer process exit as `finished N`. Archive run.log and results under receipts/live/DEVICE-narrow, then run `python3 tools/successor/narrow.py "$work" "$model" DEVICE`. The grader verifies the event order, per-file pins, device, graph execution, 64K to 128K reference outputs and each assigned edit. It exits 1 after printing the report if any bar misses.

### Can we combine the two weight planes sooner?

GT2 stores each weight as a low trit and a high trit. Both are encoded from 0 through 2. Each byte holds five trits. The step kernel can expand a byte to five four-bit fields, multiply the high fields by three and add the low fields. The largest result is eight. No carry can cross a field boundary. We do this before aligning the 32 weights read by each lane. Each plane is 52 bytes. The last lane still reads only its last two aligned words. The dot product, offset correction and floating-point reduction stay in the same order.

We first tried joining the planes after alignment. The first two [single-launch series](receipts/live/columns/nibble.csv) had large clock and dispatch effects. Keep [both](receipts/live/columns/paired.csv) out of the speed comparison. In a [warmed CUDA graph](receipts/live/columns/unfold.json), the median paired change in time was +0.88% for the gate with the late join and −2.70% with the early join. The down projection changed −0.28% and −0.51%. These are synthetic GT2 timings on a shared 3090 Ti. GT1 also contains single-plane weights. A full model run has to pay all the other costs.

Use the same s8 build and add `DF_TIER_NIBBLE=1` to build the early join. To rebuild the late join apply [late.diff](receipts/live/columns/late.diff) to a separate copy of src/df_fwd.cu and use the same flags. The three files consumed by the test are the ordinary step modules, in the order plain, late and early. The sm_80 prefill module is unchanged. We check every output bit and guards for four disjoint sets of eight experts before measuring. Each of 18 measured rounds replays four graphs of 64 launches per module after 18 warmup rounds.

```sh
t=tools/successor
g++ -Wall -Wextra -std=c++17 -O3 -Isrc -I/usr/local/cuda/include \
    -DDF_TIER_PIPE -DDF_TIER_RESOLVE -DDF_TIER_STEP "$t/test_unfold.cpp" \
    -L/usr/lib/wsl/lib -lcuda -o "$dest/test_unfold"
"$dest/test_unfold" "$dest"/{s8,late,early}/ptx/df_fwd.ptx
python3 "$t/unfold.py" "$work" micro | cmp - "$t/receipts/live/columns/unfold.json"
```

[unfold.sh](unfold.sh) follows a physical trial on the same card. Stage [these files](receipts/live/unfold.manifest) in a new subdirectory, with both model files linked from the parent. Use the shared runner functions and generation inputs from the combo comparison. Only newptx/df_fwd.ptx changes from the adaptive build. Run the audit with full vocabulary traces before timing. The three programs each run twice, in opposite orders. Discard the first request in each process. All four requests per process still count for exact replay. Use `python3 tools/successor/unfold.py WORK DEVICE` to verify the archived results.

### How do we investigate a mismatch?

Keep the original result, including every changed token. The narrow grader reports changes to the prompt-end digest independently of changes in generated IDs. A correct edit alone cannot satisfy the exactness requirement. A new process on the same card runs the identical 128K capacity request using physical.sh. In a separate experiment [trace_pass.sh](trace_pass.sh) makes an instrumented copy of the host code in a build directory. It reads the final slot's residual streams after each pass has completed. The emitted position is zero-based. This only samples one position per batch and does not locate the first differing internal operation. Do not use this executable for timing.

Run `bash tools/successor/trace_pass.sh OUTPUT S8_BUILD` from the repository root. [repeat.sh](repeat.sh) runs the [pinned](receipts/live/pass.manifest) fixed-width module once, then the adaptive module twice. Put the files in a fresh directory under the original run, with the model pair linked from its parent. Use `python3 tools/successor/pass_state.py WORK DEVICE` to verify the pass boundaries and count changed states. Use `reread` in place of DEVICE to check the independent uninstrumented 4060 Ti replay.

### Arizona, 4060 Ti, interrupted

The [first 4060 Ti panel](receipts/live/4060-narrow/report.json) stopped during the third 64K comparison. The unmodified GT1 process changed its final prompt scores and 205 of the generated choices. All three adaptive 64K runs matched the earlier GT1 result. Two completed pairs, including warmup, cannot supply a median of three measured pairs. We reject the entire speed comparison.

The same host produced two other discrepancies earlier in this panel. The 128K capacity run filled 130,817 prompt positions and performed 255 decode steps, with 1,192 MiB free at minimum. Its final prompt digest changed. The first 80 response choices agreed and 147 of the remaining choices differed. The 126,976-token edit still passed, including all 31 expected choices. Its prompt-end scores differed too. The [unchanged 128K rerun](receipts/live/4060-repeat/report.json) matched the archived reference exactly. Neither observation erases the other. A difference in a stock run rules out adaptive widths as a complete explanation. It does not identify the cause.

Use `python3 tools/successor/interrupted.py WORK GT1` to inspect this failure. The program certifies that the interruption and mismatch set were reproduced from the raw data. The report is always marked unqualified. The independent Iowa panel uses the same trial plan, model and module hashes. Keep the two hosts separate.

### Does every pair of packed bytes decode correctly?

```sh
g++ -std=c++17 -O2 -fno-strict-aliasing -ffp-contract=off -Isrc \
    -ffunction-sections -fdata-sections -Wl,--gc-sections tools/successor/test_trit_pair.cpp \
    -o "$dest/test_trit_pair"
"$dest/test_trit_pair"
```

For every byte position with five valid digits, the offsets permute both input alphabets independently over all 243 × 243 possible pairs. The last byte has only one real digit per plane. The CUDA source in CPU emulation agreed with the original unpacker and a separate division-based calculation for all 15,116,544 digits. This tests arithmetic and addressing. It cannot establish the reliability of a GPU, its driver or the complete program.

### Development replay

The [extended run](development.sh) reuses the checked model and the adaptive projection modules on one 5070 Ti. The two inputs are dev-2/questions.ids as dev.ids and loss.ids as g0.ids. Send no grading keys. Keep the [manifest](receipts/live/development.manifest) and all output rows. Run `python3 tools/successor/development.py WORK GT1` on the results. The 88 rows include 87 scored prompts and one reset. Strict grades and the exactness check answer different questions. The 24 G0 loss rows are development evidence only.

The [Arizona state trace](receipts/live/4060-pass/report.json) includes 512 sampled states per run. Under identical settings the two adaptive executions first disagreed at the end of batch 117 (position 29,951, zero-based). They differed in 396 of the 512 samples. The first adaptive execution matched the archived final output. The second changed 220 choices. The fixed-width execution changed 161 choices. The fixed-width program still uses the hybrid runtime. The separate 64K failure above used the original GT1 runtime.

We then read back 14 GiB of model data on that card after upload and after a kernel read from mapped host memory. We repeated with inverted bytes. All four [transfers](receipts/live/4060-pass/transfer.log) matched. The test covers its own allocation and four patterns of access. It cannot rule out a race, a driver issue or intermittent hardware faults. Run the [transfer script](receipts/live/4060-pass/transfer) with [check_bank.cu](check_bank.cu) and transfer.sha beside base.dpf after the pass test. It waits for pass.log to close and checks the source hash before compiling.

The [5070 Ti comparison](receipts/live/5070-narrow/report.json) completed on a different machine. Four paired 64K trials matched. The difference between sampled peaks was 2,106 MiB at batch 64. Paired prefill fell 1.75% and decode fell 3.08%. In the separate [4K step comparison](receipts/live/5070-unfold/report.json) the early join improved the paired median over the parent by 0.04%. That change is too small to credit as a speed win.

### What did the second machine see?

In [Ontario](receipts/live/5070-pass/report.json) all 512 sampled states agreed across one fixed-width and two adaptive 128K runs. All three final score digests and token sequences matched the archived reference. Comparing Arizona against Ontario makes the disagreement easier to place. Arizona's first adaptive run matched the Ontario trace. Its fixed-width run first differed at 41,728 tokens read and its second adaptive run at 29,952. These are the first mismatching samples, not necessarily the positions at which the computation first changed. These comparisons cannot distinguish hardware, driver, scheduling or program errors.

The [Alberta panel](receipts/live/5060-narrow/report.json) also completed all four 64K pairs with exact answers and prompt-end scores. On the 5060 Ti the difference between sampled peaks was 2,106 MiB. Median paired prefill fell 5.27% and decode fell 4.20%. The [negotiated PCIe rates](receipts/live/link) differed under load. Compare each GPU against itself.

The [first development launcher](receipts/live/development-initial.manifest) tried to pass 256 as the default for the shared runner's 64K comparison. The runner accepts 64 or 128 for that comparison and exited before inference. The corrected runner uses 128 as its unused default. Both actual trials keep their explicit batch sizes, 256 for generation and 128 for likelihood.

### What did the extra room change?

The [5070 Ti replay](receipts/live/5070-development/report.json) matched the [3090 reference](receipts/activation/scores.json) on all 88 prompt-end score digests and 1,525 generated choices, including the repeated request that checks state reset. Both scored 45/87. That includes all 15 long edits, three problems repeated at five lengths. They passed the same 30 short prompts and failed the same 42. The requested JSON format matters here. The expected sequence appeared in all 12 answers and none satisfied the strict array check. No grades were revised.

Both runs scored 0.9640490562 nats per token over 49,128 G0 predictions. All 24 documents matched individually on loss sums, hit counts and final prompt scores. These are development documents. The 255 confirmation tasks and 19 held-out passages remain sealed. This sample cannot establish exactness on other backends or explain the Arizona failures.

### Can we see inside a mismatching batch?

The [row probe](trace_rows.sh) copies the source to a diagnostic directory and inserts a readback after every trunk layer, only during prefill and only within a chosen window. The start is inclusive and the end is exclusive. It builds probes for the ordinary and tiered layouts. Use exactly one prompt per process and always keep an uninstrumented control. The extra synchronization can change scheduling. An agreement under observation cannot clear an intermittent failure.

On the RTX 3090 Ti the [tiny model](receipts/live/spots/report.json) matched across batches 32 and 64 on all 480 residuals (positions 13 through 72, eight layers). Both uninstrumented controls returned the same final scores and 16 token choices. The tiered binary compiled but needs the 40-layer model. Neither small test replays the Arizona failure.

```sh
t=tools/successor
f="$work/spots"
bash "$t/trace_rows.sh" "$f" "$dest/s8" 13 73
export OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE
for n in 32 64; do
  for k in "$live/base" "$f/rows-base"; do
    tag=$(basename "$k")$n
    "$k" "$live/ptx8/df_fwd.ptx" 8 128 "$n" 248046 248044 0 \
      fixtures/tiny_gt.gguf fixtures/tiny.gguf <"$t/receipts/live/spots/short.ids" \
      >"$f/$tag.jsonl" 2>"$f/$tag.log"
  done
done
for n in 32 64; do
  python3 "$t/spot.py" "$t/receipts/live/spots/short.ids" 13 73 8 \
    "$f/rows-base32.log" "$f/rows-base64.log" --control "$f/base$n.jsonl" \
    | cmp - "$t/receipts/live/spots/report.json"
done
```

For the next independent reproduction, use the original 128K input and 256-wide batches. Start with positions [29696, 29952) and 40 layers on consecutive executions of the same binary. If the first layer already differs, move earlier. The tool lists the earliest changed position and its layer, plus the lowest layer with any difference. These observations alone do not identify the cause. A follow-up control on the original 64K workload can use rows-base on 16 GB. Keep the 128K resident control on a larger card.

## Three complete panels and one interrupted panel

The [Iowa 4060 Ti](receipts/live/4060-iowa-narrow/report.json), [Alberta 5060 Ti](receipts/live/5060-narrow/report.json) and [Ontario 5070 Ti](receipts/live/5070-narrow/report.json) all cleared the memory and capacity targets. Each missed both throughput targets. We kept the GT1 weights and INT8 cache. The prototype pins 4.13 GiB in system memory for expert weights.

| GPU | 64K batch | Prefill tok/s, GT1 → trial | Paired change | Decode tok/s, GT1 → trial | Paired change | Peak saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 Ti | 128 | 808.65 → 746.38 | −7.73% | 67.88 → 65.66 | −3.26% | 2,106 MiB |
| 5060 Ti | 64 | 527.80 → 500.09 | −5.27% | 87.38 → 83.71 | −4.20% | 2,106 MiB |
| 5070 Ti | 64 | 1,007.24 → 990.33 | −1.75% | 134.92 → 130.78 | −3.08% | 2,106 MiB |

Each 64K run had 65,281 input tokens and 255 decode steps. The rates are separate medians. The percentage is the median of three paired changes after one warmup pair. All four pairs agreed on the outputs on each of these three machines. A fourth machine in [Arizona](receipts/live/4060-narrow/report.json) diverged in the unchanged control. We excluded that machine from the speed table and retained the failure in the decision.

| GPU | 96K prefill / decode, tok/s | Minimum free | 128K prefill / decode, tok/s | Minimum free |
| --- | ---: | ---: | ---: | ---: |
| 4060 Ti | 843.99 / 61.04 | 1,599 MiB | 793.92 / 59.98 | 1,139 MiB |
| 5060 Ti | 755.72 / 79.08 | 1,487 MiB | 707.69 / 75.57 | 1,027 MiB |
| 5070 Ti | 1,578.34 / 122.15 | 1,484 MiB | 1,484.77 / 115.09 | 1,024 MiB |

These are single fills at batch 256. They use 98,049 or 130,817 inputs followed by 255 decode steps. The 50 ms samples show 460 MiB less free on each GPU at 128K. This measures capacity. It does not establish a recommended context. All six fills matched the reference prompt-end logits by digest and every choice. Each machine also passed its separate 126,976-token edit.

Separate 4K tests compared joining the two packed weight planes earlier against the same tiered runtime. The median paired decode changes were [−0.16% on the 4060 Ti](receipts/live/4060-iowa-unfold/report.json), [+0.07% on the 5060 Ti](receipts/live/5060-unfold/report.json) and [+0.04% on the 5070 Ti](receipts/live/5070-unfold/report.json). Each audit matched all 246 full-vocabulary decode digests on its short prompts. These small, mixed timing changes give us no reason to adopt the variant.

Run `python3 tools/successor/review_live.py "$work" "$GT1"` after rebuilding the pinned inputs. It rechecks the saved runs and compares each report against the raw records. The [combined report](receipts/live/review.json) returns decision **1** because prefill and decode missed on all three machines and Arizona has unresolved discrepancies. A successful code test or a subsequent matching run does not clear this decision.

## Can we keep the same attention blocks in four passes?

The original long-row selector bisects a 32-bit ordered score one bit at a time. At 64K the 35B model has 16,384 closed pools of four positions. We need the 512 best pools, breaking ties by lower index. We must consume their cells in sequence order, followed by the incomplete pool.

The private [selector](../../src/df_qsa_radix.cuh) builds a descending histogram of the next byte only among keys that match the retained prefix. Each pass subtracts the count of better bins from the remaining rank. Integer counts cannot exceed the number of pools. Atomic ordering within a bin has no effect. We use GT1's key function, including its treatment of signed zeros. The final bin supplies both the cutoff and the exact number of ties we need. Bit masks preserve index order. An exclusive sum counts earlier ties and a second sum assigns output offsets. The combined kernel emits cells directly for up to 32,768 pools. The existing separate cell kernel still handles larger rows. Histograms and masks share the same scratch allocation.

The [CUDA tests](test_selection.cpp) compare each implementation with CPU partial sorting, including cutoff ties spanning several tiles, a partial last warp, incomplete pools, rows with no selection, signed zeros, tiny and large finite scores and untouched padding. The initial selector test covered 3,046 rows over two modules. The second covered 4,569 rows over three variants. The inputs repeat across implementations. Each variant has 1,523 cases.

| Operation at 16,384 pools | Original | Four passes | Four passes and direct output |
| --- | ---: | ---: | ---: |
| Select and place cells, 1 position | 108.9 µs | 39.7 µs | 18.9 µs |
| Select and place cells, 128 positions | 670.4 µs | 527.2 µs | 45.1 µs |

Separate [grid experiment](test_dot.cpp). For four 128-element heads the packed prefill dot kernel processes eight pools and all four heads in a single warp. The original grid reserved a warp for every head and pool. The smaller launch passes the same logical stride. It dispatches only the warps with work. For a decode step it applies the packed kernel to one position. The host still reserves the whole recorded graph tier. Other head shapes retain the old dispatch.

On the Nebraska 5070 Ti, 76,004,848 scores matched between grids. Of those, 832,908 matched a separate CPU calculation using 32 stripes and the original addition tree. At 16,384 pools the single-position median fell from 21.2 to 4.6 µs and the 128-position median from 1,211.4 to 341.5 µs. The small tests use synthetic inputs, eight alternating timing pairs and CUDA events. The selector ran on a local 3090 Ti. The dot test ran on the rented GPU while weights were downloading. Do not add these times across machines or apply the ratios to total inference.

### Rebuild and compare

Use a fresh work directory with CUDA, clang and the same inputs as the adaptive-column build. Set LIBCUDA to the directory containing the driver library. The private build flags default to off. The original build reproduced both PTX modules and the prior host executable.

```sh
t=tools/successor
r=$t/receipts/live
export DF_TIER_DIRECT=64 DF_TIER_HIT=1 DF_TIER_COLS=8 DF_TIER_SPLIT=1
sh "$t/build_live.sh" "$dest/ordinary"
DF_QSA_COMPACT=1 sh "$t/build_live.sh" "$dest/compact"
DF_QSA_COMPACT=1 DF_QSA_RIGHTSIZE=2 sh "$t/build_live.sh" "$dest/thin"
for test in selection dot; do
    g++ -std=c++17 -O3 -ffp-contract=off -Isrc -I/usr/local/cuda/include \
        "$t/test_$test.cpp" -L"$LIBCUDA" -lcuda -o "$dest/$test"
done
mod="$dest/compact/ptx/df_fwd.ptx"
"$dest/selection" "$dest/ordinary/ptx/df_fwd.ptx" "$mod" "+$mod"
"$dest/dot" "$mod"
python3 "$t/selection.py" | cmp - "$r/selection/report.json"
```

The plus sign requests the direct cell output kernel. The other columns are the ordinary and histogram-only paths. The [physical panel](physical.sh) keeps the same trial order, edit assignment and controls as the previous panel. The [compact manifest](receipts/live/compact.manifest) changes only the candidate binary and the general CUDA module. Use `narrow.py WORK GT1 DEVICE --schedule compact` to check it. The [grid follow-up](launch_panel.sh) changes only the host binary. Use `launch_review.py WORK DEVICE` for this separate run. The 4060 Ti and 5070 Ti have four 64K pairs each. The slower 5060 Ti has one exploratory pair within its rental limit. That screen is ineligible for a speed verdict. No long-context result transfers between builds.

### Where did the memory go?

We checked the original 12 full pairs again. [The audit](placement_audit.py) rebuilds the expert allocation from the pinned layer layout and checks the placement log of each process. It counts two gate-sized arenas and one down arena. Each starts with space for that projection's largest possible overflow. Each layer then aligns to its own expert stride. The pinned CPU bank also contains experts that can be resident on the device.

| Change | MiB |
| --- | ---: |
| Expert blocks removed | 2,240.92 |
| Less worst-case overflow | 120.98 |
| Less alignment | 1.00 |
| Less GPU metadata | 0.32 |
| **Net reduction in expert storage** | **2,118.62** |
| Additional pinned host bank | 4,224.64 |

The probe holds its explicit device allocations until exit. The context total printed by df_card_report therefore gives their high-water mark, rounded to 0.01 GiB. Allowing for rounding on both builds bounds the difference between 2,109.44 and 2,129.92 MiB in all twelve pairs. The separate 50 ms samples showed 2,106 MiB less peak device use on each GPU. The explicit byte count excludes driver and graph overhead. Sampling can miss a transient. All three measures support a saving above 2 GiB on these runs.

Recheck with `python3 tools/successor/placement_audit.py narrow` and compare with [the saved counts](receipts/live/selection/narrow-memory.json). Use `compact` or `thin` for the other builds. This check covers the matched 64K runs only.

### Is better eviction enough?

We replayed the archived GT1 routes with the exact same backing bank, per-layer capacity and hit protection. Within a pass we use the first occurrence of each requested expert. After serving the hits, we admit misses in order, evicting the oldest unrequested records. Each document starts empty. The zero-bonus policy reproduced the existing calibration and development traffic at all four batch sizes.

A single change gives an expert extra time if it was already resident when requested. We chose the bonus from 0, 16, 64, 256 and 1,024 input tokens on 20 calibration documents. We weighted decode and the mean of three prefill sizes equally. The selected bonus was 256. Only that choice and the original queue are scored on the eight development documents. Each excludes the first 512 tokens, for 12,288 scored tokens.

| Batch | Original MiB/token | Extra time for hits | Optimistic minimum |
| ---: | ---: | ---: | ---: |
| 1 | 1.651 | 1.603 | 0.953 |
| 64 | 1.557 | 1.500 | 0.943 |
| 128 | 1.476 | 1.431 | 0.936 |
| 256 | 1.352 | 1.322 | 0.927 |

For the last column we let a simulator see the future. It can start with any previously requested experts that fit, bypass any admission and keep the records needed soonest after each pass. Within a layer all records cost the same. If we retain a later request instead of an earlier one, exchanging them saves the earlier fetch and costs at most one subsequent fetch. We can therefore use the relaxed nearest-use policy as a lower bound on traffic. [An exhaustive check](test_reuse.py) compares all allowed evictions over 2,500 small cases. This lookahead is confined to analysis.

The practical rule saved only 2.2–3.7% of transferred bytes. At batch 128 that is 0.045 MiB per token. Neither replay measures latency or includes overlap. Keep both out of the shipping path.

Run `python3 tools/successor/reuse.py CAPTURE/control/picks.dat CAPTURE/results` in the NumPy environment and compare with [the saved traffic](receipts/live/reuse.json). The trace and layout are pinned to the previous allocation experiment.

### Can we skip packing threads and empty groups?

The gate packer reads each stripe together with its partner 32 stripes later. The down packer does the same with a gap of eight. The [experimental patch](receipts/live/trim/empty.diff) launches half the packing grid for these shapes. It also avoids filling shared lookup tables for empty down groups when every thread in a block belongs to the same group.

Two runs on the local 3090 Ti covered 32 active and 40 empty groups. The mixed case included every width from 1 to 32. All tested outputs, untouched slots and guards matched the original. With widths 4, 8, 12, 16, 24 and 32 we alternated six pairs per width. Each sample averaged 14 launches of the packing and projection sequence. The [median paired throughput changes](receipts/live/trim/report.json) were +0.26% and +0.55% for single-plane gates, +0.09% and +0.18% for two-plane gates and −1.20% in both down runs. Individual times varied widely. We archived the combined experiment without adopting it. It does not isolate either change or measure end-to-end speed.

To replay, apply the patch in a disposable checkout. The shorter launch and packing module must travel together. The comparison build without the flag reproduced the earlier executable and both PTX modules.

```sh
t=tools/successor
git apply --unidiff-zero "$t/receipts/live/trim/empty.diff"
export DF_TIER_DIRECT=64 DF_TIER_HIT=1 DF_TIER_COLS=8 DF_TIER_SPLIT=1
export DF_QSA_COMPACT=1 DF_QSA_RIGHTSIZE=2
DF_TIER_TRIM=0 sh "$t/build_live.sh" "$dest/off"
DF_TIER_TRIM=1 sh "$t/build_live.sh" "$dest/on"
g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Isrc -I/usr/local/cuda/include \
  -DDF_TIER_PIPE -DDF_TIER_RESOLVE -DDF_TIER_STEP -DCHECK_TRIM "$t/test_columns.cpp" \
  -L"$LIBCUDA" -lcuda -o "$dest/check"
for run in 1 2; do
    "$dest/check" "$dest/off/ptx/df_fwd80.ptx" "$dest/on/ptx/df_fwd80.ptx" > "$dest/run-$run.csv"
done
python3 "$t/trim_audit.py" | cmp - "$t/receipts/live/trim/report.json"
```

### Can we keep the four attention dots in the warp?

In the smaller grid, each warp already has all four dot products for eight pools. Lanes 0, 8, 16 and 24 hold the four heads of pool zero. We read the same lane pattern for the other seven pools and fold in the same head order with the same finite checks and fused operations. The combined entry writes just the final score to each pool. Its original scratch remains allocated. Unsupported head shapes and grids keep the existing two launches.

On a 3090 Ti [the test](test_joint.cpp) matched 19,001,212 scores with the separate kernels. Of those, 208,227 also matched a CPU implementation. We checked partial tiles, skipped rows, nonfinite inputs, output guards and that the new kernel left the intermediate array untouched. At 16,384 pools the medians were 21.15 → 13.41 µs for one position, 546.82 → 482.05 µs for 64 and 1,088.26 → 956.42 µs for 128. [All synthetic results](receipts/live/joint/report.json) include eight alternating pairs. At 24,576 pools and batch 128 the change in separate medians goes the other way. The paired ratio there was 1.003. These figures do not measure the entire model.

With the build environment from the four-pass test, use both the smaller grid and combined selector.

```sh
export DF_QSA_RIGHTSIZE=2 DF_QSA_COMPACT=1
DF_QSA_JOINT=0 sh "$t/build_live.sh" "$dest/separate"
DF_QSA_JOINT=1 sh "$t/build_live.sh" "$dest/joint"
g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Isrc -I/usr/local/cuda/include \
    "$t/test_joint.cpp" -L"$LIBCUDA" -lcuda -o "$dest/test_joint"
"$dest/test_joint" "$dest/separate/ptx/df_fwd.ptx" "$dest/joint/ptx/df_fwd.ptx"
PYTHONPATH="$t" python3 -c 'import selection; print(selection.evaluate_joint())'
```

Both builds passed the PTX instruction check. An initial refactor changed the separate host executable's bytes. We restored the original dispatch when the new option is off, then compared the rebuilt host and both PTX modules with the pinned smaller-grid build. All three matched. The opt-in host requires the new entry by name. Its normal PTX matched the tested CUDA module. The tensor-core module stayed identical.

## What changed on the three 16 GB cards?

The same four-pass selector and direct cell output ran on each GPU. We used the pinned GT1 model, table, cache and comparison executable. Each machine ran one warmup pair and three measured pairs with alternating order. The medians of each rate and of the three paired changes are calculated separately. Every pair matched GT1 on the digest of the final prompt scores and all 256 choices. Each row uses 65,281 prompt tokens and 255 decode steps. Prefill and decode exclude loading.

| GPU | Batch | GT1 → selector prefill, tok/s | Paired change | GT1 → selector decode, tok/s | Paired change |
| --- | ---: | ---: | ---: | ---: | ---: |
| [4060 Ti, Iowa](receipts/live/4060-compact/report.json) | 128 | 809.15 → 762.22 | −5.73% | 67.90 → 68.64 | +1.10% |
| [5060 Ti, Connecticut](receipts/live/5060-compact/report.json) | 64 | 573.76 → 558.67 | −2.68% | 86.37 → 88.01 | +1.92% |
| [5070 Ti, Iowa](receipts/live/5070-compact/report.json) | 64 | 946.06 → 951.27 | +0.55% | 133.97 → 140.76 | +5.06% |

Each card saved 2,106 MiB in the 50 ms samples. The 5070 Ti cleared the prefill rule by only half a point on this workload. With three measured pairs, we read that as parity. Compare each GPU with its own reference. [Links under load](receipts/live/selection/links.log) ranged from PCIe 3 ×8 to PCIe 4 ×16.

| GPU | 96K prefill / decode, tok/s | Free at 96K peak | 128K prefill / decode, tok/s | Free at 128K peak |
| --- | ---: | ---: | ---: | ---: |
| 4060 Ti, Iowa | 889.34 / 65.83 | 1,599 MiB | 852.19 / 64.05 | 1,139 MiB |
| 5060 Ti, Connecticut | 865.35 / 82.16 | 1,587 MiB | 826.03 / 80.19 | 1,127 MiB |
| 5070 Ti, Iowa | 1,531.49 / 134.06 | 1,484 MiB | 1,456.88 / 130.31 | 1,024 MiB |
| [5070 Ti, Nebraska](receipts/live/5070-nebraska/report.json) | 1,832.88 / 140.07 | 1,385 MiB | 1,790.81 / 136.91 | 925 MiB |

These are single fills at batch 256, with 98,049 or 130,817 input tokens and 255 forced steps. Each GPU matched the reference outputs. Each also passed its assigned 126,976-token edit under normal stopping. Nebraska repeated Iowa's edit. This is three distinct problems. Nebraska's 64K GT1 control requested 444,989,440 device bytes with only 388,104,192 available. We kept its completed rows and the failure. It has no paired speed result. Recheck with `python3 tools/successor/no_fit.py WORK GT1`.

[Replay coverage](receipts/live/selection/coverage.json) checks the same 13 short development requests and a repeat on all three completed panels. Each agreed on 260 choices and the final prompt digests. The earlier x86-64 CPU receipt covers ten unique requests and a reset with 167 choices. None reaches the first sparse selection at 2,052 positions. Three longer CUDA rows within the short panel do. Matching four 2,048-token development documents checks 8,188 predictions per device, also below that boundary. Neither check establishes cross-backend long-context parity. Run `python3 tools/successor/coverage_live.py WORK`. A full same-weight comparison supports the pinned joint host and PTX via `--placement joint`.

### How much did the smaller launch buy?

The two timed panels below use the same 64K inputs and batches as above. Each has a fresh control. All nine pairs matched the GT1 reference and showed the same 2,106 MiB sampled saving. The smaller grid uses the four-pass selector and skips excess dot-product warps. It runs a different binary. Its paired results do not establish its own 96K or 128K behavior.

| GPU | GT1 → smaller grid prefill, tok/s | Paired change | GT1 → smaller grid decode, tok/s | Paired change |
| --- | ---: | ---: | ---: | ---: |
| [4060 Ti](receipts/live/4060-thin/report.json) | 806.81 → 794.44 | −1.54% | 67.93 → 70.10 | +3.22% |
| [5060 Ti, single exploratory pair](receipts/live/5060-thin/report.json) | 573.66 → 580.54 | — | 86.37 → 90.35 | — |
| [5070 Ti](receipts/live/5070-thin/report.json) | 946.68 → 982.48 | +3.81% | 133.99 → 143.48 | +7.08% |

The 4060 Ti still needs to save about 19 microseconds per prompt token at this batch size. That is the difference between the reciprocals of its two median prefill rates. It is a useful target for profiling. It does not predict the effect of combining the kernels.

Run `python3 tools/successor/compact_report.py WORK GT1` to regrade the selector and smaller grid. Compare stdout with [the combined record](receipts/live/compact.json). Exit 1 is the expected negative decision. The 4060 Ti and 5060 Ti missed the first prefill target. The smaller grid missed on 4060 Ti, with the 5060 Ti screen still unqualified. The older Arizona failure remains unresolved. The full intelligence and independent replay gates stay open.

### Did the combined kernel work on the full model?

We used the remaining slot on the Iowa 5070 Ti. After the last measured pair we ran the [combined host and module](receipts/live/joint.manifest) once per input. The manifest fixes the same GT1 weights, comparison binary, batch sizes, tensor-core module and prompts. The combined build uses the smaller launch and computes the four head scores in the same warp.

| Window | Batch | Prefill tok/s | Decode tok/s | Minimum free |
| --- | ---: | ---: | ---: | ---: |
| 64K | 64 | 983.72 | 143.90 | 2,120 MiB |
| 96K | 256 | 1,670.16 | 138.92 | 1,484 MiB |
| 128K | 256 | 1,638.04 | 135.86 | 1,024 MiB |

The [single runs](receipts/live/5070-joint/report.json) matched every reference choice and final prompt score digest at all three lengths. The separate 126,976-token edit passed all input checks. The 14 development requests and four G0 documents matched too. The [CPU coverage](receipts/live/joint/coverage.json) has the same short-input limitation. These are exploratory throughput numbers. Neither the larger speed comparison nor the memory claim transfers from a different build.

To reproduce, stage the smaller-grid panel on the 5070 Ti. Place the combined tier executable and general PTX beside it as joint-host and joint-module. Copy joint_panel.sh, receipts/live/joint.manifest and receipts/live/joint/joint.sha there. The [runner](joint_panel.sh) waits for both other panels to complete and checks the staged files. Save its standard output as run.log with the fresh results directory. Regrade the archive in receipts/live/5070-joint with these commands.

```sh
python3 "$t/joint_review.py" "$work" "$GT1" | cmp - "$r/5070-joint/report.json"
python3 "$t/coverage_live.py" "$work" --joint | cmp - "$r/joint/coverage.json"
```

The next decision needs a matched run of this exact build on the 4060 Ti and 5060 Ti. Keep 128 and 64 as their respective comparison batches. Check all three cards with a single frozen build before opening held-out evaluation. The separate edit rotation, CPU replay and sealed evaluation remain different tests. The private preview is unchanged.

### Locked full comparison of the combined kernel

The candidate is the [same joint executable, CUDA modules, model and inputs](receipts/live/joint.manifest) as the 5070 Ti screen. Preserve that separate screen. Use physical.sh on fresh single GPUs. Repeat the exact trial order and thresholds of the first full selector comparison. Use 64K batch 128 with edit rotation 0 on 4060 Ti and batch 64 with rotations 1 and 2 on 5060 Ti and 5070 Ti. Require all three cards to clear the complete checks independently. A single fast phase, an interrupted series or an earlier build's measurements cannot substitute.

Save the full trials under receipts/live/DEVICE-joint-paired. Use `python3 tools/successor/narrow.py WORK GT1 DEVICE --schedule joint` on each and `python3 tools/successor/placement_audit.py joint` across cards. Before grading, check every file against its original manifest. Keep the earlier failures and the unopened confirmation tests separate.

### What happens at the first sparse attention decision?

The previous CPU replay ends before the model scores a single pool for selection. Take the first 2,052 tokens of the development 64K capacity prompt. The last input completes pool 513. The model must now choose 512. Force 32 more steps to reach 521 completed pools. This test measures arithmetic agreement only.

Build with `bash "$t/build_boundary.sh" "$dest/joint" "$dest/boundary"`. The script rebuilds and verifies the two uninstrumented hosts before we use the diagnostic pair. Create `boundary.ids` with `python3 "$t/boundary.py" "$work" --write-input "$dest/boundary/boundary.ids"`. In the completed joint staging directory, use the original weights and PTX, the two trace programs, boundary.ids, [boundary.sha](receipts/live/boundary.sha) and [boundary.sh](boundary.sh). Run the script only after the paired measurements have finished. The extra passes never count towards speed.

Compare GT1 CUDA, joint CUDA and both traced runs at the last input and on all 33 output IDs. For the instrumented x86-64 and joint CUDA runs also compare the SHA-256 of the full score vector at every subsequent step. Save the log as run.log and the boundary folder as results under receipts/live/5070-boundary. Run `python3 "$t/boundary.py" "$work"`. A match here would still leave full-length backend equivalence open.

## How will we compare the three ways to run Qwen4?

The [private trials](rivals/physical.py) use native Datum GT1 with the combined schedule, unmodified [llama.cpp 18e1bd7e](https://github.com/ggml-org/llama.cpp/tree/18e1bd7e513971330432b4d0f5b217cf5237dbc1) with [Unsloth UD-IQ4_XS and the separate Q8_0 engram](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad), and the same llama.cpp with [foobarbif Surgical 16GB-Fit](https://huggingface.co/foobarbif/Qwen4-35B-A3B-16GB-GGUF/tree/1c2816e88b60dbf0df0986a3aec0038cf411c62b). Include the original aa84eaf runtime separately where it fits. It gets a single capacity attempt at 128K. We never credit a faster arm with a different arm's answers. Targets against the fastest comparable stock setup are +10% prefill and +20% decode. These goals do not change the existing GT1 controls.

Three rotations hide facts near 4%, 49% and 89% of the same source material with an obsolete file near 94%. Each trial starts with a separate 2,048-token warmup. The scored prompt contains 3,841, 65,281 or 130,817 tokens. Greedy decoding generates 256 choices, including the prefill pick, even after a stop. This fills exactly 4,096, 65,536 or 131,072 positions. The scorer reads only the response before the first stop. Keep retrieval and executable edits separate. Twelve short expression tasks use ordinary stopping. These development questions test the same patterns at several lengths. General coding quality needs broader evidence.

Rotate arm order at each length. With three completed trials per depth, report medians of paired speed ratios, process peak RSS, sampled VRAM, offload and failures. Compare each card against itself. Keep the model loaded across warmup and prompt. Clear state between rows. Time from reset through the first greedy choice, including the logit check. Exclude model loading. A comparison requires all three measured pairs. Keep a count of every short solution, retrieval or edit the comparison loses. A lost correct response fails that comparison's quality check.

Native Datum uses INT8 KV with a 256-token prefill batch in the successor. Keep 128 on the original 4060 Ti and 64 on the original 5060 Ti and 5070 Ti. These are deployment settings. Only the earlier paired panel can establish matched-batch improvement. Both stock runs request FlashAttention and Q8_0 KV, batch 2,048 and microbatch 512. Project enough CPU expert layers to leave 320 MiB free at each length and check actual placement. Keep the engram on CPU. Collect separate [DFlash-2 server trials](rivals/speculative.py) with the pinned draft, three draft tokens and prefix reuse off. Check draft counters. Server timing and masked stop tokens differ from ordinary generation. No speculative speed contributes to an ordinary median.

### Private replay

Use the linked llama.cpp revision in a clean stock directory. Run [build-cuda.sh](rivals/build-cuda.sh) from a copy next to stock, then `bash "$t/rivals/compile.sh" stock cuda`. The [probe](rivals/probe.md) uses the library directly. Keep the upstream engine unchanged. The [source list](rivals/sources.json) records exact file lengths, hashes and revisions. Use [rivals_inputs.py](rivals_inputs.py) with WORK GT1 FROZEN_SRC NEW_DIR. Check [inputs.sha](rivals/inputs.sha) inside NEW_DIR. Keep local-keys.json on the judging machine. Dump the vocabulary using `tok GT1 pieces 1`. All three vocabularies must match. The setup checks the GPU library, runtime pins, six model files and tokenizer before measuring. The scorer takes a receipt directory, device number, local keys and vocabulary dump.

### Can llama.cpp use the original GT1 weights?

A separate [private CPU patch](rivals/native/datum-gt-all.patch) targets the same upstream revision. Apply it only in an isolated checkout. It contains both milestones. The two smaller diffs preserve the sequence. The [first check](rivals/native/milestone-1.log) used the real pair's headers and four rows per tensor from 32 GT1, 91 GT2 and one GT4 tensor. The [second](rivals/native/milestone-2.log) exercises an eight-layer fixture through prefill and decode. Its 26 rotations, two engram gathers and 72,192 expert scalar outputs matched Datum on identical inputs. The failure cases include damaged final blocks. These comparisons do not establish whole-model equality. Use [the replay](rivals/native/replay-gt-graph.sh) in build-gt with paths to the local Datum checkout and the two original files.

The [upstream contribution criteria](https://github.com/ggml-org/llama.cpp/blob/18e1bd7e513971330432b4d0f5b217cf5237dbc1/CONTRIBUTING.md) call for a small example, CPU benchmarks, perplexity and KL comparisons against high precision and similar size models. CUDA, Metal and Vulkan each need their own implementation and tests. The port remains private. No upload or submission is authorized.

## Does the new placement keep both speeds?

No. It saved 2,106 MiB of sampled peak device memory per card. It also pinned 4,429,856,768 bytes of host memory (4.13 GiB) for the expert path. The [matched runs](receipts/live/joint-paired.json) missed the prefill threshold on the 4060 Ti. GT1 Reference remains the control. GT1 Candidate has the same weights. Never substitute an earlier timing row for a new run.

| Card | Batch | Reference prefill | Candidate prefill | Reference decode | Candidate decode |
|---|---:|---:|---:|---:|---:|
| 4060 Ti | 128 | 787.54 | 761.73 | 67.80 | 70.24 |
| 5060 Ti | 64 | 574.04 | 580.38 | 86.38 | 90.48 |
| 5070 Ti | 64 | 944.10 | 981.29 | 136.01 | 146.62 |

Values are median tokens/s at 65,281 input tokens and 255 timed decode steps. We discarded one warmup pair per card from timing. The twelve pairs, including warmups, matched on the last prompt score digest and all 256 output choices. Three earlier Arizona discrepancies remain open. The same-batch 4060 Ti median prefill ratio was 0.9668.

A different, [fixed-order screen](receipts/live/copy-review.json) suggested fewer copy blocks could help. The next 4060 Ti run tests one through six blocks between two 12-block controls. Only the fastest prefill option advances. A fresh warmup and three alternating pairs against GT1 Reference decide both speeds. The [runner](cpconfirm/run) and [grader](cpconfirm/review.py) require the same card, driver, input, weights, table, output and PTX. Use `bash tools/successor/cpconfirm/build.sh WORK NEW_FOLDER` and `bash tools/successor/cpconfirm/test.sh NEW_FOLDER` to check the payload without a GPU. The tuning result applies to this device and batch only.

The [sparse selection check](receipts/live/boundary-review.json) matched all four prompt score digests and 33 choices. The x86-64 and RTX 5070 Ti diagnostic runs also matched all 32 subsequent full score digests, from pool count 513 through 521. No 128K CPU or Metal parity claim follows from this short test. Confirmation remains unopened.

### Why does the speculative server reserve another 256 positions?

The original DFlash-2 attempt used the requested depth as the allocation. With context shift off, the server stopped one token early on the 5070 Ti. Its stop flag reported truncation. Those rows fail the depth check. The pinned runner and the failed trials stay in the evidence. For a fresh run, assemble the ordinary directory with [stage.sh](rivals/stage.sh), use [prepare.sh](rivals/prepare.sh) and [run.sh](rivals/run.sh) with the GPU number and a UTC stop time in epoch seconds. The original runs used the recovered setup log `usable.log` because the first setup shortened the split filename to ud.gguf. A symbolic link restored shard detection. Hashes, model bytes and prompts did not change. Use the numbered alias in all calls.

Run [retry.sh](rivals/retry.sh) after the ordinary panel with the same absolute deadline. It reads the same manifests. The revised server reserves 256 additional positions for draft work and the final stop check. It still has to process exactly 3,841, 65,281 or 130,817 uncached input tokens and emit all 256 choices. A 131,328 setting earns credit for 131,072 filled positions only. For each fixed row require active drafts, no prompt reuse and the exact number of IDs the server counted. The stream supplies time to first token. Short coding uses the non-streaming API because the server can defer incomplete UTF-8 bytes and omit IDs from the stream. No short coding time enters the comparison.

The fixed-budget server masks end tokens. The library and Datum probes can keep sampling after an end token, preserving where it occurred. A server response can start with a correct answer and then continue with unwanted text because the end token was suppressed. Keep that timing and any failed strict score. For the quality comparison, [natural.sh](rivals/natural.sh) runs separately with the same warmups, positive 256-token cap and normal stop behaviour. No timing row comes from this second set. [The judge](natural_review.py) checks all three prompt hashes, exact settings, observed draft activity, stop conditions and actual arithmetic on the complete answer. It reports correct edits, recall, ordinary comparisons and agreement up to the first natural stop.

Keep each host's original outputs, first draft attempt, revised timing panel and natural-stop panel separate. Use `rivals_review.py`, `spec_review.py` and `natural_review.py` with ROOT CARD KEYS PIECES. The revised root needs the original outputs directory, revised spec directory and its run.log. The natural subdirectory needs its own spec directory and access to the same outputs. Preserve failed and skipped allocations. Use `python3 -B -m unittest discover -s tools/successor` from the root for the offline checks.

On the first untimed 5070 Ti follow-up, Python resolved the entry point through a symbolic link to the older collector. The argument check rejected the resulting context allocation. We stopped the run after eight rows. We retained the failed attempt separately and made the launcher import a local copy with a 4,352-position preflight. Its successor uses the same prompts. None of the eight discarded rows enter the timed or quality scores.

### Can the M4 replay the same 128K request?

Use the first rotation `p131072-0.ids`, chosen before the Mac run. The 2,048-token warmup has 17 forced choices. Clear the state before the 130,817-token test. Use 256 choices, 255 timed steps, batch 256 and INT8 KV on all four machines. No alternative prompt may take the place of a failed match. The Mac uses the Metal source at aa84eaf with an extra memory report before timing. No system limit changes are required.

```sh
t=tools/successor
bash "$t/rivals/metal-pack.sh" "$ROOT/mac128" "$ROOT/frozen/p131072-0.ids"
# On the Mac, from the staged mac128 directory
DATUM_MODELS=/path/to/weights sh run.sh > start.log 2>&1
# Return the result files to MAC_RECEIPTS. Grade locally.
python3 "$t/metal_review.py" "$ROOT" "$MAC_RECEIPTS" 4060 5060 5070
```

Compare the prompt hash, full last-input score digest and every generated ID on both rows. A failure reports the first different choice using a one-based index. The check does not compare every intermediate score vector or test steering by an agent. Keep this result separate from the 15-turn verifier demonstration.
