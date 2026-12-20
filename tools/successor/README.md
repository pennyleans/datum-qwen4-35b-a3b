# Can a smaller Datum GT keep its answers?

Private experiment, 20 December 2026. Keep the GT1 preview at `aa84eaf` and its original weights intact. The successor has separate CUDA prefill and decode prototypes. A full checkpoint and physical 16 GB runs are still pending.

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

Use `run.py ... read` and `grade.py TOK GT1 WORK/read OUT/read.jsonl SCORED.json` for function names. Use `run.py ... december` then `audit.py judge TOK GT1 WORK/december/manifest.json OUT/december.jsonl IMAGE@sha256:DIGEST` on an isolated machine with a preloaded Python image and GNU timeout. The SWE export excludes solutions, hints and tests. Use identical agents, tool limits and fresh base checkouts. Submit patches to an isolated upstream judge. No contest or SWE score has been recorded.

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

[QuIP#](https://arxiv.org/abs/2402.04396) motivated testing vector quantization. The prototype uses Datum's 64-value transform and a learned 4 KiB table of 1,024 four-byte vectors. One 256-weight block uses a 12-byte header, 64 low bytes and 16 bytes of high pairs. Fit on samples from layers 12 and 18. Compare on 393,216 weights from layers 24 and 30. No activation calibration or full checkpoint yet.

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

The 9-bit choice saves 2,280 MiB in block storage before the 2 KiB table. GT1's 30 three-level projections grow by 20 MiB each and 90 nine-level projections shrink by 32 MiB each. This leaves more precision in the coarsest layers. GT1's calibrated weights minimize output error on activations and can trade higher weight error for better answers. Use the direct rounding row for the closest comparison here. Measure real activations next.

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
