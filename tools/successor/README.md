# Can a smaller Datum GT keep its answers?

Private experiment, 20 December 2026. Keep the GT1 preview at `aa84eaf` and its original weights intact. The successor has a laboratory projection. A full checkpoint and physical 16 GB runs are still pending.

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
