# Receipts

One file per run, as `check.sh`, `speed.sh`, `speed_gt.sh`, `g0.sh`, `dg2.sh` and `tools/g3_modal.py` wrote it (exact bytes); each receipt records its `source_commit`. Commands name the neutral paths the runs used (`/x`, `/y`, `/tmp/x`, `/tmp/y`), not a user's folders.

The r3 and `speed-gt-3090ti.json` receipts name the files by their build names, `Qwen4-35B-A3B-Datum-GT.gguf` and `Qwen4-35B-A3B-engram-GT4.gguf_file`: the same bytes as the release files `Qwen4-35B-A3B-GT1.dpf` (`72538268`) and `Qwen4-35B-A3B-GT1-engram.dpf` (`c7810a76`).

| Receipt | System | Compiler | Path | Card |
|---|---|---|---|---|
| `mac-mini-m4-linux-arm64.json` | Linux aarch64 | gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 | neon, 10 thread(s) |  |
| `mac-mini-m4-macos.json` | Darwin arm64 | Apple clang version 21.0.0 (clang-2100.4.1.1) | neon, 1 thread(s) |  |
| `mac-mini-m4-metal.json` | Darwin arm64 | Apple clang version 21.0.0 (clang-2100.5.3.3) | neon + metal, 1 thread(s) | Apple M4 |
| `mac-mini-m4-metal-gt.json` | Darwin arm64, edition 3 at f8c95d0 (G2 Apple leg; the eight model runs that match `dg2.json` are listed in PR 7) | Apple clang version 21.0.0 (clang-2100.5.3.3) | neon + metal, 1 thread(s) | Apple M4 |
| `pc-wsl-3090ti.json` | Linux x86_64 | gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 | avx2, 24 thread(s) | NVIDIA GeForce RTX 3090 Ti |
| `speed-3090ti.json` | speed, side by side with stock | | | NVIDIA GeForce RTX 3090 Ti |
| `g0-p1.json` | G0 on the calibration text, 4,565 positions | | cpu | |
| `g0-heldout.json` | G0 on the held-out text, 49,128 positions: layers 0 and 1, the n-gram table as GT1, GT2 and GT4_E128, two probes | | card | NVIDIA GeForce RTX 3090 Ti |
| `dg2.json` | DG-2 and G2, first build: Datum-GT (13.0 GB, since rebuilt) and Datum-GT-Lite packed from all 41 layers with the GT4_E128 n-gram table; the check prompt in steps, with MTP drafts (D 3), on the CPU and the card, all four digests equal per model | | cpu + card | NVIDIA GeForce RTX 3090 Ti |
| `r3/pack-dg2-eff9508.json` | DG-2 and G2, the rebuilt Datum-GT (15,730,581,824 B): GT2_XS gate and up in layers 10 to 34, GT1_XS in the rest; the check prompt on the CPU and the card, with and without MTP drafts (D 3), one digest | | cpu + card | |
| `r3/heldout-nll.npz` · `r3/heldout-nll-stock.npz` | G3: NLL at each of the 49,128 held-out positions of `g0-heldout.json`, rebuilt Datum-GT (GT4_E128 table) and stock (stock table) | | card | |
| `r3/heldout-bf16.json` | the same 49,128 held-out positions scored by the upstream BF16 checkpoint (`tools/heldout_bf16.py` at bd001c3, transformers 5.27.1, each sequence alone): BF16 0.9304, stock +0.0040, rebuilt Datum-GT +0.0334, with standard errors over positions and over sequences. A record for the Mods' fidelity target, not a law digest | | card | NVIDIA H200 |
| `r3/grade-r3.json` · `r3/grade-stock-he-mbpp.json` · `r3/grade-stock-lcb.json` | G3: HumanEval+, MBPP+ and LiveCodeBench grades per task, rebuilt Datum-GT and stock, from `tools/g3_modal.py` | | | |
| `speed-gt-3090ti.json` | speed, `speed_gt.sh`: the rebuilt Datum-GT against stock, this runtime on both, with the GT4_E128 table (WSL; stock loads over a Windows drive, so its runs vary) | | | NVIDIA GeForce RTX 3090 Ti |
| `speed-gt-m4.json` | speed, `speed_gt.sh` on Metal: the rebuilt Datum-GT against stock, this runtime on both, with the GT4_E128 table, one round each; on 24 GB stock keeps 11 expert layers outside GPU memory and stages their active experts each step, the GT file spills none | Apple clang 21.0.0 | metal | Apple M4 |
| `mods/gt1-dev/omni-dev.grade.json` · `mods/gt1-dev/math-dev.grade.json` · `mods/gt1-dev/gpqa-dev.grade.json` | the Mods' base: Qwen4-35B-A3B-GT1 with thinking on (`tools/think.sh` at 5521ba5, GPQA at 31ee223: temperature 0.6, one seed a prompt, at most 8,192 ids) on the dev slices of `tools/think.py` (AA-Omniscience-Public 60 of 600, MATH-500 50 of 500, GPQA-Diamond 50 of 198), judged and graded by `tools/think.py`; per task the grade and think ids. Written out from the run's report in `think.py`'s layout | | card | NVIDIA GeForce RTX 3090 Ti |
| `mods/think-budget/cut3000/*.grade.json` · `mods/think-budget/cut1500/*.grade.json` · `mods/think-budget/more16k/*.grade.json` | think budgets on the Mods' base, paired with `mods/gt1-dev` (the same answers, prompts and seeds; `tools/think_more.sh` at 65abd51, one load a leg): cut3000 and cut1500 close the thinking of every answer that thought longer than 3,000 or 1,500 ids after its first 3,000 or 1,500 and draw at most 1,024 answer ids; more16k draws 8,192 more ids for each answer cut at 8,192. Judged and graded by `tools/think.py`. GPQA 46, 43 and 41 of 50 (base 39); MATH 0.96, 0.98, 0.96 (base 0.96); Omniscience AA points 6.17, 6.06, 6.48 (base 6.48) | | card | NVIDIA GeForce RTX 3090 Ti |
