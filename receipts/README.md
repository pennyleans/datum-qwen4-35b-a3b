# Receipts

One file per run, as `check.sh`, `speed.sh`, `g0.sh` and `dg2.sh` wrote it (exact bytes); each receipt records its `source_commit`.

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
| `r3/grade-r3.json` · `r3/grade-stock-he-mbpp.json` · `r3/grade-stock-lcb.json` | G3: HumanEval+, MBPP+ and LiveCodeBench grades per task, rebuilt Datum-GT and stock, from `tools/g3_modal.py` | | | |
| `speed-gt-3090ti.json` | speed, `speed_gt.sh`: the rebuilt Datum-GT against stock, this runtime on both, with the GT4_E128 table (WSL; stock loads over a Windows drive, so its runs vary) | | | NVIDIA GeForce RTX 3090 Ti |
| `dp3-check3.json` · `dp3-scrub-selftest.json` · `dp3-scrub-curricula.json` · `dp3-ratchet-selftest.json` · `dp3-py-gen.json` · `dp3-cint-gen.json` | DP-3, `tools/pod_check3.sh` at 543aa07 (202 s): gate 1, 18,480 of 18,480 gated planted HumanEval(+) and MBPP(+) items caught, LiveCodeBench not indexed (fails closed, so gate 1 fails for it); gate 2, the five sets made again from their seeds give the same bytes (1,422 cint and 2,317 Python trajectories, cint-bench-64, Dev-Ratchet-256, Guard-128), scrub 0 hits, clean-partial without LiveCodeBench; gate 3, planted pods 18 of 18. The sets stay in WORK, outside git; these hold counts and digests. Digest-sealed, not key-signed | | cpu, 4 cores | |
