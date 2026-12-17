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
| `dg2.json` | DG-2 and G2: Datum-GT and Datum-GT-Lite packed from all 41 layers with the GT4_E128 n-gram table; the check prompt in steps, with MTP drafts (D 3), on the CPU and the card, all four digests equal per model | | cpu + card | NVIDIA GeForce RTX 3090 Ti |
