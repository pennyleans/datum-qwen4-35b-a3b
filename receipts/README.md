# Receipts

One file per machine, as `check.sh` wrote it (exact bytes).

| File | Machine | Source commit | Run |
|---|---|---|---|
| `mac-mini-m4-macos.json` | Mac mini M4, 24 GiB, macOS (Darwin 27.0.0), Apple clang 21.0.0, NEON, 1 thread | 9a0db18b (run from an archive of the tree, so the field in the file is empty) | 2026-12-10, 104 s with the real model |

The same machine, `sh ask.sh -e off -n 24 MODEL TABLE "The capital of France is"`: answer
`The capital of France is **Paris**.` (28 prompt tokens, 9 answer tokens), prompt ids
`96d5962fb12fda43c79e10d9547d6280084d9c091aea7c94b4aa06287cfffd03`, answer ids
`c10f55cddc64f5d1c102aec7e77d130f679c61ae970bc95eec97a3fcf76c9bb1`, logits digest
`3b52a239f0c010da928a6b8c75460b1274baa0f30e791bd68663516d42f49665`.
