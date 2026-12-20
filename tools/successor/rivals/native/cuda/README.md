# Private CUDA expert prototype

From WSL, run the following to archive local stock at 18e1bd7, apply the CPU and CUDA patches, compile both changed CUDA units and run the host arithmetic checks. The optional absolute path adds nine rows from each packed expert tensor.

```sh
bash ~/datum-gt/gt-successor/tools/successor/rivals/native/cuda/replay.sh \
    ~/datum-gt/work/r3pack/Qwen4-35B-A3B-Datum-GT.gguf
```

The output directory is printed at startup. The device test is compiled only. Its stage contains the checksum and a Linux x86-64 executable with static GGML, C++ and CUDA runtime libraries. It needs glibc 2.38 or newer and a compatible NVIDIA driver. On a separately authorized test machine, run from `build-private/stage` with `sha256sum -c SHA256SUMS`, then `./gt-check-device` for synthetic tests or `./gt-check-device /path/to/backbone.gguf` to include the same row samples. A successful run must print the device match count.

## Contract

- The input bank has already passed edition 3 block validation. Only contiguous GT1_XS and GT2_XS expert banks with 512 or 2048 columns are eligible for this CUDA MUL_MAT_ID path. I32 IDs select the banks. Activations and outputs are F32. Scale overrides and alternate precisions are unsupported.
- The graph still owns H64. The kernel receives the transformed input when the routed flag applies. Gate and up share the same vector. Down can consume a separate vector per selected expert. The router and shared expert remain outside this path. The GT4 table and H64 graph operation remain on CPU.
- Each thread block stages one quantized activation in shared memory. Warps read packed PT5 planes and compute one output row each. The operation retains LAW L-4 stripe order and L-5 explicit FMAs. No expanded weight bank is allocated.
- The host check exercises shared quantization and stripe arithmetic against Datum's scalar reference, including exact ties and threshold cases. The device harness invokes the CUDA launcher directly on GGML tensors. Hardware execution, full backend scheduling, performance and end-to-end parity remain unverified. The CPU-only model loader guard remains in force.

## First physical result

The separate 4060 Ti run of this launcher matched 5,862 scalar products against Datum CPU. These include 3,648 synthetic cases plus sampled rows from 32 GT1 and 91 GT2 tensors. The [device output](4060-device.log) covers the launcher only. Full model graph dispatch, speed, GT4 and H64 device operations still need work. The preceding compilation log records what the build machine checked.
