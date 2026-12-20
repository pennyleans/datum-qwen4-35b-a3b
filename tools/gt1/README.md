# GT1 private release build

These scripts stage a candidate. They do not create a tag, publish a model or upload a binary. The working name `gt1-rc1` is local. Check the tag and the archive URLs before distribution.

## Build

Use Linux x86-64 with GCC, OpenMP and Clang 18 for the Linux build. Cross-compile Windows with Ubuntu 24.04's GCC 13 POSIX MinGW toolchain. GCC 16.2 emitted an unaligned stack spill in AVX2 softmax in a native Windows build. Use an Apple silicon Mac with Command Line Tools for Metal and NEON.

```sh
sh tools/gt1/build.sh /tmp/gt1-linux
sh tools/gt1/build-windows.sh /tmp/gt1-win
# On the Mac
sh tools/gt1/build.sh /tmp/gt1-mac
```

Move the three directories onto the packaging machine. The Windows build collects the MinGW and GCC notices in `gt1-win/licenses`. On Linux the package requires glibc 2.34 or newer, AVX2, FMA and libgomp. Both x64 builds require AVX2 and FMA even on CUDA. The macOS build targets arm64 macOS 14 and newer. Test older systems before advertising minimum versions.

```sh
python3 tools/gt1/package.py --linux /tmp/gt1-linux --windows /tmp/gt1-win --mac /tmp/gt1-mac --out /tmp/gt1-download
```

The packer only includes the listed runtime files. Both installers embed the archive digests. Publish the checksums separately after signing. Until approval, use the private local archives beside the scripts.

## Try an archive

From the download folder use `sh install.sh --install-only` or `.\install.ps1 -InstallOnly` in PowerShell. Omit the install-only flag to fetch both files and open chat. The Windows server stays resident and has no disk stash or timed idle unload. Unix supports both features. No system-wide PATH changes are made.

- Linux and macOS put a symlink at `~/.local/bin/datum`. Set `DATUM_BIN` or `DATUM_HOME` to change the destinations.
- Windows installs `datum.cmd` under `%LOCALAPPDATA%\Programs\Datum\gt1-rc1` by default. The installer puts this directory on the current shell's PATH.
- The first run downloads both DPF files into `~/.cache/datum/Qwen4-35B-A3B-GT1`. Set `DATUM_MODELS` to a directory that already contains them. The two SHA-256 pins in DIGESTS are authoritative.
- Set `DATUM_HF_CLI=1` to use the official authenticated Hub client for private downloads. Otherwise the launcher uses curl over HTTPS. Set `HF_HUB_OFFLINE=1` to refuse new downloads.
- `pull` and `verify` always rehash. Chat and serve reuse the digest marker until the file changes. Use `verify` for a fresh check of both files and every logit of the binary32 reference.

```sh
datum pull -hf i64systems/Qwen4-35B-A3B-GT1
datum verify
datum chat --cpu
datum serve -hf i64systems/Qwen4-35B-A3B-GT1 --port 8080
datum serve --kv 8 --ctx 16384 --port 8080
datum replay answer.json
```

The int8 cache is opt-in and can change the answer. The optional vision tower is a separate download. No weights or credentials are bundled.

## Compare performance

Run `tools/gt1/benchmark.sh` from the extracted Linux bundle on a dedicated GPU with both DPF files in `DATUM_MODELS`. It verifies both files, 32 full vocabulary rows and 256 greedy IDs. It times the `m3` engine with an explicit prefill batch. Chat and serve select their own working memory limits. Their end-to-end latency includes additional work.

For a separate long-context stress test, use the pinned `ctx.ids` from the private receipts. It contains 65,536 tokens of `src/df_fwd.cu` followed by its first 32,513 tokens. SHA-256 is `2609995640a5f4ca6a1ad79c856997bf0bdef04003ae632e639d5ab6dc549ea8`. This checks 98,049 input tokens and 255 steps in a 98,304-position window. A successful allocation or a short API call alone cannot pass it.

```sh
m="$DATUM_MODELS/Qwen4-35B-A3B-GT1"
libexec/m3 --ctx 98304 --ids ctx.ids --ptx libexec/df_cache.ptx --kv 8 --prefill --last --batch 128 --pick-card --greedy 255 "$m.dpf" "$m-engram.dpf"
libexec/m3 --ctx 98304 --ids ctx.ids --metal libexec/df_metal.metal --kv 8 --prefill --last --batch 256 --greedy 255 "$m.dpf" "$m-engram.dpf"
```

Copy raw receipts into a directory per host, with `results/` and a SHA256SUMS for every file. Use `python3 tools/gt1/report.py RECEIPTS HOST...`. Preserve failures and reduced batch sizes alongside the successful runs.
