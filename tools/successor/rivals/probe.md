# Private stock Qwen4 probe

The runner links an unchanged llama.cpp at 18e1bd7e513971330432b4d0f5b217cf5237dbc1. The placement and memory queries use that revision's staging header in src. Keep this folder out of upstream changes.

## Build on Linux

From the source root, set B to a separate build directory. Use GGML_CUDA=OFF and a fresh B for CPU tests.

~~~sh
B=build-gt-cuda
cmake -S . -B "$B" -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DGGML_BACKEND_DL=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$B" --target llama -j3
g++ -O3 -std=c++17 -Iinclude -Iggml/include -Ivendor/hash private/stock-probe.cpp \
  vendor/hash/sha256/sha256.c -L"$B/bin" -Wl,-rpath,'$ORIGIN' -lllama -lggml -lggml-base \
  -o "$B/bin/stock-probe"
~~~

## Run

~~~text
stock-probe pieces MODEL [TABLE]
stock-probe cpu|cuda 0|8 CTX BATCH STOP1 STOP2 0 MODEL [TABLE]
~~~

Use the first backbone shard as MODEL and its separate engram as TABLE. Omit TABLE for embedded weights. The pieces command emits a hex line for each token, including special tokens, for byte comparison with Datum's "tok MODEL pieces 1". This checks the ID-to-byte mapping. STOCK_TEXT_DIR optionally checks raw prompt tokenization against 0.txt, 1.txt, etc. It parses special tokens without adding BOS or EOS. For prompts constructed by splicing ID arrays, use the pieces comparison and prompt hashes.

Use a single visible CUDA device. Mode 8 sets both K and V to q8_0. Mode 0 selects f16 explicitly. Flash attention is on. The following example uses 131072 input tokens and 256 generated tokens with 131328 allocated positions. In bash, set MODEL and optionally TABLE, then run with fresh output paths.

~~~sh
export CUDA_VISIBLE_DEVICES=0 STOCK_THREADS=4 STOCK_UBATCH=512
cmd=("$B/bin/stock-probe" cuda 8 131328 2048 248046 248044 0 "$MODEL")
if test -n "$TABLE"; then cmd+=("$TABLE"); fi
STOCK_FIT_MIB=512 "${cmd[@]}" > fit.json 2> fit.log
N=$(python3 -c 'import json; print(json.load(open("fit.json"))["cpu_moe"])')
STOCK_CPU_MOE="$N" "${cmd[@]}" < prompts.ids > rows.jsonl 2> run.log
~~~

Use a shell that stops on errors. STOCK_FIT_MIB is a projection-only binary search over whole CPU expert layer prefixes. It uses stock no_alloc memory accounting and a fixed free-device-memory margin in MiB. Context, batch and ubatch stay fixed. STOCK_ESTIMATE=1 projects one manual prefix. Neither projection tests available host RAM or the actual CUDA allocation. Record failed runs, increase the prefix if needed, then reuse the successful STOCK_CPU_MOE per host, model and depth. The default is zero, requesting all eligible layers on CUDA. The lazy mapped engram and input embedding stay on the host. STOCK_THREADS defaults to 4 and STOCK_UBATCH to 512 capped at BATCH.

## Wire format and timing

Input rows contain prompt length, signed generation budget, then that many decimal token IDs separated by whitespace. A positive budget includes the first of the two stop IDs. A negative budget forces the full length, even past EOS. Zero is unsupported. Prompt length plus absolute budget minus one must fit CTX. Send a warmup as the first row and exclude it by index. All rows share a loaded model and context. Each row clears the cache and starts at position zero.

Output is one flushed JSON line per complete row. Reject the trial if the process exits nonzero. Keep stderr for device, model, KV, offload, buffer and error logs.

- prompt and last hash the prompt int32 array and final prompt float32 logits with SHA-256 in native byte order on the little-endian benchmark machines.
- prefill_s and ttft_s measure from cache clear through the first synchronized greedy selection and logit hash. They exclude model load, input parsing, optional text verification and output serialization. Prompt throughput is n / prefill_s.
- decode_s covers the remaining synchronized greedy steps. Use decode_tokens / decode_s, where decode_tokens is the number of generated IDs minus one. Omit throughput when it is zero.
- rss_kib samples Linux process VmRSS at row end. peak_rss_kib is VmHWM over that process lifetime. device_bytes sums the library-reported CUDA model, context and compute buffers. Measure total VRAM separately. Host projections include lazy mapped bytes.
- loss_sum and hits are zero for these generation-only rows. No draft model or speculative sampling is enabled.

## CPU smoke test

Use the CPU build. The fixture reuses pinned test metadata with four synthetic Qwen4 MoE layers, generated weights and a PLE table. No download is needed.

~~~sh
B=build-gt-cpu
g++ -O1 -ffunction-sections -fdata-sections -Wl,--gc-sections -std=c++17 \
  -Iinclude -Iggml/include -Icommon -Ivendor -Isrc private/fixture.cpp \
  -L"$B/bin" -Wl,-rpath,'$ORIGIN' -lllama -lggml -lggml-base -o "$B/bin/fixture"
(cd "$B" && python3 ../private/test_probe.py)
~~~
