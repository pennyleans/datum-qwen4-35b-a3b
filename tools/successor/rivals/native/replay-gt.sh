#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
d=$HOME/datum-gt/gt-successor
git rev-parse HEAD
git -C "$d" rev-parse HEAD
bash tests/test-datum-gt.sh "$d" ~/datum-gt/work/{r3pack/Qwen4-35B-A3B-Datum-GT.gguf,dg2/Qwen4-35B-A3B-engram-GT4.gguf_file}
g++ -std=c++17 -O2 -Iggml/include tests/test-quantize-fns.cpp -Lbuild-gt/bin -Wl,-rpath,$PWD/build-gt/bin -lggml-cpu -lggml-base -o build-gt/test-quantize-fns
set -e
g++ -std=c++17 -O2 -Iggml/include tests/test-gguf.cpp -Lbuild-gt/bin -Wl,-rpath,$PWD/build-gt/bin -lggml -lggml-cpu -lggml-base -o build-gt/test-gguf
cd build-gt; export OMP_NUM_THREADS=3
for seed in 497 193 1300; do ./test-gguf "$seed" >"gguf-$seed.log" 2>&1; tail -2 "gguf-$seed.log"; done
./test-quantize-fns >quant.log
echo 'quant pass'
make -f src/CMakeFiles/llama.dir/build.make src/CMakeFiles/llama.dir/llama-model-loader.cpp.o -j3
