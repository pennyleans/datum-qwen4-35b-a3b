#!/usr/bin/env bash
# Run from the private llama.cpp root. The only argument is a local Datum checkout.
set -euo pipefail
d=$(realpath "$1")
b=build-portable
mkdir -p "$b/stage"
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
    -DGGML_NATIVE=OFF -DGGML_CPU=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF \
    -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_F16C=ON -DGGML_FMA=ON \
    -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX512_VNNI=OFF \
    -DGGML_AVX_VNNI=OFF -DGGML_BMI2=OFF -DGGML_OPENMP=ON -DGGML_CCACHE=OFF \
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$b" --target llama -j3
cc -std=c17 -O2 -I"$d/src" -c "$d/src/sha256.c" -o "$b/hash.o"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -static -fopenmp -Iinclude -Iggml/include -I"$d/src" \
    "$b/gt-native.cpp" "$b/hash.o" -Wl,--start-group "$b/src/libllama.a" \
    "$b/ggml/src/libggml.a" "$b/ggml/src/libggml-cpu.a" "$b/ggml/src/libggml-base.a" \
    -Wl,--end-group -lpthread -ldl -lm -o "$b/stage/gt-native"
cc -std=c17 -O3 -static -ffp-contract=off -I"$d/src" -DDF_AVX2 -DDF_LIVE_TRACE -mavx2 -mfma -fopenmp \
    "$d/tools/successor/probe.c" "$d/src/"{df_model,df_gguf,df_math,df_trig,df_common,df_ref,sha256,df_avx2}.c \
    -lm -o "$b/stage/gt-datum"
file "$b/stage/"gt-*
cp "$b/launch.sh" "$b/stage/run"
cp "$b/launch.sh" "$b/stage/run-datum"
chmod +x "$b/stage/run" "$b/stage/run-datum"
printf '5 -2 760 6511 314 9338 369\n' > "$b/stage/prompt.ids"
printf '8 -2 99 499 112 105 61 242 318 222\n' > "$b/stage/tiny.ids"
(cd "$b/stage"; sha256sum gt-native gt-datum run run-datum prompt.ids tiny.ids > SHA256SUMS)
