#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
test "$(git -C stock rev-parse HEAD)" = 18e1bd7e513971330432b4d0f5b217cf5237dbc1
cmake -S stock -B cuda -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=ON \
    '-DCMAKE_CUDA_ARCHITECTURES=89-real;120-real' -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=ON
cmake --build cuda --target llama llama-server -j5
