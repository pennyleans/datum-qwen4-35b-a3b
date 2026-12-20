#!/usr/bin/env bash
# Run only in an independent archive with the private CPU patch applied.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export PATH=/usr/local/cuda-13.0/bin:$PATH
cmake -S . -B build-private -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
    '-DCMAKE_CUDA_ARCHITECTURES=89-real;120-real' -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DGGML_CUDA_CCCL_VERSION= \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF
cmake --build build-private --target ggml-base -j3
