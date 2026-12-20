#pragma once
#include "attention.cuh"

namespace read_v {
// Eight warps follow the same chronological stripes as attention_values.
// Each block reads one contiguous group of 32 Q4 columns. Adjacent heads
// within a KV group share the decoded value in a register.
template<int Heads>
__global__ void values(float *__restrict__ out, const float *__restrict__ scores,
                       const Block4 *__restrict__ blocks, int start, int stride) {
    static_assert(16 % Heads == 0);
    constexpr int groups = D / 32;
    const int lane = threadIdx.x & 31, stripe = threadIdx.x >> 5;
    const int tile = blockIdx.x % groups;
    const int row = (blockIdx.x / groups) * Heads;
    const int last = start + row / 32;
    const int group = K / 32 + ((row & 31) / 16) * groups + tile;
    float a[Heads] = {};
    // Independent loads may overlap. Each individual sum still visits
    // stripe, stripe+8, stripe+16, ... in that exact order.
    #pragma unroll 8
    for (int j = stripe; j <= last; j += 8) {
        const Block4 &block = blocks[j * 16 + group];
        const int code = (block.bytes[lane >> 1] >> ((lane & 1) * 4)) & 15;
        const float v = (float(code) + __half2float(block.o)) * __half2float(block.s);
        #pragma unroll
        for (int h = 0; h < Heads; ++h)
            a[h] = fmaf(v, scores[(row + h) * stride + j], a[h]);
    }
    __shared__ float sums[Heads][8][32];
    #pragma unroll
    for (int h = 0; h < Heads; ++h) sums[h][stripe][lane] = a[h];
    __syncthreads();
    if (stripe < Heads) {
        const auto &s = sums[stripe];
        const float l = (s[0][lane] + s[4][lane]) + (s[2][lane] + s[6][lane]);
        const float g = (s[1][lane] + s[5][lane]) + (s[3][lane] + s[7][lane]);
        out[(row + stripe) * D + tile * 32 + lane] = l + g;
    }
}

template<int Heads>
inline void launch(float *out, const float *scores, Cache c, int start, int stride, int rows) {
    static_assert(Heads >= 1 && Heads <= 8);
    values<Heads><<<rows / Heads * (D / 32), 256>>>(out, scores, c.global, start, stride);
}
} // namespace read_v

// Keep the ordinary ring-cache path. For global decode prioritize block
// count. With several queries we can reuse V while keeping >=128 blocks.
inline void fast_values(float *out, const float *scores, Cache c, int start, int stride, int rows) {
    if (c.local || (rows & 31))
        attention_values<<<rows,256>>>(out, scores, c, start, stride);
    else if (rows >= 256) read_v::launch<8>(out, scores, c, start, stride, rows);
    else if (rows >= 128) read_v::launch<4>(out, scores, c, start, stride, rows);
    else if (rows >= 64) read_v::launch<2>(out, scores, c, start, stride, rows);
    else read_v::launch<1>(out, scores, c, start, stride, rows);
}
