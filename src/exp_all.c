/* Compare exp of a backend with the scalar reference over all 2^32 binary32 inputs, bit for bit.
   usage: exp_all [PTX]   (built with -DDF_AVX2, -DDF_NEON or -DDF_CUDA; prints the count of differing inputs) */
#include "df.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    enum { N = 1 << 20 };
    static float x[N], a[N], b[N];
    uint64_t bad = 0;
    uint8_t h[32], acc[64] = {0};
    char hex[65];
    const char *who;
    (void)argc; (void)argv;
#if defined(DF_CUDA)
    char dev[128];
    df_cuda_open(argc > 1 ? argv[1] : "ptx/df_kern.ptx", dev, sizeof dev, h);
    who = dev;
#elif defined(DF_AVX2)
    who = "avx2";
#elif defined(DF_NEON)
    who = "neon";
#else
    puts("exp_all: built without DF_AVX2, DF_NEON or DF_CUDA");
    return 2;
#endif
    for (uint64_t base = 0; base < (1ull << 32); base += N) {
        for (uint32_t i = 0; i < N; i++) { uint32_t u = (uint32_t)base + i; memcpy(&x[i], &u, 4); }
        df_ref.exp(x, N, a);
#if defined(DF_CUDA)
        df_cuda_exp_bits((uint32_t)base, N, b);
#elif defined(DF_AVX2)
        df_avx2.exp(x, N, b);
#elif defined(DF_NEON)
        df_neon.exp(x, N, b);
#endif
        if (memcmp(a, b, sizeof a))
            for (uint32_t i = 0; i < N; i++) bad += memcmp(&a[i], &b[i], 4) != 0;
        for (uint32_t c = 0; c < N; c += 1 << 16) {   /* chain: h = sha(h || sha(chunk of 2^16)) */
            df_sha256(a + c, sizeof(float) << 16, acc + 32);
            df_sha256(acc, 64, h);
            memcpy(acc, h, 32);
        }
    }
    df_hex(acc, 32, hex);
    printf("exp_all: %s vs ref, 4294967296 inputs, %llu differ, ref chain digest %s\n", who, (unsigned long long)bad, hex);
    return bad != 0;
}
