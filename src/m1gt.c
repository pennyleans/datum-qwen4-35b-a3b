/* Edition 3 kernel digests (LAW.md L-2b, L-5b): one line per check, the same on every backend.
   fwht64     (1/8) H_64 on 1,024 vectors of 64 with mixed scales: subnormals, signed zeros, powers of two
   gt_decode  the four ternary block decoders on canonical blocks with edge scales (d = 0, subnormal d, 65504, ls -127 .. 127)
   gt1_exact  the exact product of DF_GT1_XS rows (64 x 2048) against 64 activation vectors, one with a zero block
   gt2_exact  the same for DF_GT2_XS
   usage: m1gt [ref|avx2|neon] */
#include "df.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng = 0x243F6A8885A308D3ull;
static uint32_t draw(void) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return (uint32_t)((rng * 0x2545F4914F6CDD1Dull) >> 32);
}
static float bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static void report(const char *name, const void *p, size_t n) {
    uint8_t h[32]; char hex[65];
    df_sha256(p, n, h); df_hex(h, 32, hex);
    printf("%-10s %s\n", name, hex);
}

/* A canonical block of a type: d from the edge list or random, ls in -127 .. 127, trits from PT5 codes. */
static void block(int type, uint8_t *b, int k) {
    static const uint16_t edge[] = {0x0000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0x7BFF, 0x1A3F};
    int n = (type == 1003 || type == 1004) ? 128 : 256, g = n / 32, nq = (n + 4) / 5;
    int two = type == 1002 || type == 1004, o = type == 1003 ? 2 : 4;
    uint16_t d = k < 7 ? edge[k] : (uint16_t)(0x1000 + draw() % 0x2000);
    memset(b, 0, (size_t)df_row_bytes(type, n));
    b[0] = (uint8_t)d; b[1] = (uint8_t)(d >> 8);
    for (int i = 0; i < g; i++) { int ls = (int)(draw() % 255) - 127; if (k == 7) ls = i % 2 ? 127 : -127; b[o + i] = (uint8_t)(int8_t)ls; }
    for (int p = 0; p < (two ? 2 : 1); p++) {
        uint8_t *q = b + o + g + p * nq;
        for (int i = 0; i < nq; i++) {
            int t[5], v = 0, m = 1;
            for (int s = 0; s < 5; s++) { t[s] = (5 * i + s < n) ? (int)(draw() % 3) - 1 : 0; if (k == 8) t[s] = 5 * i + s < n ? 1 : 0; }
            for (int s = 0; s < 5; s++) { v += t[s] * m; m *= 3; }
            q[i] = (uint8_t)(int8_t)v;
        }
    }
    if (df_gt_check(type, b)) { fprintf(stderr, "m1gt: made a block that is not canonical\n"); exit(2); }
}

int main(int argc, char **argv) {
    const df_kernels *K = &df_ref;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "ref")) K = &df_ref;
#ifdef DF_AVX2
        else if (!strcmp(argv[i], "avx2")) K = &df_avx2;
#endif
#ifdef DF_NEON
        else if (!strcmp(argv[i], "neon")) K = &df_neon;
#endif
        else { fprintf(stderr, "m1gt: backend %s is not in this build\n", argv[i]); return 2; }
    }
    printf("backend %s\n", K->name);

    /* fwht64: exponents from subnormal to 2^100, so no sum overflows */
    enum { NV = 1024 };
    float *x = (float *)malloc(sizeof(float) * NV * 64), *y = (float *)malloc(sizeof(float) * NV * 64);
    for (int v = 0; v < NV; v++)
        for (int i = 0; i < 64; i++) {
            uint32_t r = draw(), e = (uint32_t)(v % 4 == 0 ? 0 : v % 4 == 1 ? 1 + r % 20 : 100 + (r >> 8) % 127);
            uint32_t m = v % 8 == 5 ? 0 : (draw() & 0x7FFFFFu);
            x[64 * v + i] = bits(((r >> 31) << 31) | (e << 23) | m);
        }
    df_fwht64_f32(y, x, NV * 64);
    report("fwht64", y, sizeof(float) * NV * 64);

    /* decoders */
    static const int types[4] = {1001, 1002, 1003, 1004};
    size_t all = 0;
    float *dec = (float *)malloc(sizeof(float) * 4 * 64 * 256);
    for (int t = 0; t < 4; t++) {
        int n = t < 2 ? 256 : 128;
        uint8_t b[128];
        for (int k = 0; k < 64; k++) { block(types[t], b, k); df_row_decode(types[t], b, n, dec + all); all += (size_t)n; }
    }
    report("gt_decode", dec, sizeof(float) * all);

    /* exact products */
    enum { NI = 2048, NO = 64, NX = 64 };
    float *act = (float *)malloc(sizeof(float) * NI), *out = (float *)malloc(sizeof(float) * NO * NX);
    df_act32 a = {NI, (int8_t *)malloc(NI), (float *)malloc(sizeof(float) * NI / 32), (int32_t *)malloc(sizeof(int32_t) * NI / 32)};
    for (int t = 0; t < 2; t++) {
        size_t rb = df_row_bytes(types[t], NI);
        uint8_t *w = (uint8_t *)malloc(rb * NO);
        for (int r = 0; r < NO; r++) for (int b = 0; b < NI / 256; b++) block(types[t], w + rb * (size_t)r + (size_t)b * (rb / 8), 7 + (r * 8 + b) % 4);
        for (int v = 0; v < NX; v++) {
            for (int i = 0; i < NI; i++) {
                int32_t s = (int32_t)(draw() >> 8) - (1 << 23);
                act[i] = (float)s * (v % 3 == 0 ? 0x1p-23f : v % 3 == 1 ? 0x1p-40f : 0x1p-3f);
            }
            if (v == 1) for (int i = 0; i < 32; i++) act[64 + i] = 0.0f;
            K->act32(act, &a);
            K->int_matvec(types[t], w, NI, NO, &a, out + NO * v);
        }
        report(t ? "gt2_exact" : "gt1_exact", out, sizeof(float) * NO * NX);
        free(w);
    }
    return 0;
}
