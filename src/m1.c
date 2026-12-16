/* M1 harness: run every kernel of one backend on the fixtures and print one digest per kernel.
   usage: m1 FIXTURE_DIR [ref|avx2|neon|cuda] [--ptx FILE] [--time] [--quality] [--dump DIR] */
#include "df.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NVEC 64          /* activation vectors per kernel */
#define N_UP_IN 2048
#define N_UP_OUT 512
#define N_DN_IN 512
#define N_DN_OUT 2048
#define N_IDX_OUT 128
#define N_GATE_OUT 256

static void *load(const char *dir, const char *name, size_t want) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    void *p = malloc(want);
    if (!f || !p || fread(p, 1, want, f) != want) { fprintf(stderr, "m1: cannot read %s\n", path); exit(2); }
    fclose(f);
    return p;
}

/* Fixture activations: integers from xorshift64*, exact in binary32.
   Each value is the sum of four 22-bit draws, centered, times scale * 2^-23. */
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t draw(void) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return (uint32_t)((rng * 0x2545F4914F6CDD1Dull) >> 42);
}
static void gen(float *x, int n, float scale) {
    for (int i = 0; i < n; i++) {
        int32_t s = (int32_t)(draw() + draw() + draw() + draw()) - (1 << 23);
        x[i] = (float)s * (scale * 0x1p-23f);
    }
}

static double now(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static int do_time, do_quality;
static const char *dump_dir;

static void report(const char *name, const void *out, size_t bytes, double sec, long calls) {
    uint8_t h[32];
    char hex[65];
    df_sha256(out, bytes, h);
    df_hex(h, 32, hex);
    if (do_time) printf("%-14s %s  %9.2f us/call\n", name, hex, 1e6 * sec / (double)calls);
    else printf("%-14s %s\n", name, hex);
    if (dump_dir) {
        char path[1024];
        snprintf(path, sizeof path, "%s/%s.bin", dump_dir, name);
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(out, 1, bytes, f); fclose(f); }
    }
}

/* Error of a product against the decoded weights and unquantized activations in binary64.
   Not part of the law: it informs the choice between the two forms of L-5. */
static void quality(const char *name, const uint8_t *w, int bytes, void (*dec)(const uint8_t *, float *),
                    int n_in, int n_out, const float *x, const float *y) {
    int nb = n_in / DF_QK;
    float t[DF_QK];
    double se = 0, sr = 0, mx = 0;
    for (int r = 0; r < n_out; r++) {
        double acc = 0;
        for (int b = 0; b < nb; b++) {
            dec(w + (size_t)(r * nb + b) * bytes, t);
            for (int k = 0; k < DF_QK; k++) acc += (double)t[k] * (double)x[DF_QK * b + k];
        }
        double e = (double)y[r] - acc;
        se += e * e; sr += acc * acc;
        if (e < 0) e = -e;
        if (e > mx) mx = e;
    }
    printf("  quality %-12s rel rms %.3e  max abs %.3e\n", name, se > 0 ? sqrt(se / sr) : 0.0, mx);
}

int main(int argc, char **argv) {
    const df_kernels *K = &df_ref;
    const char *ptx = "ptx/df_kern.ptx";
    if (argc < 2) { fprintf(stderr, "usage: m1 FIXTURE_DIR [ref|avx2|neon|cuda] [--ptx FILE] [--time] [--quality] [--dump DIR]\n"); return 2; }
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--time")) do_time = 1;
        else if (!strcmp(argv[i], "--quality")) do_quality = 1;
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_dir = argv[++i];
        else if (!strcmp(argv[i], "ref")) K = &df_ref;
#ifdef DF_AVX2
        else if (!strcmp(argv[i], "avx2")) K = &df_avx2;
#endif
#ifdef DF_NEON
        else if (!strcmp(argv[i], "neon")) K = &df_neon;
#endif
#ifdef DF_CUDA
        else if (!strcmp(argv[i], "cuda")) K = &df_cuda;
        else if (!strcmp(argv[i], "--ptx") && i + 1 < argc) ptx = argv[++i];
#endif
#ifdef DF_METAL
        else if (!strcmp(argv[i], "metal")) K = &df_metal;
        else if ((!strcmp(argv[i], "--metal") || !strcmp(argv[i], "--ptx")) && i + 1 < argc) ptx = argv[++i];
#endif
        else { fprintf(stderr, "m1: unknown argument %s\n", argv[i]); return 2; }
    }
    const char *dir = argv[1];
    uint8_t *w_up = load(dir, "blk_0_ffn_up_exps_e7.iq4_xs", (size_t)N_UP_OUT * (N_UP_IN / DF_QK) * DF_IQ4XS_BYTES);
    uint8_t *w_dn = load(dir, "blk_0_ffn_down_exps_e7.q4_k", (size_t)N_DN_OUT * (N_DN_IN / DF_QK) * DF_Q4K_BYTES);
    uint16_t *w_idx = load(dir, "blk_11_indexer_k_proj.bf16", (size_t)N_IDX_OUT * N_UP_IN * 2);
    float *w_gate = load(dir, "blk_0_ffn_gate_inp.f32", (size_t)N_GATE_OUT * N_UP_IN * 4);

    float *x = malloc(sizeof(float) * NVEC * N_UP_IN), *h = malloc(sizeof(float) * NVEC * N_DN_IN);
    float *g = malloc(sizeof(float) * N_UP_IN);
    gen(x, NVEC * N_UP_IN, 4.0f);
    gen(h, NVEC * N_DN_IN, 2.0f);
    gen(g, N_UP_IN, 1.0f);
    for (int i = 0; i < N_UP_IN; i++) g[i] = g[i] + 1.0f;

    df_act a = {N_UP_IN, malloc(N_UP_IN), malloc(sizeof(float) * 8), malloc(sizeof(int32_t) * 64)};
    df_act ah = {N_DN_IN, malloc(N_DN_IN), malloc(sizeof(float) * 2), malloc(sizeof(int32_t) * 16)};
    float *y = malloc(sizeof(float) * NVEC * N_DN_OUT);
    int8_t *qall = malloc(NVEC * N_UP_IN);
    int reps = do_time ? 8 : 1;
    double t0;

#ifdef DF_CUDA
    if (K == &df_cuda) {
        char dev[128], hex[65];
        uint8_t sha[32];
        df_cuda_open(ptx, dev, sizeof dev, sha);
        df_hex(sha, 32, hex);
        printf("backend cuda, %s, ptx %s\n", dev, hex);
    } else
#endif
#ifdef DF_METAL
    if (K == &df_metal) {
        char dev[128], hex[65];
        uint8_t sha[32];
        const char *mpath = strcmp(ptx, "ptx/df_kern.ptx") ? ptx : "src/df_metal.metal";
        df_metal_open(mpath, dev, sizeof dev, sha);
        df_hex(sha, 32, hex);
        printf("backend metal, %s, metal %s\n", dev, hex);
    } else
#endif
    printf("backend %s\n", K->name);
    (void)ptx;

    t0 = now();
    for (int rp = 0; rp < reps; rp++)
        for (int v = 0; v < NVEC; v++) { K->act_quant(x + v * N_UP_IN, &a); memcpy(qall + v * N_UP_IN, a.q, N_UP_IN); }
    report("act_quant", qall, NVEC * N_UP_IN, now() - t0, (long)reps * NVEC);

    t0 = now();
    for (int rp = 0; rp < reps; rp++)
        for (int v = 0; v < NVEC; v++) { K->act_quant(x + v * N_UP_IN, &a); K->iq4xs_exact(w_up, N_UP_IN, N_UP_OUT, &a, y + v * N_UP_OUT); }
    report("iq4xs_exact", y, sizeof(float) * NVEC * N_UP_OUT, now() - t0, (long)reps * NVEC);
    if (do_quality) quality("iq4xs_exact", w_up, DF_IQ4XS_BYTES, df_iq4xs_decode, N_UP_IN, N_UP_OUT, x, y);

    t0 = now();
    for (int rp = 0; rp < reps; rp++)
        for (int v = 0; v < NVEC; v++) K->iq4xs_float(w_up, N_UP_IN, N_UP_OUT, x + v * N_UP_IN, y + v * N_UP_OUT);
    report("iq4xs_float", y, sizeof(float) * NVEC * N_UP_OUT, now() - t0, (long)reps * NVEC);
    if (do_quality) quality("iq4xs_float", w_up, DF_IQ4XS_BYTES, df_iq4xs_decode, N_UP_IN, N_UP_OUT, x, y);

    t0 = now();
    for (int rp = 0; rp < reps; rp++)
        for (int v = 0; v < NVEC; v++) { K->act_quant(h + v * N_DN_IN, &ah); K->q4k_exact(w_dn, N_DN_IN, N_DN_OUT, &ah, y + v * N_DN_OUT); }
    report("q4k_exact", y, sizeof(float) * NVEC * N_DN_OUT, now() - t0, (long)reps * NVEC);
    if (do_quality) quality("q4k_exact", w_dn, DF_Q4K_BYTES, df_q4k_decode, N_DN_IN, N_DN_OUT, h, y);

    t0 = now();
    for (int rp = 0; rp < reps; rp++)
        for (int v = 0; v < NVEC; v++) K->q4k_float(w_dn, N_DN_IN, N_DN_OUT, h + v * N_DN_IN, y + v * N_DN_OUT);
    report("q4k_float", y, sizeof(float) * NVEC * N_DN_OUT, now() - t0, (long)reps * NVEC);
    if (do_quality) quality("q4k_float", w_dn, DF_Q4K_BYTES, df_q4k_decode, N_DN_IN, N_DN_OUT, h, y);

    t0 = now();
    for (int rp = 0; rp < reps; rp++)
        for (int v = 0; v < NVEC; v++) K->bf16_matvec(w_idx, N_UP_IN, N_IDX_OUT, x + v * N_UP_IN, y + v * N_IDX_OUT);
    report("bf16_matvec", y, sizeof(float) * NVEC * N_IDX_OUT, now() - t0, (long)reps * NVEC);

    /* router: F32 product, then top 8 of 256 */
    int32_t *top = malloc(sizeof(int32_t) * NVEC * 8);
    t0 = now();
    for (int rp = 0; rp < reps; rp++)
        for (int v = 0; v < NVEC; v++) K->f32_matvec(w_gate, N_UP_IN, N_GATE_OUT, x + v * N_UP_IN, y + v * N_GATE_OUT);
    report("f32_matvec", y, sizeof(float) * NVEC * N_GATE_OUT, now() - t0, (long)reps * NVEC);
    for (int v = 0; v < NVEC; v++) K->topk(y + v * N_GATE_OUT, N_GATE_OUT, 8, top + v * 8);
    report("topk", top, sizeof(int32_t) * NVEC * 8, 0, 1);

    float *z = malloc(sizeof(float) * NVEC * N_GATE_OUT);
    t0 = now();
    for (int rp = 0; rp < reps; rp++)
        for (int v = 0; v < NVEC; v++) K->softmax(y + v * N_GATE_OUT, N_GATE_OUT, z + v * N_GATE_OUT);
    report("softmax", z, sizeof(float) * NVEC * N_GATE_OUT, now() - t0, (long)reps * NVEC);

    float *n = malloc(sizeof(float) * NVEC * N_UP_IN);
    t0 = now();
    for (int rp = 0; rp < reps; rp++)
        for (int v = 0; v < NVEC; v++) K->rmsnorm(x + v * N_UP_IN, g, N_UP_IN, 1e-6f, n + v * N_UP_IN);
    report("rmsnorm", n, sizeof(float) * NVEC * N_UP_IN, now() - t0, (long)reps * NVEC);

    /* exp over a spread of arguments, the tails included */
    float *ex = malloc(sizeof(float) * 4096), *ey = malloc(sizeof(float) * 4096);
    for (int i = 0; i < 4096; i++) ex[i] = -110.0f + (float)i * (200.0f / 4096.0f);
    t0 = now();
    for (int rp = 0; rp < reps; rp++) K->exp(ex, 4096, ey);
    report("exp", ey, sizeof(float) * 4096, now() - t0, (long)reps);
    return 0;
}
