/* M3 probe: time two reduction orders on the card at real layer shapes (src/probe_kern.cu).
 * Each case checks the card's bytes against the same order computed on the host, then times
 * launches one at a time (latency) and queued with one wait at the end (throughput).
 * Weights and activations stay on the card; nothing is copied per launch.
 * Then the cost of a launch itself: an empty kernel queued, the same as nodes of a graph, and
 * one persistent launch whose blocks pass stage boundaries together (p_barrier).
 * With "read" as the third argument: only the read-rate table (p_read), what reads of card
 * memory cost by width, by reads in flight and by number of warps.
 * With "batch" and ptx/probe_batch.ptx: products per second when a launch serves P positions (batch_rate).
 * With "mma" and ptx/probe_mma.ptx: the integer tensor-core instruction, layout derived from the card (mma_rate).
 * With "fmma" and ptx/probe_fmma.ptx: the float tensor-core instructions against host sums in candidate orders (fmma_probe).
 * usage: m3_probe ptx/probe.ptx [REPS] [read|fold|regs|batch|mma|cal]   (regs takes any PTX file of the lane)
 * build: cc -std=c17 -O2 -ffp-contract=off -DDF_CUDA -Isrc src/m3_probe.c src/df_common.c src/df_ref.c src/sha256.c -ldl -lm */
#define _CRT_SECURE_NO_WARNINGS 1
#define DF_CARD 1
#define DF_GRAPH 1
#include "df_cuda.c"
#include <math.h>
#include <time.h>

static double now(void) { struct timespec t; timespec_get(&t, TIME_UTC); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static float rndf(void) { return (float)((int)(rnd() % 2001) - 1000) / 1000.0f; }

static float tree32(float *p) {
    for (int h = 16; h >= 1; h /= 2) for (int j = 0; j < h; j++) p[j] = p[j] + p[j + h];
    return p[0];
}
/* host reference of one row in both orders, weights already decoded */
static float row_chain(const float *w, const float *x, int n) { float a = 0.0f; for (int k = 0; k < n; k++) a = fmaf(w[k], x[k], a); return a; }
static float row_stripe(const float *w, const float *x, int n) {
    float p[32] = {0};
    for (int k = 0; k < n; k++) p[k & 31] = fmaf(w[k], x[k], p[k & 31]);
    return tree32(p);
}

static void one(const char *label, const char *kname, int stripe, cu_ptr W, cu_ptr X, cu_ptr Y, int arg, int n_in, int n_out,
                const float *wdec, const float *x, int reps) {
    void *fn = function(kname), *p[] = {&W, &X, &Y, &arg, &n_out};
    unsigned bx = stripe ? 256 : 128, threads = (unsigned)n_out * (stripe ? 32u : 1u), gx = (threads + bx - 1) / bx;
    float *y = (float *)malloc(sizeof(float) * (size_t)n_out);
    launch(fn, gx, bx, p);
    dtoh(y, Y, 4 * (size_t)n_out);
    int same = 0;
    for (int r = 0; r < n_out; r++) {
        float h = stripe ? row_stripe(wdec + (size_t)r * n_in, x, n_in) : row_chain(wdec + (size_t)r * n_in, x, n_in);
        same += !memcmp(&h, &y[r], 4);
    }
    double t0 = now();
    for (int i = 0; i < reps; i++) launch(fn, gx, bx, p);
    double lat = (now() - t0) / reps;
    t0 = now();
    for (int i = 0; i < reps; i++) { int r = cu.launch(fn, gx, 1, 1, bx, 1, 1, 0, NULL, p, NULL); if (r) refuse("cuLaunchKernel", r); }
    { int r = cu.sync(); if (r) refuse("cuCtxSynchronize", r); }
    double thr = (now() - t0) / reps;
    printf("%-22s %-15s %6d of %6d rows equal  %9.1f us/launch  %9.1f us queued  %7.2f G weights/s\n",
           label, kname, same, n_out, lat * 1e6, thr * 1e6, (double)n_in * n_out / thr * 1e-9);
    free(y);
}

static void case_iq4xs(const char *label, int n_in, int n_out, int reps) {
    int nb = n_in / 256;
    size_t bytes = (size_t)n_out * nb * DF_IQ4XS_BYTES;
    uint8_t *w = (uint8_t *)malloc(bytes);
    float *dec = (float *)malloc(sizeof(float) * (size_t)n_in * n_out), *x = (float *)malloc(sizeof(float) * (size_t)n_in);
    for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t)rnd();
    for (size_t b = 0; b < (size_t)n_out * nb; b++) { w[b * DF_IQ4XS_BYTES] = (uint8_t)rnd(); w[b * DF_IQ4XS_BYTES + 1] = 0x20; }  /* scale near 2^-7 */
    for (size_t b = 0; b < (size_t)n_out * nb; b++) df_iq4xs_decode(w + b * DF_IQ4XS_BYTES, dec + b * 256);
    for (int k = 0; k < n_in; k++) x[k] = rndf();
    cu_ptr W = dev_alloc(bytes), X = dev_alloc(4 * (size_t)n_in), Y = dev_alloc(4 * (size_t)n_out);
    htod(W, w, bytes); htod(X, x, 4 * (size_t)n_in);
    one(label, "p_iq4xs_chain", 0, W, X, Y, nb, n_in, n_out, dec, x, reps);
    one(label, "p_iq4xs_stripe", 1, W, X, Y, nb, n_in, n_out, dec, x, reps);
    free(w); free(dec); free(x);
}

static void case_f32(const char *label, int n_in, int n_out, int reps) {
    size_t n = (size_t)n_in * n_out;
    float *w = (float *)malloc(sizeof(float) * n), *x = (float *)malloc(sizeof(float) * (size_t)n_in);
    for (size_t i = 0; i < n; i++) w[i] = rndf() * 0.03125f;
    for (int k = 0; k < n_in; k++) x[k] = rndf();
    cu_ptr W = dev_alloc(4 * n), X = dev_alloc(4 * (size_t)n_in), Y = dev_alloc(4 * (size_t)n_out);
    htod(W, w, 4 * n); htod(X, x, 4 * (size_t)n_in);
    one(label, "p_f32_chain", 0, W, X, Y, n_in, n_in, n_out, w, x, reps);
    one(label, "p_f32_stripe", 1, W, X, Y, n_in, n_in, n_out, w, x, reps);
    free(w); free(x);
}
static void launch_cost(int reps) {
    void *nop = function("p_nop"), *bar = function("p_barrier");
    size_t fr = 0, tot = 0;
    int n = reps * 5, ctr[2];
    cu_ptr F = dev_alloc(4 * (16 + 1024)), X = dev_alloc(4 * 256 * 1024);
    void *p[] = {&F};
    dev_zero(F, 4 * (16 + 1024)); dev_zero(X, 4 * 256 * 1024);
    dev_mem(&fr, &tot);
    printf("launch cost: %d launches or stages per timing; %.2f of %.2f GiB free on the card\n", n, (double)fr / 1073741824.0, (double)tot / 1073741824.0);
    static const unsigned grids[3] = {1, 64, 1024};
    for (int gi = 0; gi < 3; gi++) {
        double best = 1e9;
        for (int rep = 0; rep < 5; rep++) {
            double t0 = now();
            for (int i = 0; i < n; i++) launch_q(nop, grids[gi], 256, p);
            cu_wait();
            double t = (now() - t0) / n;
            if (t < best) best = t;
        }
        printf("queued empty kernel, %4u blocks   %7.2f us per launch\n", grids[gi], best * 1e6);
    }
    const char *miss = graph_open();
    if (miss) { printf("graph: the driver library lacks %s\n", miss); return; }
    printf("multiprocessors on the card: %d\n", dev_sm_count());
    for (int gi = 0; gi < 3; gi++) {
        void *g = graph_new(), *prev = NULL;
        for (int i = 0; i < n; i++) prev = graph_add(g, &prev, prev != NULL, nop, grids[gi], 256, p);
        double t0 = now();
        void *e = graph_exec(g);
        double tb = now() - t0, best = 1e9;
        for (int rep = 0; rep < 5; rep++) {
            t0 = now();
            graph_run(e); cu_wait();
            double t = (now() - t0) / n;
            if (t < best) best = t;
        }
        printf("graph of empty kernels, %4u blocks %7.2f us per node (built in %.1f ms)\n", grids[gi], best * 1e6, tb * 1e3);
    }
    static const int Gs[6] = {64, 84, 168, 336, 504, 672}, works[2] = {0, 64};
    for (int gi = 0; gi < 6; gi++) for (int wi = 0; wi < 2; wi++) {
        int G = Gs[gi], work = works[wi];
        void *q[] = {&F, &X, &n, &G, &work};
        double best = 1e9; int ok = 1;
        for (int rep = 0; rep < 3 && ok; rep++) {
            dev_zero(F, 4 * (16 + 1024));
            double t0 = now();
            launch(bar, (unsigned)G, 256, q);
            double t = (now() - t0) / n;
            dtoh(ctr, F, 8);
            ok = ctr[1] == 0 && ctr[0] == n * G;
            if (t < best) best = t;
        }
        if (ok) printf("one launch, %3d blocks, %2d fma per stage  %7.2f us per stage, all %d stages passed together\n", G, work, best * 1e6, n);
        else printf("one launch, %3d blocks, %2d fma per stage  cut off: the blocks did not all run together (count %d of %d)\n", G, work, ctr[0], n * G);
    }
}

/* Read rates (p_read): warps x 32768 bytes each, a fresh region of a 512 MiB buffer per launch so
   no launch finds its bytes in a cache. Each mode's xor is checked against the host first. */
static uint32_t read_ref(const uint8_t *b, int s, int mode) {
    uint32_t acc = 0, v;
    uint64_t q;
    if (mode == 0 || mode == 1 || mode == 2 || mode == 8) for (int k = 0; k < 256; k++) { memcpy(&v, b + 128 * k + 4 * s, 4); acc ^= v; }
    else if (mode == 3 || mode == 4) for (int k = 0; k < 64; k++) for (int i = 0; i < 4; i++) { memcpy(&v, b + 512 * k + 16 * s + 4 * i, 4); acc ^= v; }
    else if (mode == 5) for (int k = 0; k < 960; k++) acc ^= b[34 * k + 2 + s];
    else if (mode == 6) for (int k = 0; k < 1024; k++) acc ^= b[32 * k + s];
    else for (int k = 0; k < 128; k++) { memcpy(&q, b + 256 * k + 8 * s, 8); acc ^= (uint32_t)q ^ (uint32_t)(q >> 32); }
    return acc;
}
static void read_rate(int reps) {
    static const char *const mname[9] = {"4 B per lane, serial", "4 B per lane, 8 ahead", "4 B per lane, 32 ahead", "16 B per lane, serial",
        "16 B per lane, 8 ahead", "1 B per lane, stride 34", "1 B per lane, adjacent", "8 B per lane, serial", "4 B per lane, serial, pointer from memory"};
    static const int nloads[9] = {256, 256, 256, 64, 64, 960, 1024, 128, 256};
    static const int warps[5] = {260, 1024, 2048, 4032, 16384};
    const size_t span = 32768, total = (size_t)16384 * span;
    uint64_t *host = (uint64_t *)malloc(total);
    if (!host) refuse("host memory", 0);
    for (size_t i = 0; i < total / 8; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; host[i] = rs; }
    cu_ptr B = dev_alloc(total), O = dev_alloc(4 * 32 * 16384), I = dev_alloc(8 * 64);
    htod(B, host, total);
    void *fn = function("p_read"), *nop = function("p_nop");
    uint32_t *o = (uint32_t *)malloc(4 * 32 * 16384);
    printf("read rate: %d launches per timing, least of 5; each warp reads %zu bytes\n", reps, span);
    for (int wi = 0; wi < 5; wi++) {
        int nw = warps[wi];
        unsigned gx = (unsigned)(nw * 32 + 255) / 256;
        size_t per = (size_t)nw * span, regions = total / per;
        double floor_ = 1e9;
        { void *q[] = {&O};
          for (int rep = 0; rep < 5; rep++) { double t0 = now(); for (int i = 0; i < reps; i++) launch_q(nop, gx, 256, q); cu_wait(); double t = (now() - t0) / reps; if (t < floor_) floor_ = t; } }
        for (int mode = 0; mode < 9; mode++) {
            cu_ptr base = B, ind = I, bases[64];
            void *q[] = {&base, &O, &nw, &mode, &ind};
            for (size_t i = 0; i < 64; i++) bases[i] = B + (cu_ptr)((i % regions) * per);
            htod(I, bases, sizeof bases);
            launch(fn, gx, 256, q);
            dtoh(o, O, 4 * 32 * (size_t)nw);
            int bad = 0;
            for (int w = 0; w < nw; w += nw - 1) for (int s = 0; s < 32; s++) bad += o[w * 32 + s] != read_ref((const uint8_t *)host + (size_t)w * span, s, mode);
            double best = 1e9;
            for (int rep = 0; rep < 5; rep++) {
                double t0 = now();
                for (int i = 0; i < reps; i++) {
                    size_t r = (size_t)(rep * reps + i) % (regions < 64 ? regions : 64);
                    base = bases[r]; ind = I + 8 * (cu_ptr)r;
                    launch_q(fn, gx, 256, q);
                }
                cu_wait();
                double t = (now() - t0) / reps;
                if (t < best) best = t;
            }
            double work = best - floor_;
            printf("read %5d warps  %-42s %s  %8.1f us (empty launch %5.1f)  %7.1f GB/s  %7.1f ns per read per warp\n", nw, mname[mode],
                   bad ? "WRONG" : "ok   ", best * 1e6, floor_ * 1e6, (double)per / work * 1e-9, work / nloads[mode] * 1e9);
        }
    }
    free(o); free(host);
}

/* Fold probe (p_fold): see probe_kern.cu. The weight words of modes 6 and 7 come from a fresh
   region of a 512 MiB buffer per launch; x is one shared 8192-float vector. Checked against the
   host (fmaf) on the first and last warp before timing. */
static uint32_t fold_ref(const float *x, const uint8_t *wb, int s, int mode) {
    float acc = 0.0f, c = 0.5f + (float)s, d = 0.25f + 0.03125f * (float)s;
    uint32_t xa = 0, u, cw;
    for (int k = 0; k < 256; k++) {
        if (mode == 0) acc = fmaf(c, d, acc);
        else if (mode == 1) { memcpy(&u, &x[32 * k + s], 4); xa ^= u; }
        else if (mode < 6) acc = fmaf(c, x[32 * k + s], acc);
        else { memcpy(&cw, wb + 4 * (size_t)(32 * (k / 8) + s), 4); acc = fmaf((float)(int)((cw >> (4 * (k & 7))) & 15) - 7.5f, x[32 * k + s], acc); }
    }
    if (mode == 1) return xa;
    memcpy(&u, &acc, 4);
    return u;
}
static void fold_rate(int reps) {
    static const char *const mname[9] = {"fma chain alone", "x reads alone, one per term", "x read + fma per term, serial", "8 x reads, then 8 fma",
        "16 B x read, then 4 fma", "two 16 B x reads, then 8 fma", "8 x reads, 8 fma, weight word", "two 16 B x reads, 8 fma, weight word",
        "x in shared memory, 8 fma, weight word"};
    static const int warps[6] = {260, 2048, 4096, 16384, 65536, 131072};
    const size_t span = 4096, total = (size_t)131072 * span;
    uint32_t *hw = (uint32_t *)malloc(total), *o = (uint32_t *)malloc(4 * 32 * (size_t)131072);
    float hx[8192], hxl[8192];
    if (!hw || !o) refuse("host memory", 0);
    for (size_t i = 0; i < total / 4; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; hw[i] = (uint32_t)rs; }
    for (int i = 0; i < 8192; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; hx[i] = (float)(int)(rs & 4095) * (1.0f / 4096.0f) - 0.5f; }
    for (int k = 0; k < 256; k++) for (int s = 0; s < 32; s++) hxl[128 * (k / 4) + 4 * s + (k & 3)] = hx[32 * k + s];
    cu_ptr W = dev_alloc(total), O = dev_alloc(4 * 32 * (size_t)131072), X = dev_alloc(4 * 8192), XL = dev_alloc(4 * 8192);
    htod(W, hw, total); htod(X, hx, sizeof hx); htod(XL, hxl, sizeof hxl);
    void *fn = function("p_fold"), *nop = function("p_nop");
    printf("fold rate: %d launches per timing, least of 5; each warp folds 256 terms per lane\n", reps);
    printf("registers per thread: p_fold %d, p_nop %d\n", func_regs(fn), func_regs(nop));
    for (int wi = 0; wi < 6; wi++) {
        int nw = warps[wi];
        unsigned gx = (unsigned)(nw * 32 + 255) / 256;
        size_t per = (size_t)nw * span, regions = total / per;
        double floor_ = 1e9;
        { void *q[] = {&O};
          for (int rep = 0; rep < 5; rep++) { double t0 = now(); for (int i = 0; i < reps; i++) launch_q(nop, gx, 256, q); cu_wait(); double t = (now() - t0) / reps; if (t < floor_) floor_ = t; } }
        for (int mode = 0; mode < 9; mode++) {
            cu_ptr wb = W;
            void *q[] = {&X, &XL, &wb, &O, &nw, &mode};
            launch(fn, gx, 256, q);
            dtoh(o, O, 4 * 32 * (size_t)nw);
            int bad = 0;
            for (int w = 0; w < nw; w += nw - 1) for (int s = 0; s < 32; s++) bad += o[w * 32 + s] != fold_ref(hx, (const uint8_t *)hw + (size_t)w * span, s, mode);
            double best = 1e9;
            for (int rep = 0; rep < 5; rep++) {
                double t0 = now();
                for (int i = 0; i < reps; i++) {
                    wb = W + (cu_ptr)(((size_t)(rep * reps + i) % (regions < 64 ? regions : 64)) * per);
                    launch_q(fn, gx, 256, q);
                }
                cu_wait();
                double t = (now() - t0) / reps;
                if (t < best) best = t;
            }
            double work = best - floor_;
            printf("fold %6d warps  %-38s %s  %8.1f us (empty launch %5.1f)  %7.1f G terms/s  %7.1f ns per term per warp\n", nw, mname[mode],
                   bad ? "WRONG" : "ok   ", best * 1e6, floor_ * 1e6, (double)nw * 32 * 256 / work * 1e-9, work / 256 * 1e9);
        }
    }
    free(o); free(hw);
}

/* Batch probe (probe_batch.cu, ptx/probe_batch.ptx): products per second when one launch serves P
   positions and a lane reads each weight once for all of them. Three weight forms: 4-bit codes,
   binary32 scratch, signed bytes with the four-way integer dot. Checked against the host on the
   first and last warp before timing. The last column divides by 2.85e9 products per position
   (a prompt position of the 35B model without the output head): a ceiling for prefill from
   the products alone. */
static uint32_t batch_ref(int form, int P, int xs, const float *hx, const int32_t *hxi, const uint8_t *wb, int w, int s) {
    uint32_t o = 0;
    int g = (w % (64 / P)) * P;
    for (int p = 0; p < P; p++) {
        uint32_t u;
        if (form == 2) {
            int32_t acc = 0;
            for (int k = 0; k < 64; k++) {
                int32_t wv, xv;
                memcpy(&wv, wb + 4 * (size_t)(32 * k + s), 4);
                xv = hxi[(size_t)(g + p) * (size_t)xs + 32 * k + s];
                for (int b = 0; b < 4; b++) acc += (int32_t)(int8_t)(uint8_t)((uint32_t)wv >> (8 * b)) * (int32_t)(int8_t)(uint8_t)((uint32_t)xv >> (8 * b));
            }
            u = (uint32_t)acc;
        } else {
            float acc = 0.0f;
            for (int k = 0; k < 256; k++) {
                float wv;
                if (form == 0) { uint32_t cw; memcpy(&cw, wb + 4 * (size_t)(32 * (k / 8) + s), 4); wv = (float)(int)((cw >> (4 * (k & 7))) & 15) - 7.5f; }
                else memcpy(&wv, wb + 4 * (size_t)(32 * k + s), 4);
                acc = fmaf(wv, hx[(size_t)(g + p) * (size_t)xs + 32 * k + s], acc);
            }
            memcpy(&u, &acc, 4);
        }
        o ^= u * (uint32_t)(2 * p + 1);
    }
    return o;
}
static void batch_rate(int reps) {
    static const char *const fname[3] = {"4-bit codes, fma", "binary32 scratch, fma", "signed bytes, dp4a"}, *const kname[3] = {"pb_codes_p", "pb_f32_p", "pb_dp4a_p"};
    static const size_t span[3] = {4096, 32768, 8192};
    static const int warps[2] = {2048, 16384}, Ps[6] = {1, 2, 4, 8, 16, 32};
    const size_t total = (size_t)16384 * 32768;                     /* 512 MiB of weight bytes */
    const int skew = 8192 + 160;                                    /* a spacing that is not a power of two */
    uint32_t *hw = (uint32_t *)malloc(total), *o = (uint32_t *)malloc(4 * 32 * (size_t)16384);
    float *hx = (float *)malloc(sizeof(float) * 64 * (size_t)skew), *hwf;
    int32_t *hxi = (int32_t *)malloc(sizeof(int32_t) * 64 * (size_t)skew);
    if (!hw || !o || !hx || !hxi) refuse("host memory", 0);
    /* the weight bytes serve all three forms: random words are codes and signed bytes as they are;
       as binary32 they would be wild, so the F32 form reads a second buffer of small values */
    for (size_t i = 0; i < total / 4; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; hw[i] = (uint32_t)rs; }
    hwf = (float *)malloc(total);
    if (!hwf) refuse("host memory", 0);
    for (size_t i = 0; i < total / 4; i++) hwf[i] = (float)(int)(hw[i] & 4095) * (1.0f / 65536.0f) - 0.03125f;
    for (size_t i = 0; i < 64 * (size_t)skew; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; hx[i] = (float)(int)(rs & 4095) * (1.0f / 4096.0f) - 0.5f; hxi[i] = (int32_t)(rs >> 20); }
    cu_ptr W = dev_alloc(total), WF = dev_alloc(total), O = dev_alloc(4 * 32 * (size_t)16384), X = dev_alloc(4 * 64 * (size_t)skew), XI = dev_alloc(4 * 64 * (size_t)skew);
    htod(W, hw, total); htod(WF, hwf, total); htod(X, hx, 4 * 64 * (size_t)skew); htod(XI, hxi, 4 * 64 * (size_t)skew);
    void *nop = function("pb_nop");
    printf("batch rate: %d launches per timing, least of 5; each warp folds 256 terms per lane and position\n", reps);
    for (int wi = 0; wi < 2; wi++) {
        int nw = warps[wi];
        unsigned gx = (unsigned)(nw * 32 + 255) / 256;
        double floor_ = 1e9;
        { void *q[] = {&O};
          for (int rep = 0; rep < 5; rep++) { double t0 = now(); for (int i = 0; i < reps; i++) launch_q(nop, gx, 256, q); cu_wait(); double t = (now() - t0) / reps; if (t < floor_) floor_ = t; } }
        for (int form = 0; form < 3; form++) for (int pi = 0; pi < 6; pi++) for (int sk = 0; sk < 2; sk++) {
            int P = Ps[pi], xs = form == 2 ? (sk ? 2048 + 40 : 2048) : (sk ? skew : 8192);
            if (sk && P != 8 && P != 16) continue;                  /* the skewed spacing at two sizes only */
            char name[32];
            snprintf(name, sizeof name, "%s%d", kname[form], P);
            void *fn = function(name);
            size_t per = (size_t)nw * span[form], regions = total / per;
            const uint8_t *hb = form == 1 ? (const uint8_t *)hwf : (const uint8_t *)hw;
            cu_ptr wb = form == 1 ? WF : W, xb = form == 2 ? XI : X;
            void *q[] = {&xb, &wb, &O, &nw, &xs};
            launch(fn, gx, 256, q);
            dtoh(o, O, 4 * 32 * (size_t)nw);
            int bad = 0;
            for (int w = 0; w < nw; w += nw - 1) for (int s = 0; s < 32; s++) bad += o[w * 32 + s] != batch_ref(form, P, xs, hx, hxi, hb + (size_t)w * span[form], w, s);
            double best = 1e9;
            for (int rep = 0; rep < 5; rep++) {
                double t0 = now();
                for (int i = 0; i < reps; i++) {
                    wb = (form == 1 ? WF : W) + (cu_ptr)(((size_t)(rep * reps + i) % (regions < 64 ? regions : 64)) * per);
                    launch_q(fn, gx, 256, q);
                }
                cu_wait();
                double t = (now() - t0) / reps;
                if (t < best) best = t;
            }
            double work = best - floor_, rate = (double)nw * 32 * 256 * P / work;
            printf("batch %5d warps  %-22s P %2d  %s  %s  %3d regs  %9.1f us (empty %5.1f)  %8.1f G products/s  %7.0f positions/s\n", nw, fname[form], P,
                   sk ? "skewed " : "aligned", bad ? "WRONG" : "ok   ", func_regs(fn), best * 1e6, floor_ * 1e6, rate * 1e-9, rate / 2.85e9);
        }
    }
    free(o); free(hw); free(hwf); free(hx); free(hxi);
}

/* Integer tensor cores (probe_mma.cu, ptx/probe_mma.ptx; sm_80 or later). First the card says which
   thread holds which element: warp a runs one instruction with weight byte a set to 1 and every
   input byte carrying its own number, so the sums show the row of byte a and the 8 input bytes that
   share its input index. From that the host derives rows, input indices and positions of all bytes
   and sums, checks the counts, and lays out the timing buffers; nothing about the layout is assumed.
   Timing: a warp is a tile of 16 rows x 8192 inputs (256 instructions per group of 8 positions). */
static int uf_find(int *u, int i) { while (u[i] != i) { u[i] = u[u[i]]; i = u[i]; } return i; }
static void uf_join(int *u, int a, int b) { a = uf_find(u, a); b = uf_find(u, b); if (a != b) u[a] = b; }
static int same_split(const int *x, const int *y, int n, int nx, int ny) {     /* do x and y group the n items alike */
    int xy[512], yx[512];
    for (int i = 0; i < 512; i++) xy[i] = yx[i] = -1;
    if (nx > 512 || ny > 512) return 0;
    for (int i = 0; i < n; i++) {
        if (xy[x[i]] < 0) xy[x[i]] = y[i];
        if (yx[y[i]] < 0) yx[y[i]] = x[i];
        if (xy[x[i]] != y[i] || yx[y[i]] != x[i]) return 0;
    }
    return 1;
}
static void mma_rate(int reps) {
    static int a_row[512], a_k[512], b_k[256], b_col[256], d_row[128], d_col[128], inv_a[16][32], inv_b[32][8];
    static int uk[768], uc[384], kid[768], cid[384], doc[512];
    static uint64_t sig[16][2];
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    void *nop = function("pm_nop");
    /* ---- the layout, from the card ---- */
    {
        uint8_t *hw = (uint8_t *)calloc(512, 512), xb[2][256];
        int32_t *o[2];
        if (!hw) refuse("host memory", 0);
        for (int a = 0; a < 512; a++) hw[(size_t)a * 512 + a] = 1;
        for (int b = 0; b < 256; b++) { xb[0][b] = (uint8_t)(b % 127 + 1); xb[1][b] = (uint8_t)(b / 127 + 1); }
        cu_ptr W = dev_alloc(512 * 512), X = dev_alloc(256), O = dev_alloc(4 * 128 * 512);
        int nw = 512, nchunk = 1, ngroup = 1;
        void *fn = function("pb_mma_g1"), *q[] = {&X, &W, &O, &nw, &nchunk, &ngroup};
        htod(W, hw, 512 * 512);
        for (int pass = 0; pass < 2; pass++) {
            o[pass] = (int32_t *)malloc(4 * 128 * 512);
            htod(X, xb[pass], 256);
            launch(fn, 64, 256, q);
            dtoh(o[pass], O, 4 * 128 * 512);
        }
        int nrow = 0, ok = 1;
        for (int i = 0; i < 768; i++) uk[i] = i;
        for (int i = 0; i < 384; i++) uc[i] = i;
        for (int e = 0; e < 128; e++) d_row[e] = -1;
        for (int a = 0; a < 512 && ok; a++) {
            uint64_t m[2] = {0, 0};
            int cnt = 0;
            for (int e = 0; e < 128; e++) {
                int v1 = o[0][a * 128 + e], v2 = o[1][a * 128 + e];
                if (!v1 && !v2) continue;
                int b = (v2 - 1) * 127 + (v1 - 1);
                if (v1 < 1 || v1 > 127 || v2 < 1 || v2 > 3 || b > 255) { ok = 0; break; }
                m[e >> 6] |= 1ull << (e & 63); cnt++;
                uf_join(uk, a, 512 + b);
                uf_join(uc, e, 128 + b);
            }
            if (cnt != 8) ok = 0;
            int r = 0;
            while (r < nrow && (sig[r][0] != m[0] || sig[r][1] != m[1])) r++;
            if (r == nrow) { if (nrow == 16) { ok = 0; break; } sig[r][0] = m[0]; sig[r][1] = m[1]; nrow++; }
            a_row[a] = r;
            for (int e = 0; e < 128; e++) if (m[e >> 6] >> (e & 63) & 1) { if (d_row[e] >= 0 && d_row[e] != r) ok = 0; d_row[e] = r; }
        }
        int nk = 0, nc = 0;
        for (int i = 0; i < 768; i++) kid[i] = -1;
        for (int i = 0; i < 384; i++) cid[i] = -1;
        for (int a = 0; a < 512 && ok; a++) { int r = uf_find(uk, a); if (kid[r] < 0) kid[r] = nk++; a_k[a] = kid[r]; }
        for (int b = 0; b < 256 && ok; b++) { int r = uf_find(uk, 512 + b); if (kid[r] < 0) ok = 0; else b_k[b] = kid[r]; }
        for (int e = 0; e < 128 && ok; e++) { int r = uf_find(uc, e); if (cid[r] < 0) cid[r] = nc++; d_col[e] = cid[r]; if (d_row[e] < 0) ok = 0; }
        for (int b = 0; b < 256 && ok; b++) { int r = uf_find(uc, 128 + b); if (cid[r] < 0) ok = 0; else b_col[b] = cid[r]; }
        if (ok && (nrow != 16 || nk != 32 || nc != 8)) ok = 0;
        if (ok) {
            memset(inv_a, -1, sizeof inv_a); memset(inv_b, -1, sizeof inv_b);
            for (int a = 0; a < 512; a++) { if (inv_a[a_row[a]][a_k[a]] >= 0) ok = 0; inv_a[a_row[a]][a_k[a]] = a; }
            for (int b = 0; b < 256; b++) { if (inv_b[b_k[b]][b_col[b]] >= 0) ok = 0; inv_b[b_k[b]][b_col[b]] = b; }
            for (int e = 0; e < 128; e++) for (int f = 0; f < e; f++) if (d_row[e] == d_row[f] && d_col[e] == d_col[f]) ok = 0;
        }
        printf("mma layout: %s (%d rows, %d input indices, %d positions found; 16, 32, 8 expected)\n", ok ? "derived from the card" : "NOT derived", nrow, nk, nc);
        if (!ok) { printf("first sums of warp 0, pass 1:"); for (int e = 0; e < 16; e++) printf(" %d", o[0][e]); printf("\n"); return; }
        /* how the derived grouping compares with two written forms of it (thread t: group t / 4, place t mod 4) */
        for (int a = 0; a < 512; a++) doc[a] = (a >> 4) / 4 + 8 * ((a >> 3) & 1);
        printf("mma layout: weight rows group as group + 8 (register / 2): %s", same_split(a_row, doc, 512, 16, 16) ? "yes" : "no");
        for (int a = 0; a < 512; a++) doc[a] = (a >> 4) / 4 + 8 * ((a >> 2) & 1);
        printf("; as group + 8 (register mod 2): %s\n", same_split(a_row, doc, 512, 16, 16) ? "yes" : "no");
        for (int a = 0; a < 512; a++) doc[a] = ((a >> 4) & 3) * 4 + (a & 3) + 16 * ((a >> 2) & 1);
        printf("mma layout: weight input index groups as 4 place + byte + 16 (register mod 2): %s", same_split(a_k, doc, 512, 32, 32) ? "yes" : "no");
        for (int a = 0; a < 512; a++) doc[a] = ((a >> 4) & 3) * 4 + (a & 3) + 16 * ((a >> 3) & 1);
        printf("; + 16 (register / 2): %s\n", same_split(a_k, doc, 512, 32, 32) ? "yes" : "no");
        for (int b = 0; b < 256; b++) doc[b] = ((b >> 3) & 3) * 4 + (b & 3) + 16 * ((b >> 2) & 1);
        printf("mma layout: input index of an input byte groups as 4 place + byte + 16 register: %s", same_split(b_k, doc, 256, 32, 32) ? "yes" : "no");
        for (int b = 0; b < 256; b++) doc[b] = (b >> 3) / 4;
        printf("; its position groups as the thread's group: %s\n", same_split(b_col, doc, 256, 8, 8) ? "yes" : "no");
        for (int e = 0; e < 128; e++) doc[e] = (e >> 2) / 4 + 8 * ((e >> 1) & 1);
        printf("mma layout: sum rows group as group + 8 (register / 2): %s", same_split(d_row, doc, 128, 16, 16) ? "yes" : "no");
        for (int e = 0; e < 128; e++) doc[e] = ((e >> 2) & 3) * 2 + (e & 1);
        printf("; sum positions group as 2 place + register mod 2: %s\n", same_split(d_col, doc, 128, 8, 8) ? "yes" : "no");
        free(hw); free(o[0]); free(o[1]);
    }
    /* ---- timing ---- */
    static const int warps[2] = {2048, 4096}, Gs[3] = {1, 2, 4};
    const int nchunk = 256, ngroup = 8;
    const size_t total = (size_t)4096 * nchunk * 512, xbytes = (size_t)ngroup * nchunk * 256;       /* 512 MiB of weight bytes */
    uint8_t *hw = (uint8_t *)malloc(total), *hx = (uint8_t *)malloc(xbytes);
    int32_t *o = (int32_t *)malloc(4 * (size_t)4096 * 32 * 16);
    uint16_t lut[256];
    if (!hw || !hx || !o) refuse("host memory", 0);
    for (size_t i = 0; i < total / 8; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; memcpy(hw + 8 * i, &rs, 8); }
    for (size_t i = 0; i < xbytes / 8; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; memcpy(hx + 8 * i, &rs, 8); }
    for (int b = 0; b < 256; b++) lut[b] = (uint16_t)((uint8_t)kv[b & 15] | ((uint16_t)(uint8_t)kv[b >> 4] << 8));
    cu_ptr W = dev_alloc(total), X = dev_alloc(xbytes), O = dev_alloc(4 * (size_t)4096 * 32 * 16), L = dev_alloc(sizeof lut);
    htod(W, hw, total); htod(X, hx, xbytes); htod(L, lut, sizeof lut);
    printf("mma rate: %d launches per timing, least of 5; a warp is 16 rows x 8192 inputs x 8 G positions\n", reps);
    for (int wi = 0; wi < 2; wi++) {
        int nw = warps[wi];
        unsigned gx = (unsigned)(nw * 32 + 255) / 256;
        double floor_ = 1e9;
        { void *q[] = {&O};
          for (int rep = 0; rep < 5; rep++) { double t0 = now(); for (int i = 0; i < reps; i++) launch_q(nop, gx, 256, q); cu_wait(); double t = (now() - t0) / reps; if (t < floor_) floor_ = t; } }
        for (int form = 0; form < 2; form++) for (int gi = 0; gi < 3; gi++) {
            int G = Gs[gi], nc_ = nchunk, ng_ = ngroup;
            char name[32];
            snprintf(name, sizeof name, form ? "pb_mmac_g%d" : "pb_mma_g%d", G);
            void *fn = function(name);
            size_t wper = form ? 256 : 512, per = (size_t)nw * nchunk * wper, regions = total / per;
            cu_ptr wb = W;
            void *q[] = {&X, &wb, &O, &nw, &nc_, &ng_, &L};       /* pb_mma takes the first six */
            launch(fn, gx, 256, q);
            dtoh(o, O, 4 * (size_t)nw * 32 * 4 * G);
            int bad = 0;
            for (int w = 0; w < nw; w += nw - 1) for (int g = 0; g < G; g++) for (int e = 0; e < 128; e++) {
                int grp = (w % (ngroup / G)) * G + g;
                int32_t sum = 0;
                for (int c = 0; c < nchunk; c++) for (int k = 0; k < 32; k++) {
                    int a = inv_a[d_row[e]][k], b = inv_b[k][d_col[e]];
                    const uint8_t *wt = hw + ((size_t)w * nchunk + c) * wper * 32 / 32;
                    int wv;
                    if (form) { const uint8_t *th = wt + (size_t)(a >> 4) * 8; int n = a & 15; wv = kv[(th[n >> 1] >> (4 * (n & 1))) & 15]; }
                    else wv = (int8_t)wt[a];
                    sum += wv * (int8_t)hx[((size_t)grp * nchunk + c) * 256 + b];
                }
                bad += o[((size_t)(w * 32 + (e >> 2)) * G + g) * 4 + (e & 3)] != sum;
            }
            double best = 1e9;
            for (int rep = 0; rep < 5; rep++) {
                double t0 = now();
                for (int i = 0; i < reps; i++) {
                    wb = W + (cu_ptr)(((size_t)(rep * reps + i) % (regions < 64 ? regions : 64)) * per);
                    launch_q(fn, gx, 256, q);
                }
                cu_wait();
                double t = (now() - t0) / reps;
                if (t < best) best = t;
            }
            double work = best - floor_, rate = (double)nw * 16 * 8192 * 8 * G / work;
            printf("mma %5d warps  %-28s P %2d  %s  %3d regs  %9.1f us (empty %5.1f)  %9.1f G products/s  %7.0f positions/s\n", nw,
                   form ? "4-bit codes widened in kernel" : "signed bytes", 8 * G, bad ? "WRONG" : "ok   ", func_regs(fn), best * 1e6, floor_ * 1e6, rate * 1e-9, rate / 2.85e9);
        }
    }
    free(o); free(hw); free(hx);
}

/* Registers per thread of every kernel in the loaded PTX, and the warps a multiprocessor of
   65536 registers and 1536 threads then holds at once in blocks of 256 threads. */
static void regs_table(const char *ptx) {
    for (const char *p = ptx; (p = strstr(p, ".entry ")) != NULL; ) {
        char name[128]; int n = 0;
        p += 7;
        while (p[n] && p[n] != '(' && p[n] != ' ' && p[n] != '\n' && n < 127) { name[n] = p[n]; n++; }
        name[n] = 0;
        int r = func_regs(function(name)), blocks = r > 0 ? 65536 / (r * 256) : 0;
        if (blocks > 6) blocks = 6;
        printf("regs %-14s %4d per thread, %2d warps per multiprocessor\n", name, r, 8 * blocks);
    }
}

/* Calibration (probe_cal.cu, ptx/probe_cal.ptx): time per iteration of 8 like operations in a warp,
   with W warps on each of the card's `sms` multiprocessors (blocks of one warp, sms x W of them).
   Nothing is checked: the kernels only take time. */
static void cal_rate(int reps, int sms) {
    static const char *const kn[11] = {"pc_alu", "pc_fma", "pc_chain", "pc_fold", "pc_tree", "pc_mma", "pc_sm", "pc_hot1", "pc_hot32", "pc_far1", "pc_far32"};
    static const int ops[11] = {26, 10, 10, 50, 14, 11, 26, 24, 24, 24, 24};  /* instructions per iteration in the PTX, the loop's own 2 left out */
    static const int W[7] = {1, 2, 4, 8, 16, 32, 64};
    const size_t span = 524288;
    int maxw = sms * 64;
    cu_ptr O = dev_alloc(4 * 32 * (size_t)maxw), B = dev_alloc((size_t)maxw * span);
    dev_zero(B, (size_t)maxw * span);
    void *nop = function("pc_nop");
    printf("calibration: %d launches per timing, least of 5; %d multiprocessors; ns per iteration per warp, then warp instructions per cycle per multiprocessor at 1.86 GHz\n", reps, sms);
    for (int ki = 0; ki < 11; ki++) {
        void *fn = function(kn[ki]);
        int n = ki < 9 ? 4096 : 1024;
        printf("%-9s", kn[ki]);
        for (int wi = 0; wi < 7; wi++) {
            int nw = sms * W[wi];
            float c = 0.999f, d = 0.5f;
            int m = 3;
            uint64_t sp = span;
            void *q0[] = {&O, &nw, &n}, *q1[] = {&O, &nw, &n, &c, &d}, *q2[] = {&O, &nw, &n, &c, &m}, *q3[] = {&O, &nw, &n, &c}, *q4[] = {&O, &nw, &n, &B, &sp};
            void **q = ki == 1 || ki == 2 ? q1 : ki == 3 ? q2 : ki == 4 ? q3 : ki >= 7 ? q4 : q0;
            double floor_ = 1e9, best = 1e9;
            for (int rep = 0; rep < 5; rep++) { double t0 = now(); for (int i = 0; i < reps; i++) launch_q(nop, (unsigned)nw, 32, q0); cu_wait(); double t = (now() - t0) / reps; if (t < floor_) floor_ = t; }
            launch(fn, (unsigned)nw, 32, q);
            for (int rep = 0; rep < 5; rep++) { double t0 = now(); for (int i = 0; i < reps; i++) launch_q(fn, (unsigned)nw, 32, q); cu_wait(); double t = (now() - t0) / reps; if (t < best) best = t; }
            double it = (best - floor_) / n;    /* seconds per iteration, every warp at once */
            printf("  W%-2d %7.1f %5.2f", W[wi], it * 1e9, (double)W[wi] * ops[ki] / (it * 1.86e9));
        }
        printf("\n");
    }
}

/* With "tile I" and ptx/probe_tile16.ptx or probe_tile32.ptx (I = 16 or 32, as the file was compiled):
   the time of a term-tile (16,384 products and their float step) when a block of 8 warps holds its
   I weight rows in shared memory (staged), against reading them a term at a time; and with the
   block's warps on different columns (split 1) or on the stripes of the same columns (split 8).
   8064 weight rows of 2048 bytes against 1024 columns. W: the warps of a block the file was compiled
   for (8, or 16 with ptx/probe_tile16w.ptx). The last line reads the codes and column scales packed
   a lane together; the two after it give every warp a tile of its own (an expert's tile has one
   reader), with the runs in the tree's order, in the file's, and in the tree's order with each part copied
   ahead to shared memory by cp.async, two parts in a ring (I 16, W 8 only; 73,728 bytes a block). */
static void tile_rate(int reps, int I, int W) {
    /* rows: the tiles the shared lines read; rows_all: four times as many, so that with one reader a
       tile 252 blocks (three a multiprocessor) meet every weight once */
    const int rows = 8064, rows_all = 4 * rows, ntile = rows / I, pc = 4096 / (I * W), nt = 64;
    const size_t wb = (size_t)rows_all * 2048, zb = 32 * (size_t)nt * 1024, shared = (size_t)nt * (I / 16) * 4 * 32 * 4 + (size_t)nt * I * 4;
    const double tiles = (double)rows * 1024.0 * 2048.0 / 16384.0;
    uint8_t *h = (uint8_t *)malloc(wb);
    float *hf = (float *)malloc((size_t)rows_all * nt * 4);
    if (!h || !hf) refuse("host memory", 0);
    uint32_t x = 1;
    for (size_t i = 0; i < wb; i++) { x = x * 1664525u + 1013904223u; h[i] = (uint8_t)(x >> 24); }
    for (size_t i = 0; i < (size_t)rows_all * nt; i++) hf[i] = 0.001f + (float)(i % 97) * 1e-5f;
    cu_ptr Wd = dev_alloc(wb), WS = dev_alloc((size_t)rows_all * nt * 4), Z = dev_alloc(zb), ZF = dev_alloc(32 * (size_t)nt * 32 * 4);
    cu_ptr O = dev_alloc((size_t)ntile * (1024 / pc) * 256 * 16 * 4);
    htod(Wd, h, wb); htod(WS, hf, (size_t)rows_all * nt * 4); htod(Z, h, zb); htod(ZF, hf, 32 * (size_t)nt * 32 * 4);
    void *fn = function("pt_tile");
    int (CU_API *fs)(void *, int, int) = (int (CU_API *)(void *, int, int))lib_sym(cu_lib, "cuFuncSetAttribute");
    int ra = fs ? fs(fn, 8, (int)shared) : -1;      /* 8: the most shared memory a launch may ask for */
    printf("tile probe: %d rows and %d warps a block, %d columns a warp, %zu bytes of shared memory a block (limit raised: %s, code %d); %d launches per timing, least of 5\n",
           I, W, pc, shared, ra ? "no" : "yes", ra, reps);
    static const char *const what[] = {"terms read one at a time", "staged", "staged, caches cleared", "staged, 8 warps split the stripes", "staged, codes and scales packed", "one reader a tile, tree order", "one reader a tile, file order", "one reader a tile, copied ahead"};
    for (int v = 0; v < 8; v++) {
        int staged = v != 0 && v < 5, split = v == 3 ? 8 : 1, cold = v == 2, pack = v == 4, solo = v < 5 ? 0 : v - 4;
        if ((!staged && I != 16) || ((v == 3 || solo) && W != 8)) continue;
        int nblkcol = split == 1 ? 1024 / (W * pc) : 1024 / pc;
        int ntr = solo ? rows_all / I : ntile;
        double tr = solo ? (double)ntr * nt : tiles;
        unsigned gx = solo ? (unsigned)(ntr / 8) : (unsigned)(ntile * nblkcol), sm = solo == 3 ? 73728u : (unsigned)shared;
        if (sm > shared && fs && fs(fn, 8, (int)sm)) { printf("%-34s the limit of shared memory was not raised\n", what[v]); continue; }
        void *q[] = {&Wd, &WS, &Z, &ZF, &O, (void *)&ntr, &nblkcol, &split, &staged, &pack, &solo};
        double best = 1e9;
        int r = 0;
        for (int rep = 0; rep < 6 && !r; rep++) {
            double t0 = now();
            for (int i = 0; i < reps && !r; i++) {
                if (cold) dev_zero(O, 64u << 20 < (size_t)ntile * (1024 / pc) * 256 * 64 ? 64u << 20 : (size_t)ntile * (1024 / pc) * 256 * 64);    /* 64 MiB written between launches: the caches hold none of the inputs */
                r = cu.launch(fn, gx, 1, 1, 32u * (unsigned)W, 1, 1, sm, NULL, q, NULL);
            }
            if (!r) r = cu.sync();
            double t = (now() - t0) / reps;
            if (rep && t < best) best = t;
        }
        if (r) { printf("%-34s refused by the driver, code %d\n", what[v], r); cu.sync(); continue; }
        printf("%-34s %8.3f ms a launch  %7.1f cycles a term-tile on 84 multiprocessors at 1.86 GHz%s\n",
               what[v], best * 1e3, best * 84.0 * 1.86e9 / tr, cold ? " (the clearing is in the time)" : "");
    }
}

/* Float tensor cores (probe_fmma.cu, ptx/probe_fmma.ptx; sm_80 or later): what one mma.sync on
   binary16 inputs (16 products a sum) and on TF32 inputs (8 products a sum) writes into a binary32
   sum, against sums made here in candidate orders. Inputs are m * 2^e with a small m and a bounded
   e, so every product and every exact sum is an integer of one unit (2^-20) inside 64 bits. The
   layout is the written one (thread t: group t / 4, place t mod 4); the first class (small
   integers, exact in any order) fails if it is wrong. The two halves of a register may be the
   other way round without any sum changing, so the chain candidates know the order of the 16
   products only up to that. */
#define FM_U 20
enum { FM_RNE, FM_RZ, FM_RD, FM_NW = 2048 };
typedef struct { const char *name; int amax, ealo, cbits, eclo, echi, cancel, raw24; } fm_class;
typedef struct { char name[64]; int kind, n, x, tm, fm, in; long hit; } fm_cand;   /* kind 0 exact, 1 chain up, 2 chain down, 3 tree, 4 block */
static int fm_hb(int64_t v) { uint64_t m = (uint64_t)(v < 0 ? -v : v); int h = -1; while (m) { m >>= 1; h++; } return h; }
static int64_t fm_cut(int64_t v, int q, int mode) {       /* v to a multiple of 2^q */
    if (q <= 0 || !v) return v;
    uint64_t m = (uint64_t)(v < 0 ? -v : v), k = m >> q, rem = m & ((1ull << q) - 1), half = 1ull << (q - 1);
    if (mode == FM_RNE) k += rem > half || (rem == half && (k & 1));
    if (mode == FM_RD && v < 0) k += rem != 0;
    int64_t r = (int64_t)(k << q);
    return v < 0 ? -r : r;
}
static int64_t fm_r24(int64_t v, int mode) { return fm_cut(v, fm_hb(v) - 23, mode); }
static int64_t fm_model(const fm_cand *c, int64_t a, const int64_t *P, int K) {
    int64_t s[16];
    if (c->kind == 0) { for (int k = 0; k < K; k++) a += P[k]; return fm_r24(a, c->fm); }
    if (c->kind == 1) { for (int k = 0; k < K; k++) a = fm_r24(a + P[k], c->fm); return a; }
    if (c->kind == 2) { for (int k = K - 1; k >= 0; k--) a = fm_r24(a + P[k], c->fm); return a; }
    if (c->kind == 3) {
        for (int k = 0; k < K; k++) s[k] = P[k];
        for (int h = K / 2; h >= 1; h /= 2) for (int j = 0; j < h; j++) s[j] = fm_r24(s[2 * j] + s[2 * j + 1], FM_RNE);
        return fm_r24(a + s[0], FM_RNE);
    }
    /* block: the sum so far and the next n products lose what lies under 2^(top - 23 - x), then one rounding */
    for (int b0 = 0; b0 < K; b0 += c->n) {
        int em = fm_hb(a);
        for (int j = 0; j < c->n; j++) { int h = fm_hb(P[b0 + j]); if (h > em) em = h; }
        if (em < 0) continue;
        int q = em - 23 - c->x;
        int64_t t = fm_cut(a, q, c->tm);
        for (int j = 0; j < c->n; j++) t += fm_cut(P[b0 + j], q, c->tm);
        a = fm_r24(t, c->fm);
    }
    return a;
}
static uint16_t fm_half(int m, int e) {                    /* m * 2^e as binary16; exact by the class bounds */
    float f = ldexpf((float)m, e);
    uint32_t u; memcpy(&u, &f, 4);
    int ex = (int)((u >> 23) & 255) - 127 + 15;
    if (!(u << 1)) return (uint16_t)(u >> 16 & 0x8000);
    if (ex < 1 || ex > 30 || (u & 0x1FFF)) refuse("binary16 value", 0);
    return (uint16_t)((u >> 16 & 0x8000) | (uint32_t)ex << 10 | (u >> 13 & 0x3FF));
}
static int fm_rnd(int amax) { return (int)(rnd() % (uint32_t)(2 * amax + 1)) - amax; }
static void fmma_form(const char *label, const char *kname, int K, int tf) {
    static const fm_class cls[6] = {
        {"small integers, every sum under 2^24", 1023, 0, 14, 0, 0, 0, 0},
        {"integers, sums past 2^24", 2047, 0, 24, 0, 2, 0, 0},
        {"floats, exponents within 4", 2047, -4, 24, -16, -6, 0, 0},
        {"floats, exponents within 10", 2047, -10, 24, -20, 12, 0, 0},
        {"floats, half the products cancel in pairs", 2047, -4, 24, -20, -14, 1, 0},
        {"inputs of 24 bits", 2047, -4, 24, -16, -6, 0, 1},
    };
    static const char *rn[3] = {"nearest even", "toward zero", "toward minus infinity"};
    static fm_cand cand[320];
    static int mA[16][16][2], eA[16][16], mB[16][8][2], eB[16][8];
    const size_t na = (size_t)FM_NW * 32 * 4, nb = (size_t)FM_NW * 32 * 2;
    uint32_t *ha = (uint32_t *)malloc(4 * na), *hb = (uint32_t *)malloc(4 * nb);
    float *hc = (float *)malloc(4 * na), *hd = (float *)malloc(4 * na), *hd2 = (float *)malloc(4 * na);
    int64_t *cx = (int64_t *)malloc(8 * na), *px = (int64_t *)malloc(8 * na * 2 * (size_t)K);
    if (!ha || !hb || !hc || !hd || !hd2 || !cx || !px) refuse("host memory", 0);
    cu_ptr A = dev_alloc(4 * na), B = dev_alloc(4 * nb), C = dev_alloc(4 * na), D = dev_alloc(4 * na);
    int nw = FM_NW;
    void *fn = function(kname), *q[] = {&A, &B, &C, &D, &nw};
    for (int ci = 0; ci < 6; ci++) {
        const fm_class *cl = &cls[ci];
        if (cl->raw24 && !tf) continue;
        const int nin = cl->raw24 ? 2 : 1;
        int nc = 0;
        for (int in = 0; in < nin; in++) {
            const char *pre = cl->raw24 ? (in ? "inputs to nearest, " : "inputs cut, ") : "";
            for (int m = 0; m < 3; m++) { fm_cand *c = &cand[nc++]; memset(c, 0, sizeof *c); c->fm = m; c->in = in; snprintf(c->name, sizeof c->name, "%sexact sum, %s", pre, rn[m]); }
            for (int k = 1; k <= 3; k++) for (int m = 0; m < (k == 1 ? 2 : 1); m++) {
                fm_cand *c = &cand[nc++]; memset(c, 0, sizeof *c); c->kind = k; c->fm = m; c->in = in;
                snprintf(c->name, sizeof c->name, "%s%s%s", pre, k == 1 ? "chain up, " : k == 2 ? "chain down, " : "pairwise tree, ", rn[m]);
            }
            for (int n = 4; n <= K; n *= 2) for (int x = 0; x < 4; x++) for (int tm = FM_RZ; tm <= FM_RD; tm++) for (int m = 0; m < 3; m++) {
                fm_cand *c = &cand[nc++]; memset(c, 0, sizeof *c); c->kind = 4; c->n = n; c->x = x; c->tm = tm; c->fm = m; c->in = in;
                snprintf(c->name, sizeof c->name, "%sblock %d +%d %s/%s", pre, n, x, tm == FM_RZ ? "z" : "d", m == FM_RNE ? "n" : m == FM_RZ ? "z" : "d");
            }
        }
        for (int w = 0; w < FM_NW; w++) {
            int flip[8];
            for (int k = 0; k < 8; k++) flip[k] = cl->cancel && (rnd() & 1);
            for (int r = 0; r < 16; r++) for (int k = 0; k < K; k++) {
                if (cl->raw24) {                 /* a 24-bit m: the card may cut it to 11 bits or round it (ties away) */
                    int m = (int)(0x800000u | (rnd() & 0x7FFFFF)), sg = rnd() & 1 ? -1 : 1;
                    mA[r][k][0] = sg * (m >> 13); mA[r][k][1] = sg * ((m + 4096) >> 13); eA[r][k] = -(int)(rnd() % (uint32_t)(1 - cl->ealo));
                    float f = ldexpf((float)(sg * m), eA[r][k] - 13);
                    uint32_t u; memcpy(&u, &f, 4);
                    for (int t = 0; t < 32; t++) for (int i = 0; i < 4; i++) if ((t >> 2) + 8 * (i & 1) == r && (t & 3) + 4 * (i >> 1) == k) ha[((size_t)w * 32 + t) * 4 + i] = u;
                    continue;
                }
                mA[r][k][0] = mA[r][k][1] = fm_rnd(cl->amax); eA[r][k] = -(int)(rnd() % (uint32_t)(1 - cl->ealo));
                if ((k & 1) && flip[k >> 1]) { mA[r][k][0] = mA[r][k][1] = -mA[r][k - 1][0]; eA[r][k] = eA[r][k - 1]; }
            }
            for (int k = 0; k < K; k++) for (int c = 0; c < 8; c++) {
                if (cl->raw24) {
                    int m = (int)(0x800000u | (rnd() & 0x7FFFFF)), sg = rnd() & 1 ? -1 : 1;
                    mB[k][c][0] = sg * (m >> 13); mB[k][c][1] = sg * ((m + 4096) >> 13); eB[k][c] = -(int)(rnd() % (uint32_t)(1 - cl->ealo));
                    float f = ldexpf((float)(sg * m), eB[k][c] - 13);
                    uint32_t u; memcpy(&u, &f, 4);
                    for (int t = 0; t < 32; t++) for (int i = 0; i < 2; i++) if ((t >> 2) == c && (t & 3) + 4 * i == k) hb[((size_t)w * 32 + t) * 2 + i] = u;
                    continue;
                }
                mB[k][c][0] = mB[k][c][1] = fm_rnd(cl->amax); eB[k][c] = -(int)(rnd() % (uint32_t)(1 - cl->ealo));
                if ((k & 1) && flip[k >> 1]) { mB[k][c][0] = mB[k][c][1] = mB[k - 1][c][0]; eB[k][c] = eB[k - 1][c]; }
            }
            for (int t = 0; t < 32 && !cl->raw24; t++) {
                const int g = t >> 2, p = t & 3;
                uint32_t *a = ha + ((size_t)w * 32 + t) * 4, *b = hb + ((size_t)w * 32 + t) * 2;
                if (tf) {
                    for (int i = 0; i < 4; i++) { float f = ldexpf((float)mA[g + 8 * (i & 1)][p + 4 * (i >> 1)][0], eA[g + 8 * (i & 1)][p + 4 * (i >> 1)]); memcpy(a + i, &f, 4); }
                    for (int i = 0; i < 2; i++) { float f = ldexpf((float)mB[p + 4 * i][g][0], eB[p + 4 * i][g]); memcpy(b + i, &f, 4); }
                } else {
                    memset(a, 0, 16); memset(b, 0, 8);
                    for (int i = 0; i < 8; i++) { int r = g + 8 * ((i >> 1) & 1), k = 2 * p + (i & 1) + 8 * (i >> 2); a[i >> 1] |= (uint32_t)fm_half(mA[r][k][0], eA[r][k]) << (16 * (i & 1)); }
                    for (int i = 0; i < 4; i++) { int k = 2 * p + (i & 1) + 8 * (i >> 1); b[i >> 1] |= (uint32_t)fm_half(mB[k][g][0], eB[k][g]) << (16 * (i & 1)); }
                }
            }
            for (int t = 0; t < 32; t++) for (int i = 0; i < 4; i++) {
                const size_t e = ((size_t)w * 32 + t) * 4 + i;
                const int r = (t >> 2) + 8 * (i >> 1), c = 2 * (t & 3) + (i & 1);
                int mc = (int)(rnd() % ((1u << cl->cbits) * 2 - 1)) - ((1 << cl->cbits) - 1), ec = cl->eclo + (int)(rnd() % (uint32_t)(cl->echi - cl->eclo + 1));
                hc[e] = ldexpf((float)mc, ec);
                cx[e] = (int64_t)mc * ((int64_t)1 << (ec + FM_U));
                for (int in = 0; in < 2; in++) for (int k = 0; k < K; k++)
                    px[(e * 2 + in) * K + k] = (int64_t)mA[r][k][in] * mB[k][c][in] * ((int64_t)1 << (eA[r][k] + eB[k][c] + FM_U));
            }
        }
        htod(A, ha, 4 * na); htod(B, hb, 4 * nb); htod(C, hc, 4 * na);
        launch(fn, FM_NW * 32 / 256, 256, q); dtoh(hd, D, 4 * na);
        launch(fn, FM_NW * 32 / 256, 256, q); dtoh(hd2, D, 4 * na);
        long off = 0, apart = 0;
        for (size_t e = 0; e < na; e++) {
            double x = ldexp((double)hd[e], FM_U);
            if (!(x == floor(x)) || fabs(x) >= 4e18) { off++; continue; }
            const int64_t v = (int64_t)x;
            int64_t first = 0;
            for (int i = 0; i < nc; i++) {
                int64_t m = fm_model(&cand[i], cx[e], px + (e * 2 + cand[i].in) * K, K);
                cand[i].hit += m == v;
                if (i == 0) first = m; else if (i == 1) apart += m != first;
            }
        }
        printf("fmma %s class %d (%s): %zu sums, %ld off the grid, two launches %s, exact sum rounds two ways at %ld\n",
               label, ci, cl->name, na, off, memcmp(hd, hd2, 4 * na) ? "DIFFER" : "equal", apart);
        for (int i = 0; i < nc; i++) if (cand[i].kind < 4) printf("fmma %s class %d   %-52s %8ld\n", label, ci, cand[i].name, cand[i].hit);
        for (int top = 0; top < 6; top++) {         /* the six block candidates with the most equal sums */
            int b = -1;
            for (int i = 0; i < nc; i++) if (cand[i].kind == 4 && cand[i].hit >= 0 && (b < 0 || cand[i].hit > cand[b].hit)) b = i;
            if (b < 0) break;
            printf("fmma %s class %d   %-52s %8ld\n", label, ci, cand[b].name, cand[b].hit);
            cand[b].hit = -1;
        }
    }
    free(ha); free(hb); free(hc); free(hd); free(hd2); free(cx); free(px);
}
/* Rate of the three instructions on registers alone: 256 warps queued per multiprocessor of an 84
   multiprocessor card, nrep instructions each, the sums of one feeding the next. */
static void fmma_rate(int reps) {
    static const char *kn[3] = {"pf_t_s8", "pf_t_f16", "pf_t_tf32"}, *what[3] = {"signed bytes, 32 products a sum", "binary16, 16 products a sum", "TF32, 8 products a sum"};
    static const uint32_t wa[3] = {0x01010101u, 0x3C003C00u, 0x3F800000u}, wb[3] = {0x01010101u, 0x0C000C00u, 0x39800000u};
    static const int per[3] = {4096, 2048, 1024};
    const unsigned gx = 2688;
    int nrep = 2048;
    uint32_t a[128], b[64];
    cu_ptr A = dev_alloc(sizeof a), B = dev_alloc(sizeof b), O = dev_alloc(4 * 4096);
    for (int f = 0; f < 3; f++) {
        for (int i = 0; i < 128; i++) a[i] = wa[f];
        for (int i = 0; i < 64; i++) b[i] = wb[f];
        htod(A, a, sizeof a); htod(B, b, sizeof b);
        void *fn = function(kn[f]), *q[] = {&A, &B, &O, &nrep};
        double best = 1e9;
        for (int rep = 0; rep < 5; rep++) { double t0 = now(); for (int i = 0; i < reps; i++) launch_q(fn, gx, 256, q); cu_wait(); double t = (now() - t0) / reps; if (t < best) best = t; }
        const double ins = (double)gx * 8 * nrep / best;
        printf("fmma rate %-34s %9.1f us a launch  %8.1f M instructions/s  %7.2f G products/s\n", what[f], best * 1e6, ins * 1e-6, ins * per[f] * 1e-9);
    }
}
static void fmma_probe(int reps) {
    fmma_form("binary16", "pf_f16", 16, 0);
    fmma_form("TF32", "pf_tf32", 8, 1);
    fmma_rate(reps);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: m3_probe ptx/probe.ptx [REPS] [read|fold|regs]   (regs takes any PTX file of the lane)\n"); return 2; }
    int reps = argc > 2 ? atoi(argv[2]) : 200;
    FILE *f = fopen(argv[1], "rb");
    if (!f) refuse(argv[1], 0);
    fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = (char *)malloc(n + 1), name[128];
    if (!ptx || fread(ptx, 1, n, f) != n) refuse("read PTX", 0);
    ptx[n] = 0; fclose(f);
    if (argc > 4 && !strcmp(argv[3], "regs")) jit_regs = atoi(argv[4]);     /* regs CAP: the table under a cap on registers */
    open_driver(ptx, n, name, (int)sizeof name);
    printf("device %s, %d launches per timing\n", name, reps);
    if (argc > 3 && !strcmp(argv[3], "regs")) { regs_table(ptx); return 0; }
    if (argc > 3 && !strcmp(argv[3], "read")) { read_rate(reps); return 0; }
    if (argc > 3 && !strcmp(argv[3], "fold")) { fold_rate(reps); return 0; }
    if (argc > 3 && !strcmp(argv[3], "batch")) { batch_rate(reps); return 0; }      /* with ptx/probe_batch.ptx */
    if (argc > 3 && !strcmp(argv[3], "mma")) { mma_rate(reps); return 0; }          /* with ptx/probe_mma.ptx */
    if (argc > 3 && !strcmp(argv[3], "fmma")) { fmma_probe(reps); return 0; }       /* with ptx/probe_fmma.ptx */
    if (argc > 3 && !strcmp(argv[3], "tile")) { tile_rate(reps, argc > 4 ? atoi(argv[4]) : 16, argc > 5 ? atoi(argv[5]) : 8); return 0; }    /* with ptx/probe_tile16.ptx, probe_tile32.ptx, or probe_tile16w.ptx and W 16 */
    if (argc > 3 && !strcmp(argv[3], "cal")) { cal_rate(reps, argc > 4 ? atoi(argv[4]) : 84); return 0; }    /* with ptx/probe_cal.ptx; then the count of multiprocessors */
    case_iq4xs("one expert 2048x512", 2048, 512, reps);
    case_iq4xs("16 products 2048x8192", 2048, 8192, reps);     /* gate and up of the 8 experts in one launch */
    case_iq4xs("8 downs 512x16384", 512, 16384, reps);
    case_f32("hc down 8192x260", 8192, 260, reps);
    case_f32("router 2048x256", 2048, 256, reps);
    case_f32("head 2048x248320", 2048, 248320, reps > 20 ? 20 : reps);
    launch_cost(reps);
    return 0;
}
