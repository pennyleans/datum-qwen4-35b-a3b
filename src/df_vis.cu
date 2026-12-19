/* The vision tower on the card (VISION.md): ptx/df_vis.ptx, its own module, so the forward pass's PTX
 * does not change. Each kernel does the operations of df_vis.c in the same order, so the rows equal the
 * CPU's byte for byte. With DF_EMU this file is part of df_fwd_emu.cpp (after df_fwd.cu, whose warp
 * helpers it then uses) and runs on the host. */
#ifndef DF_EMU
#include "df_dev.h"
#define UNROLL_ALL _Pragma("clang loop unroll(full)")
/* The warp helpers of df_fwd.cu, the same text (this module is built alone). */
DEV float *sm_warp(void) { static __attribute__((shared)) float sm[8 * 1024]; return sm + 1024 * (__nvvm_read_ptx_sreg_tid_x() >> 5); }
#define SM_WARP() sm_warp()
#define WSYNC() __nvvm_bar_warp_sync(0xffffffffu)
#define SHFL(v, h) __nvvm_shfl_sync_bfly_f32(0xffffffffu, v, h, 31)
DEV float wsum(float v, int s) {
    (void)s;
    v = v + SHFL(v, 16); v = v + SHFL(v, 8); v = v + SHFL(v, 4); v = v + SHFL(v, 2); v = v + SHFL(v, 1);
    return v;
}
DEV float wmax(float v, int s) {
    (void)s;
    for (int h = 16; h >= 1; h >>= 1) { float o = SHFL(v, h); v = o > v ? o : v; }
    return v;
}
DEV float tree32r(const float *p) {
    float q[32];
    UNROLL_ALL for (int j = 0; j < 32; j++) q[j] = p[j];
    UNROLL_ALL for (int h = 16; h >= 1; h >>= 1) UNROLL_ALL for (int j = 0; j < h; j++) q[j] = q[j] + q[j + h];
    return q[0];
}
DEV float trees32(const float *v, int n, int s) {
    float *sm = SM_WARP(), p[32];
    UNROLL_ALL for (int d = 0; d < n; d++) sm[32 * s + ((d + s) & 31)] = v[d];
    WSYNC();
    UNROLL_ALL for (int st = 0; st < 32; st++) p[st] = sm[32 * st + ((s + st) & 31)];
    WSYNC();
    return tree32r(p);
}
DEV float sigmoid1(float x) { return 1.0f / (1.0f + exp1(-x)); }
#endif

/* An element of a weight row: BF16 (GGUF type 30) or binary32 (type 0). */
DEV float vis_w(const u8 *w, int type, long i) {
    return type ? bits_f32((u32)((const unsigned short *)w)[i] << 16) : ((const float *)w)[i];
}

/* Y[t * ldy + r] = dot(row r of W, X[t]), then + b[r] (op 1) or * scale (op 2), for r < rows and t < nv.
 * A warp takes 8 rows by 8 vectors; lane s holds stripe s of the 64 sums (terms k = s, s + 32, ..., ascending,
 * none past n), and trees32 gives each its L-4 tree: the bytes of dot. Threads: 32 per tile. */
KERNEL k_vis_mm(const u8 *W, int wtype, int ldw, int rows, const float *X, int ldx, int nv, int n, float *Y, int ldy,
                const float *b, float scale, int op) {
    const int g = tid(), s = g & 31, w = g >> 5, tr = (rows + 7) / 8, tv = (nv + 7) / 8;
    if (w >= tr * tv) return;
    const int r0 = w % tr * 8, t0 = w / tr * 8;
    float p[64];
    UNROLL_ALL for (int d = 0; d < 64; d++) p[d] = 0.0f;
    for (int k = s; k < n; k += 32) {
        float xv[8], wv[8];
        UNROLL_ALL for (int t = 0; t < 8; t++) xv[t] = t0 + t < nv ? X[(long)(t0 + t) * ldx + k] : 0.0f;
        UNROLL_ALL for (int r = 0; r < 8; r++) wv[r] = r0 + r < rows ? vis_w(W, wtype, (long)(r0 + r) * ldw + k) : 0.0f;
        UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int t = 0; t < 8; t++) p[8 * r + t] = FMA(wv[r], xv[t], p[8 * r + t]);
    }
    UNROLL_ALL for (int h = 0; h < 2; h++) {
        float y = trees32(p + 32 * h, 32, s);
        const int r = r0 + 4 * h + s / 8, t = t0 + s % 8;
        if (op == 1 && r < rows) y = y + b[r];
        else if (op == 2) y = y * scale;
        if (r < rows && t < nv) Y[(long)t * ldy + r] = y;
    }
}

/* LayerNorm of nv vectors of n (df_layernorm): a warp per vector. Threads: 32 nv. */
KERNEL k_vis_ln(const float *X, const float *wt, const float *bs, float *Y, int n, int nv, float eps) {
    const int g = tid(), s = g & 31, v = g >> 5;
    if (v >= nv) return;
    const float *x = X + (long)v * n;
    float *y = Y + (long)v * n, p = 0.0f;
    for (int k = s; k < n; k += 32) p = p + x[k];
    const float mean = wsum(p, s) / (float)n;
    p = 0.0f;
    for (int k = s; k < n; k += 32) { float d = x[k] - mean; y[k] = d; p = FMA(d, d, p); }
    const float r = 1.0f / __builtin_sqrtf(wsum(p, s) / (float)n + eps);
    for (int k = s; k < n; k += 32) y[k] = ((y[k] * r) * wt[k]) + bs[k];
}

/* Rotation of the queries and keys of each patch and head (rope72 of df_vis.c), and the values laid out
 * by head and element (vt[(h * D + d) * n + i]). cs: [p][18] cos, sin pairs; py, px: each patch's row and
 * column. Threads: n * nh. */
KERNEL k_vis_rope(float *U, float *VT, const float *cs, const int *py, const int *px, int n, int nh, int E) {
    const int g = tid();
    if (g >= n * nh) return;
    const int i = g / nh, h = g % nh, D = 72;
    float *r = U + (long)i * 3 * E;
    const float *cy = cs + py[i] * 36, *cx = cs + px[i] * 36;
    for (int part = 0; part < 2; part++) {
        float *q = r + part * E + h * D;
        for (int k = 0; k < 36; k++) {
            const float *t = k < 18 ? cy + 2 * k : cx + 2 * (k - 18);
            float x0 = q[k], x1 = q[k + 36];
            q[k] = x0 * t[0] - x1 * t[1];
            q[k + 36] = x0 * t[1] + x1 * t[0];
        }
    }
    for (int d = 0; d < D; d++) VT[((long)h * D + d) * n + i] = r[2 * E + h * D + d];
}

/* Softmax of nv rows of n in place (the kernel set's softmax): the largest, exp1 of each less it, the
 * L-4 sum, each divided by it. A warp per row. Threads: 32 nv. */
KERNEL k_vis_softmax(float *S, int n, int nv) {
    const int g = tid(), s = g & 31, v = g >> 5;
    if (v >= nv) return;
    float *x = S + (long)v * n, m = x[0];
    for (int k = s; k < n; k += 32) m = x[k] > m ? x[k] : m;
    m = wmax(m, s);
    float p = 0.0f;
    for (int k = s; k < n; k += 32) { float e = exp1(x[k] - m); x[k] = e; p = p + e; }
    const float t = wsum(p, s);
    for (int k = s; k < n; k += 32) x[k] = x[k] / t;
}

/* u = gelu1(u) for n elements (df_gelu1). Threads: n. */
KERNEL k_vis_gelu(float *U, long n) {
    const long g = tid();
    if (g >= n) return;
    const float x = U[g], u = (0x1.988454p+0f * x) * (1.0f + (0x1.6e4e26p-5f * x) * x);
    U[g] = x * sigmoid1(u);
}

/* x = x + t for n elements. Threads: n. */
KERNEL k_vis_add(float *X, const float *T, long n) {
    const long g = tid();
    if (g < n) X[g] = X[g] + T[g];
}

/* The patch embedding: x = ((t + a) + pb[e]) + pos, pos gathered per patch. Threads: n E. */
KERNEL k_vis_embed(float *X, const float *T, const float *A, const float *pb, const float *pos, long n, int E) {
    const long g = tid();
    if (g < n) X[g] = ((T[g] + A[g]) + pb[g % E]) + pos[g];
}
