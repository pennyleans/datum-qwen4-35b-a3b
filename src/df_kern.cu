/* detfloat device kernels. clang compiles this file to PTX (build_ptx.sh); the PTX text in
   ptx/df_kern.ptx is the artifact a card runs, loaded through the driver with no toolkit.
   Same operations in the same order as df_ref.c. Every float instruction in the PTX carries
   an explicit .rn, which the PTX rules forbid the driver to fuse or reorder
   (tools/check_ptx.py refuses any other float instruction). */
#include "df_dev.h"

/* The same tree across the 32 lanes of a warp: one warp per output, lane s holds stripe s.
   After the five steps every lane holds the sum; lane 0 writes it. */
#ifdef DF_EMU
static float df_emu_part[32];
DEV void finish(float acc, int s, float *out) {
    df_emu_part[s] = acc;
    if (s == 31) *out = tree32a(df_emu_part);
}
#else
DEV void finish(float acc, int s, float *out) {
    acc = acc + __nvvm_shfl_sync_bfly_f32(0xffffffffu, acc, 16, 31);
    acc = acc + __nvvm_shfl_sync_bfly_f32(0xffffffffu, acc, 8, 31);
    acc = acc + __nvvm_shfl_sync_bfly_f32(0xffffffffu, acc, 4, 31);
    acc = acc + __nvvm_shfl_sync_bfly_f32(0xffffffffu, acc, 2, 31);
    acc = acc + __nvvm_shfl_sync_bfly_f32(0xffffffffu, acc, 1, 31);
    if (s == 0) *out = acc;
}
#endif

/* One thread per 256 block. */
KERNEL k_act_quant(const float *x, i8 *q, float *d, int *sub, int nblocks) {
    int b = tid();
    if (b >= nblocks) return;
    const float *xb = x + 256 * b;
    i8 *qb = q + 256 * b;
    float amax = 0.0f;
    for (int i = 0; i < 256; i++) { float v = __builtin_fabsf(xb[i]); if (v > amax) amax = v; }
    if (amax == 0.0f) {
        d[b] = 0.0f;
        for (int i = 0; i < 256; i++) qb[i] = 0;
    } else {
        float inv = 127.0f / amax;
        d[b] = amax / 127.0f;
        for (int i = 0; i < 256; i++) {
            float r = rne(xb[i] * inv);
            if (r > 127.0f) r = 127.0f;
            if (r < -127.0f) r = -127.0f;
            qb[i] = (i8)(int)r;
        }
    }
    for (int s = 0; s < 8; s++) {
        int t = 0;
        for (int i = 0; i < 32; i++) t += qb[32 * s + i];
        sub[8 * b + s] = t;
    }
}

/* One thread per output row for the two exact-block kernels. */
KERNEL k_iq4xs_exact(const u8 *w, const i8 *q, const float *d, float *y, int nb, int n_out) {
    int r = tid();
    if (r >= n_out) return;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const u8 *blk = w + (unsigned long)(r * nb + b) * 136;
        const u8 *qs = blk + 8;
        const i8 *qb = q + 256 * b;
        int isum = 0;
        for (int ib = 0; ib < 8; ib++) {
            int s = 0;
            for (int j = 0; j < 16; j++) {
                s += kv(qs[16 * ib + j] & 15) * qb[32 * ib + j];
                s += kv(qs[16 * ib + j] >> 4) * qb[32 * ib + j + 16];
            }
            isum += iq4xs_ls(blk, ib) * s;
        }
        acc = FMA((float)isum, half_to_f32(rd16(blk)) * d[b], acc);
    }
    y[r] = acc;
}

KERNEL k_q4k_exact(const u8 *w, const i8 *q, const float *d, const int *sub, float *y, int nb, int n_out) {
    int r = tid();
    if (r >= n_out) return;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const u8 *blk = w + (unsigned long)(r * nb + b) * 144;
        const u8 *qs = blk + 16;
        const i8 *qb = q + 256 * b;
        int sc[8], m[8];
        int isum1 = 0, isum2 = 0;
        q4k_scales(blk + 4, sc, m);
        for (int c = 0; c < 4; c++) {
            int s1 = 0, s2 = 0;
            for (int l = 0; l < 32; l++) {
                s1 += (qs[32 * c + l] & 15) * qb[64 * c + l];
                s2 += (qs[32 * c + l] >> 4) * qb[64 * c + 32 + l];
            }
            isum1 += sc[2 * c] * s1 + sc[2 * c + 1] * s2;
        }
        for (int s = 0; s < 8; s++) isum2 += m[s] * sub[8 * b + s];
        float dx = d[b];
        acc = FMA((float)isum1, half_to_f32(rd16(blk)) * dx, acc);
        acc = FMA(-(float)isum2, half_to_f32(rd16(blk + 2)) * dx, acc);
    }
    y[r] = acc;
}

/* One warp per output row from here to k_f32_matvec: thread t is row t / 32, stripe t mod 32.
   Launch with a block size that is a multiple of 32. */
KERNEL k_iq4xs_float(const u8 *w, const float *x, float *y, int nb, int n_out) {
    int t = tid(), r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const u8 *blk = w + ((unsigned long)r * (unsigned long)nb + (unsigned long)b) * 136;
        const u8 *qs = blk + 8;
        const float *xb = x + 256 * b;
        float dw = half_to_f32(rd16(blk));
        for (int ib = 0; ib < 8; ib++) {
            u32 byte = qs[16 * ib + (s & 15)];
            float dl = dw * (float)iq4xs_ls(blk, ib);
            acc = FMA(dl * (float)kv(s < 16 ? byte & 15 : byte >> 4), xb[32 * ib + s], acc);
        }
    }
    finish(acc, s, y + r);
}

KERNEL k_q4k_float(const u8 *w, const float *x, float *y, int nb, int n_out) {
    int t = tid(), r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const u8 *blk = w + ((unsigned long)r * (unsigned long)nb + (unsigned long)b) * 144;
        const u8 *qs = blk + 16;
        const float *xb = x + 256 * b;
        float dw = half_to_f32(rd16(blk)), dmin = half_to_f32(rd16(blk + 2));
        int sc[8], m[8];
        q4k_scales(blk + 4, sc, m);
        for (int c = 0; c < 4; c++) {
            u32 byte = qs[32 * c + s];
            float d1 = dw * (float)sc[2 * c], m1 = dmin * (float)m[2 * c];
            float d2 = dw * (float)sc[2 * c + 1], m2 = dmin * (float)m[2 * c + 1];
            acc = FMA(FMA(d1, (float)(byte & 15), -m1), xb[64 * c + s], acc);
            acc = FMA(FMA(d2, (float)(byte >> 4), -m2), xb[64 * c + 32 + s], acc);
        }
    }
    finish(acc, s, y + r);
}

KERNEL k_bf16_matvec(const unsigned short *w, const float *x, float *y, int n_in, int n_out) {
    int t = tid(), r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    const unsigned short *wr = w + (unsigned long)r * (unsigned long)n_in;
    float acc = 0.0f;
    for (int k = s; k < n_in; k += 32) acc = FMA(bits_f32((u32)wr[k] << 16), x[k], acc);
    finish(acc, s, y + r);
}

KERNEL k_f32_matvec(const float *w, const float *x, float *y, int n_in, int n_out) {
    int t = tid(), r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    const float *wr = w + (unsigned long)r * (unsigned long)n_in;
    float acc = 0.0f;
    for (int k = s; k < n_in; k += 32) acc = FMA(wr[k], x[k], acc);
    finish(acc, s, y + r);
}

/* 32 threads: thread j folds x[j], x[j+32], ... in ascending order. sq = 1 sums squares. */
KERNEL k_stripes(const float *x, float *s, int n, int sq) {
    int j = tid();
    if (j >= 32) return;
    float acc = 0.0f;
    if (sq) for (int i = j; i < n; i += 32) acc = FMA(x[i], x[i], acc);
    else for (int i = j; i < n; i += 32) acc = acc + x[i];
    s[j] = acc;
}

/* One thread. */
KERNEL k_tree(const float *s, float *out) {
    if (tid() == 0) out[0] = tree32a(s);
}

/* One thread per element from here on, except k_max. */
KERNEL k_rmsnorm(const float *x, const float *g, const float *s, float *y, int n, float eps) {
    int i = tid();
    if (i >= n) return;
    float r = 1.0f / __builtin_sqrtf(tree32a(s) / (float)n + eps);
    y[i] = (x[i] * r) * g[i];
}

KERNEL k_exp(const float *x, float *y, int n) {
    int i = tid();
    if (i < n) y[i] = exp1(x[i]);
}

/* One thread: the first largest element. */
KERNEL k_max(const float *x, float *out, int n) {
    if (tid() != 0) return;
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    out[0] = m;
}

KERNEL k_exp_sub(const float *x, const float *m, float *y, int n) {
    int i = tid();
    if (i < n) y[i] = exp1(x[i] - m[0]);
}

KERNEL k_div(float *y, const float *s, int n) {
    int i = tid();
    if (i < n) y[i] = y[i] / tree32a(s);
}

/* All 2^32 inputs of exp, a chunk at a time: y[i] = exp1(bits(base + i)). */
KERNEL k_exp_bits(float *y, u32 base, int n) {
    int i = tid();
    if (i < n) y[i] = exp1(bits_f32(base + (u32)i));
}
