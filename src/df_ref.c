/* Datum scalar reference. Every other backend must reproduce these bytes.
   Rules: binary32 only; fma by name; one order per reduction; no libm except
   fmaf and sqrtf, which IEEE 754 rounds correctly. Build with contraction off. */
#include "df.h"
#include "df_bits.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- L-5 activation quantization: one scale per 256 elements ---- */

static void act_quant(const float *x, df_act *a) {
    for (int b = 0; b < a->n / DF_QK; b++) {
        const float *xb = x + DF_QK * b;
        int8_t *qb = a->q + DF_QK * b;
        float amax = 0.0f;
        for (int i = 0; i < DF_QK; i++) { float v = fabsf(xb[i]); if (v > amax) amax = v; }
        if (amax == 0.0f) {
            a->d[b] = 0.0f;
            memset(qb, 0, DF_QK);
        } else {
            float inv = 127.0f / amax;
            a->d[b] = amax / 127.0f;
            for (int i = 0; i < DF_QK; i++) {
                float r = rne(xb[i] * inv);
                if (r > 127.0f) r = 127.0f;
                if (r < -127.0f) r = -127.0f;
                qb[i] = (int8_t)r;
            }
        }
        for (int s = 0; s < 8; s++) {
            int32_t t = 0;
            for (int i = 0; i < 32; i++) t += qb[32 * s + i];
            a->sub[8 * b + s] = t;
        }
    }
}

/* ---- L-5 exact-block products ---- */

/* y[r] = left fold over blocks b of fma((float)isum, d_w * d_x, acc);
   isum = sum over the 8 sub-blocks of ls * sum(kv * q), exact in 32 bits. */
static void iq4xs_exact(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y) {
    int nb = n_in / DF_QK;
    for (int r = 0; r < n_out; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = w + (size_t)(r * nb + b) * DF_IQ4XS_BYTES;
            const uint8_t *qs = blk + 8;
            const int8_t *q = a->q + DF_QK * b;
            int32_t isum = 0;
            for (int ib = 0; ib < 8; ib++) {
                int32_t s = 0;
                for (int j = 0; j < 16; j++) {
                    s += df_kv_iq4nl[qs[16 * ib + j] & 15] * q[32 * ib + j];
                    s += df_kv_iq4nl[qs[16 * ib + j] >> 4] * q[32 * ib + j + 16];
                }
                isum += iq4xs_ls(blk, ib) * s;
            }
            acc = fmaf((float)isum, df_half_to_f32(rd16(blk)) * a->d[b], acc);
        }
        y[r] = acc;
    }
}

/* Per block: acc = fma((float)isum1, d * d_x, acc); acc = fma(-(float)isum2, dmin * d_x, acc);
   isum1 = sum sc * sum(q4 * q), isum2 = sum m * sum(q). */
static void q4k_exact(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y) {
    int nb = n_in / DF_QK;
    for (int r = 0; r < n_out; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = w + (size_t)(r * nb + b) * DF_Q4K_BYTES;
            const uint8_t *qs = blk + 16;
            const int8_t *q = a->q + DF_QK * b;
            int sc[8], m[8];
            int32_t isum1 = 0, isum2 = 0;
            df_q4k_scales(blk + 4, sc, m);
            for (int c = 0; c < 4; c++) {
                int32_t s1 = 0, s2 = 0;
                for (int l = 0; l < 32; l++) {
                    s1 += (qs[32 * c + l] & 15) * q[64 * c + l];
                    s2 += (qs[32 * c + l] >> 4) * q[64 * c + 32 + l];
                }
                isum1 += sc[2 * c] * s1 + sc[2 * c + 1] * s2;
            }
            for (int s = 0; s < 8; s++) isum2 += m[s] * a->sub[8 * b + s];
            float dx = a->d[b];
            acc = fmaf((float)isum1, df_half_to_f32(rd16(blk)) * dx, acc);
            acc = fmaf(-(float)isum2, df_half_to_f32(rd16(blk + 2)) * dx, acc);
        }
        y[r] = acc;
    }
}

/* ---- L-5, edition 2: exact integer products against coded weights ---- */

/* The integer sums of one 256-element weight block against its codes. s32[j]: the sum over elements
   32j .. 32j+31 of weight code times activation code, times the integer scale of the sub-block (Q6_K:
   two scales, one per 16 elements). m32[j]: the offset term of Q4_K and Q5_K, the sub-block's offset
   code times the sum of its activation codes. Every value is below 2^24 in magnitude, so its conversion
   to binary32 is exact. Returns 1 when the type has an offset term. */
int df_int_block(int type, const uint8_t *blk, const int8_t *q, const int32_t *sub, int32_t s32[8], int32_t m32[8], float *d, float *dmin) {
    *dmin = 0.0f;
    for (int j = 0; j < 8; j++) m32[j] = 0;
    if (type == 1001 || type == 1002) {   /* edition 3: s = ls * sum(w * q), w = t or 3 t_hi + t_lo; |s| <= 2,064,512 */
        *d = df_half_to_f32(rd16(blk));
        for (int ib = 0; ib < 8; ib++) {
            int32_t s = 0;
            for (int r = 0; r < 32; r++) {
                int j = 32 * ib + r, v = df_pt5_trit(blk[12 + j / 5], j % 5);
                if (type == 1002) v += 3 * df_pt5_trit(blk[64 + j / 5], j % 5);
                s += v * q[j];
            }
            s32[ib] = (int8_t)blk[4 + ib] * s;
        }
        return 0;
    }
    if (type == 23) {
        const uint8_t *qs = blk + 8;
        *d = df_half_to_f32(rd16(blk));
        for (int ib = 0; ib < 8; ib++) {
            int32_t s = 0;
            for (int j = 0; j < 16; j++) {
                s += df_kv_iq4nl[qs[16 * ib + j] & 15] * q[32 * ib + j];
                s += df_kv_iq4nl[qs[16 * ib + j] >> 4] * q[32 * ib + j + 16];
            }
            s32[ib] = iq4xs_ls(blk, ib) * s;
        }
        return 0;
    }
    if (type == 12 || type == 13) {
        const uint8_t *qh = blk + 16, *ql = type == 13 ? blk + 48 : blk + 16;
        int sc[8], m[8];
        *d = df_half_to_f32(rd16(blk)); *dmin = df_half_to_f32(rd16(blk + 2));
        df_q4k_scales(blk + 4, sc, m);
        for (int c = 0; c < 4; c++) {
            int32_t s1 = 0, s2 = 0;
            for (int l = 0; l < 32; l++) {
                int q1 = ql[32 * c + l] & 15, q2 = ql[32 * c + l] >> 4;
                if (type == 13) { q1 += ((qh[l] >> (2 * c)) & 1) << 4; q2 += ((qh[l] >> (2 * c + 1)) & 1) << 4; }
                s1 += q1 * q[64 * c + l];
                s2 += q2 * q[64 * c + 32 + l];
            }
            s32[2 * c] = sc[2 * c] * s1; s32[2 * c + 1] = sc[2 * c + 1] * s2;
        }
        for (int j = 0; j < 8; j++) m32[j] = m[j] * sub[j];
        return 1;
    }
    /* Q6_K: a signed byte scale per 16 weights */
    const int8_t *sc = (const int8_t *)(blk + 192);
    *d = df_half_to_f32(rd16(blk + 208));
    for (int h = 0; h < 2; h++) {
        const uint8_t *ql = blk + 64 * h, *qh = blk + 128 + 32 * h;
        int32_t t[8] = {0};                /* sums over each 16 elements of this half */
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = ((ql[l] & 15) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            t[is] += q1 * q[128 * h + l];
            t[is + 2] += q2 * q[128 * h + l + 32];
            t[is + 4] += q3 * q[128 * h + l + 64];
            t[is + 6] += q4 * q[128 * h + l + 96];
        }
        for (int j = 0; j < 4; j++) s32[4 * h + j] = sc[8 * h + 2 * j] * t[2 * j] + sc[8 * h + 2 * j + 1] * t[2 * j + 1];
    }
    return 0;
}

/* y = W x in the exact form. Term k of a row is its k-th run of 32 elements; it goes to stripe k mod 32:
   p = fma((float)s, d_w * d_x[k], p), then for Q4_K and Q5_K p = fma(-(float)m, dmin * d_x[k], p).
   Stripes start from +0, take their terms in ascending k, and combine in the L-4 tree. */
void df_int_matvec(int type, const uint8_t *w, int n_in, int n_out, const df_act32 *a, float *y) {
    if (type == 8) {                                  /* Q8_0: a scale per 32 weights */
        int nblk = n_in / 32;
        for (int r = 0; r < n_out; r++) {
            float p[DF_STRIPES] = {0};
            for (int b = 0; b < nblk; b++) {
                const uint8_t *blk = w + ((size_t)r * (size_t)nblk + (size_t)b) * 34;
                const int8_t *q = a->q + 32 * b;
                int32_t s = 0;
                for (int j = 0; j < 32; j++) s += (int8_t)blk[2 + j] * q[j];
                p[b & 31] = fmaf((float)s, df_half_to_f32(rd16(blk)) * a->d[b], p[b & 31]);
            }
            y[r] = df_tree32(p);
        }
        return;
    }
    int nblk = n_in / 256;
    size_t bytes = df_row_bytes(type, 256);
    for (int r = 0; r < n_out; r++) {
        float p[DF_STRIPES] = {0};
        for (int b = 0; b < nblk; b++) {
            const uint8_t *blk = w + ((size_t)r * (size_t)nblk + (size_t)b) * bytes;
            int32_t s32[8], m32[8];
            float d, dmin;
            int has_min = df_int_block(type, blk, a->q + 256 * b, a->sub + 8 * b, s32, m32, &d, &dmin);
            for (int j = 0; j < 8; j++) {
                int k = 8 * b + j;
                p[k & 31] = fmaf((float)s32[j], d * a->d[k], p[k & 31]);
                if (has_min) p[k & 31] = fmaf(-(float)m32[j], dmin * a->d[k], p[k & 31]);
            }
        }
        y[r] = df_tree32(p);
    }
}

static float dot(const float *a, const float *b, int n) {
    float p[DF_STRIPES] = {0};
    for (int k = 0; k < n; k++) p[k & 31] = fmaf(a[k], b[k], p[k & 31]);
    return df_tree32(p);
}

/* L-4 for many pairs, the definition: Y[t][r] = dot(row r of W, vector t of X). */
static void dots(const float *W, int ldw, int rows, const float *X, int ldx, int nv, int n, float *Y, int ldy) {
    for (int t = 0; t < nv; t++)
        for (int r = 0; r < rows; r++) Y[(size_t)t * ldy + r] = dot(W + (size_t)r * ldw, X + (size_t)t * ldx, n);
}

static void quant_float(const uint8_t *w, int bytes, void (*dec)(const uint8_t *, float *),
                        int n_in, int n_out, const float *x, float *y) {
    int nb = n_in / DF_QK;
    float t[DF_QK];
    for (int r = 0; r < n_out; r++) {
        float p[DF_STRIPES] = {0};
        for (int b = 0; b < nb; b++) {
            dec(w + (size_t)(r * nb + b) * bytes, t);
            for (int k = 0; k < DF_QK; k++) p[k & 31] = fmaf(t[k], x[DF_QK * b + k], p[k & 31]);
        }
        y[r] = df_tree32(p);
    }
}
static void iq4xs_float(const uint8_t *w, int n_in, int n_out, const float *x, float *y) { quant_float(w, DF_IQ4XS_BYTES, df_iq4xs_decode, n_in, n_out, x, y); }
static void q4k_float(const uint8_t *w, int n_in, int n_out, const float *x, float *y) { quant_float(w, DF_Q4K_BYTES, df_q4k_decode, n_in, n_out, x, y); }

static void bf16_matvec(const uint16_t *w, int n_in, int n_out, const float *x, float *y) {
    for (int r = 0; r < n_out; r++) {
        float p[DF_STRIPES] = {0};
        for (int k = 0; k < n_in; k++)
            p[k & 31] = fmaf(bits_f32((uint32_t)w[(size_t)r * n_in + k] << 16), x[k], p[k & 31]);
        y[r] = df_tree32(p);
    }
}

static void f32_matvec(const float *w, int n_in, int n_out, const float *x, float *y) {
    for (int r = 0; r < n_out; r++) y[r] = dot(w + (size_t)r * n_in, x, n_in);
}

/* Any storage type: decode a row, then the dot. */
static void matvec(int type, const void *w, int n_in, int n_out, const float *x, float *y) {
    size_t rb = df_row_bytes(type, n_in);
    float *t = (float *)malloc((size_t)n_in * sizeof *t);
    for (int r = 0; r < n_out; r++) {
        df_row_decode(type, (const uint8_t *)w + (size_t)r * rb, n_in, t);
        y[r] = dot(t, x, n_in);
    }
    free(t);
}

static float sum(const float *x, int n) {
    float p[DF_STRIPES] = {0};
    for (int i = 0; i < n; i++) p[i & 31] = p[i & 31] + x[i];
    return df_tree32(p);
}

static float sumsq(const float *x, int n) { return dot(x, x, n); }

static void rmsnorm(const float *x, const float *g, int n, float eps, float *y) {
    float r = 1.0f / sqrtf(sumsq(x, n) / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = (x[i] * r) * g[i];
}

static void expv(const float *x, int n, float *y) {
    for (int i = 0; i < n; i++) y[i] = df_exp1(x[i]);
}

static void softmax(const float *x, int n, float *y) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    for (int i = 0; i < n; i++) y[i] = df_exp1(x[i] - m);
    float s = sum(y, n);
    for (int i = 0; i < n; i++) y[i] = y[i] / s;
}

const df_kernels df_ref = {"ref", act_quant, iq4xs_exact, q4k_exact, iq4xs_float, q4k_float,
                           bf16_matvec, f32_matvec, sum, sumsq, rmsnorm, expv, softmax, df_topk, matvec, dot,
    df_act32_quant, df_int_matvec, dots};
