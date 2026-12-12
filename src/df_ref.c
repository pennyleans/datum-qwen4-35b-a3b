/* detfloat scalar reference. Every other backend must reproduce these bytes.
   Rules: binary32 only; fma by name; one order per reduction; no libm except
   fmaf and sqrtf, which IEEE 754 rounds correctly. Build with contraction off. */
#include "df.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

const int8_t df_kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static float bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

/* binary16 to binary32, exact, in integers. */
float df_half_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) {
        if (m == 0) return bits_f32(s);
        e = 1;
        while (!(m & 1024)) { m <<= 1; e--; }
        m &= 1023;
        return bits_f32(s | ((e + 112) << 23) | (m << 13));
    }
    if (e == 31) return bits_f32(s | 0x7F800000u | (m << 13));
    return bits_f32(s | ((e + 112) << 23) | (m << 13));
}

/* Round to the nearest integer, ties to even, for |v| <= 2^22. Two adds. */
static float rne(float v) {
    float t = v + 12582912.0f;
    return t - 12582912.0f;
}

/* ---- block decoders ---- */

void df_q4k_scales(const uint8_t *q, int sc[8], int m[8]) {
    for (int j = 0; j < 4; j++) { sc[j] = q[j] & 63; m[j] = q[j + 4] & 63; }
    for (int j = 4; j < 8; j++) {
        sc[j] = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static int iq4xs_ls(const uint8_t *blk, int ib) {
    uint16_t sh = rd16(blk + 2);
    const uint8_t *sl = blk + 4;
    return (((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
}

/* w = (d * ls) * kv: two multiplies in this order. */
void df_iq4xs_decode(const uint8_t *blk, float *w) {
    float d = df_half_to_f32(rd16(blk));
    const uint8_t *qs = blk + 8;
    for (int ib = 0; ib < 8; ib++) {
        float dl = d * (float)iq4xs_ls(blk, ib);
        for (int j = 0; j < 16; j++) {
            w[32 * ib + j] = dl * (float)df_kv_iq4nl[qs[16 * ib + j] & 15];
            w[32 * ib + j + 16] = dl * (float)df_kv_iq4nl[qs[16 * ib + j] >> 4];
        }
    }
}

/* w = fma(d * sc, q, -(dmin * m)). */
void df_q4k_decode(const uint8_t *blk, float *w) {
    float d = df_half_to_f32(rd16(blk)), dmin = df_half_to_f32(rd16(blk + 2));
    const uint8_t *qs = blk + 16;
    int sc[8], m[8];
    df_q4k_scales(blk + 4, sc, m);
    for (int c = 0; c < 4; c++) {
        float d1 = d * (float)sc[2 * c], m1 = dmin * (float)m[2 * c];
        float d2 = d * (float)sc[2 * c + 1], m2 = dmin * (float)m[2 * c + 1];
        for (int l = 0; l < 32; l++) {
            w[64 * c + l] = fmaf(d1, (float)(qs[32 * c + l] & 15), -m1);
            w[64 * c + 32 + l] = fmaf(d2, (float)(qs[32 * c + l] >> 4), -m2);
        }
    }
}

/* Q5_K: w = fma(d * sc, q, -(dmin * m)), q in 0..31. */
void df_q5k_decode(const uint8_t *blk, float *w) {
    float d = df_half_to_f32(rd16(blk)), dmin = df_half_to_f32(rd16(blk + 2));
    const uint8_t *qh = blk + 16, *ql = blk + 48;
    int sc[8], m[8];
    df_q4k_scales(blk + 4, sc, m);
    for (int c = 0; c < 4; c++) {
        float d1 = d * (float)sc[2 * c], m1 = dmin * (float)m[2 * c];
        float d2 = d * (float)sc[2 * c + 1], m2 = dmin * (float)m[2 * c + 1];
        for (int l = 0; l < 32; l++) {
            int q1 = (ql[32 * c + l] & 15) + (((qh[l] >> (2 * c)) & 1) << 4);
            int q2 = (ql[32 * c + l] >> 4) + (((qh[l] >> (2 * c + 1)) & 1) << 4);
            w[64 * c + l] = fmaf(d1, (float)q1, -m1);
            w[64 * c + 32 + l] = fmaf(d2, (float)q2, -m2);
        }
    }
}

/* Q6_K: w = (d * sc) * q, q in -32..31, sc a signed byte per 16 elements. */
void df_q6k_decode(const uint8_t *blk, float *w) {
    const uint8_t *ql = blk, *qh = blk + 128;
    const int8_t *sc = (const int8_t *)(blk + 192);
    float d = df_half_to_f32(rd16(blk + 208));
    for (int h = 0; h < 2; h++, ql += 64, qh += 32, sc += 8, w += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = ((ql[l] & 15) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            w[l] = (d * (float)sc[is]) * (float)q1;
            w[l + 32] = (d * (float)sc[is + 2]) * (float)q2;
            w[l + 64] = (d * (float)sc[is + 4]) * (float)q3;
            w[l + 96] = (d * (float)sc[is + 6]) * (float)q4;
        }
    }
}

/* Q8_0: 32 elements, w = d * q. */
void df_q8_decode(const uint8_t *blk, float *w) {
    float d = df_half_to_f32(rd16(blk));
    for (int j = 0; j < 32; j++) w[j] = d * (float)(int8_t)blk[2 + j];
}

/* One row of n elements of any supported storage type, as binary32 (L-2). */
void df_row_decode(int type, const uint8_t *row, int n, float *w) {
    switch (type) {
        case 0: memcpy(w, row, (size_t)n * 4); break;
        case 1: for (int k = 0; k < n; k++) w[k] = df_half_to_f32(rd16(row + 2 * k)); break;
        case 30: for (int k = 0; k < n; k++) w[k] = bits_f32((uint32_t)rd16(row + 2 * k) << 16); break;
        case 8: for (int b = 0; b < n / 32; b++) df_q8_decode(row + 34 * b, w + 32 * b); break;
        case 12: for (int b = 0; b < n / 256; b++) df_q4k_decode(row + DF_Q4K_BYTES * b, w + 256 * b); break;
        case 13: for (int b = 0; b < n / 256; b++) df_q5k_decode(row + DF_Q5K_BYTES * b, w + 256 * b); break;
        case 14: for (int b = 0; b < n / 256; b++) df_q6k_decode(row + DF_Q6K_BYTES * b, w + 256 * b); break;
        case 23: for (int b = 0; b < n / 256; b++) df_iq4xs_decode(row + DF_IQ4XS_BYTES * b, w + 256 * b); break;
        default: memset(w, 0, (size_t)n * 4); break;     /* callers check the type first */
    }
}

size_t df_row_bytes(int type, int n) {
    switch (type) {
        case 0: return (size_t)n * 4;
        case 1: case 30: return (size_t)n * 2;
        case 8: return (size_t)(n / 32) * 34;
        case 12: return (size_t)(n / 256) * DF_Q4K_BYTES;
        case 13: return (size_t)(n / 256) * DF_Q5K_BYTES;
        case 14: return (size_t)(n / 256) * DF_Q6K_BYTES;
        case 23: return (size_t)(n / 256) * DF_IQ4XS_BYTES;
        default: return 0;
    }
}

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

/* ---- L-5, edition 2: exact integer products against coded weights ----
   Activations become 8-bit codes with one scale per 32 elements. A product is then a sum of integers
   per 32 elements (exact, any order), and one or two fused steps per 32 elements into the L-4 stripes. */

/* Codes and scales. A block with a non-finite element gets the scale NaN and codes 0, so every product
   that reads it is NaN and the refusal of L-1 sees it. A block whose largest magnitude is below 2^-100
   is a zero block (codes 0, scale 0); above that 127 / amax and amax / 127 are finite and normal. */
void df_act32_quant(const float *x, df_act32 *a) {
    for (int b = 0; b < a->n / 32; b++) {
        const float *xb = x + 32 * b;
        int8_t *qb = a->q + 32 * b;
        float amax = 0.0f; int bad = 0; int32_t t = 0;
        for (int i = 0; i < 32; i++) { float v = fabsf(xb[i]); if (!(v - v == 0.0f)) bad = 1; if (v > amax) amax = v; }
        if (bad || amax < 0x1p-100f) {
            a->d[b] = bad ? (float)NAN : 0.0f;
            memset(qb, 0, 32);
        } else {
            float inv = 127.0f / amax;
            a->d[b] = amax / 127.0f;
            for (int i = 0; i < 32; i++) {
                float r = rne(xb[i] * inv);
                if (r > 127.0f) r = 127.0f;
                if (r < -127.0f) r = -127.0f;
                qb[i] = (int8_t)r;
                t += qb[i];
            }
        }
        a->sub[b] = t;
    }
}

/* Rows of a coded tensor are whole weight blocks: 32 elements for Q8_0, 256 for the others. */
int df_int_covers(int type, int n_in) {
    if (type == 8) return n_in > 0 && n_in % 32 == 0;
    return (type == 12 || type == 13 || type == 14 || type == 23) && n_in > 0 && n_in % 256 == 0;
}

/* The integer sums of one 256-element weight block against its codes. s32[j]: the sum over elements
   32j .. 32j+31 of weight code times activation code, times the integer scale of the sub-block (Q6_K:
   two scales, one per 16 elements). m32[j]: the offset term of Q4_K and Q5_K, the sub-block's offset
   code times the sum of its activation codes. Every value is below 2^24 in magnitude, so its conversion
   to binary32 is exact. Returns 1 when the type has an offset term. */
int df_int_block(int type, const uint8_t *blk, const int8_t *q, const int32_t *sub, int32_t s32[8], int32_t m32[8], float *d, float *dmin) {
    *dmin = 0.0f;
    for (int j = 0; j < 8; j++) m32[j] = 0;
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

/* ---- L-5, edition 3 (draft; not the law yet): one integer per output ----
   Edition 2 orders one or two float steps per 32 elements, because the file's block scales and the
   activations' scales per 32 are binary32 values. Here every scale is an integer or a power of two,
   so a whole row is one sum of integers, exact in 64 bits in any order, and an output takes one
   conversion and two multiplies by powers of two. No division, no fused step.
   Activations, per run of 32 with largest magnitude a: the run's scale is m * 2^h with m in 4..7,
   the least such with a <= 127 * m * 2^h (a scale in quarter steps, so the largest code lies in
   (101.6, 127]). Codes q = rne(x * (R * 2^-h)), R the binary32 nearest 1 / m; R * 2^-h is one binary32
   and the product one multiply (|q| <= 127). A run below 2^-100: codes 0, h = -110, m = 4 (under
   every other run's h, and 2^(G - 1) stays a normal number). A run with a non-finite element:
   codes 0, h = 127. a->d[k] holds 4 h + m - 4. G = the vector's largest h.
   Weights (df_row_unit3): P = 2^ex, the power of two just above the row's largest block scale (|d|,
   and |dmin| for Q4_K and Q5_K); a block's scale becomes the integer W = rne(d * 2^15 / P), 16 bits
   (a binary16 scale within a factor 16 of the row's largest keeps every bit).
   A run's integers come to the vector's unit before they take the block's scale: with r = G - h,
   a = floor(s * 2 m * 2^-r) for the run's sum s of weight codes times activation codes, sub-block
   scale included (|s| < 2^24, so |a| < 2^24 * 14 < 2^28 and the eight runs of a block sum in 32
   bits), and M = floor(t * 2 m * 2^-r) for the run's sum t of activation codes, times the run's
   offset code. S = the sum over runs of W * a - Wmin * (offset code * M), exact in 64 bits in any
   order and any grouping (|S| < 2^53 for rows of at most 16,384 elements).
   y = ((float)S * 2^(G - 1)) * 2^(ex - 15); G = 127, or a block scale of the row that is not finite: y = NaN. */
static const float ed3_rm[4] = {0.25f, 0x1.99999ap-3f, 0x1.555556p-3f, 0x1.24924ap-3f};
#ifdef DF_ED3_STATS
long long df_ed3_r[41];
#endif
int df_act3_quant(const float *x, df_act32 *a) {
    int G = -110;
    for (int b = 0; b < a->n / 32; b++) {
        const float *xb = x + 32 * b;
        int8_t *qb = a->q + 32 * b;
        float amax = 0.0f; int bad = 0, g = -110, mm = 0; int32_t t = 0;
        for (int i = 0; i < 32; i++) { float v = fabsf(xb[i]); if (!(v - v == 0.0f)) bad = 1; if (v > amax) amax = v; }
        memset(qb, 0, 32);
        if (bad) g = 127;
        else if (!(amax < 0x1p-100f)) {
            int E, m = 4; const float f = frexpf(amax, &E);
            if (f <= 635.0f / 1024.0f) { m = 5; g = E - 10; }
            else if (f <= 762.0f / 1024.0f) { m = 6; g = E - 10; }
            else if (f <= 889.0f / 1024.0f) { m = 7; g = E - 10; }
            else if (f <= 1016.0f / 1024.0f) g = E - 9;
            else { m = 5; g = E - 9; }
            mm = m - 4;
            const float sc = ldexpf(ed3_rm[mm], -g);
            for (int i = 0; i < 32; i++) { qb[i] = (int8_t)rne(xb[i] * sc); t += qb[i]; }
        }
        a->d[b] = (float)(4 * g + mm); a->sub[b] = t;
        if (g > G) G = g;
    }

#ifdef DF_ED3_STATS     /* how far under the vector's unit its runs lie: df_ed3_r[min(G - g, 39)], empty runs in [40] */
    for (int b = 0; b < a->n / 32; b++) {
        const int g = ((int)a->d[b] - ((int)a->d[b] & 3)) / 4, i = g == -110 ? 40 : G - g < 39 ? G - g : 39;
        #pragma omp atomic
        df_ed3_r[i]++;
    }
#endif
    return G;
}
/* The scales of a coded row of n_in elements on the row's unit, as integers: W[b] for the run b of a
   Q8_0 row, W[2 b] and W[2 b + 1] for the scale and the offset scale of block b of the other types.
   Returns ex, with 2^ex just above the largest magnitude among them (0 when all are 0); 127 when one
   is not finite (it takes W 0, and the row's outputs are NaN). */
int df_row_unit3(int type, const uint8_t *row, int n_in, int16_t *W) {
    const int per = type == 8 ? 1 : 2, nblk = type == 8 ? n_in / 32 : n_in / 256;
    const size_t bytes = type == 8 ? 34 : df_row_bytes(type, 256);
    float m = 0.0f; int bad = 0, ex = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < per * nblk; i++) {
            const uint8_t *blk = row + (size_t)(i / per) * bytes;
            const float d = i % per ? (type == 12 || type == 13 ? df_half_to_f32(rd16(blk + 2)) : 0.0f)
                                    : df_half_to_f32(rd16(type == 14 ? blk + 208 : blk));
            const float v = fabsf(d);
            if (pass) W[i] = v - v == 0.0f ? (int16_t)rne(ldexpf(d, 15 - ex)) : 0;
            else if (!(v - v == 0.0f)) bad = 1;
            else if (v > m) m = v;
        }
        if (!pass && m > 0.0f) (void)frexpf(m, &ex);
    }
    return bad ? 127 : ex;
}
/* Run k's integer v on the vector's unit: floor(v * m * 2^(1 - r)), r = G - h >= 0, |v| < 2^24, as
   (v * 2 m) shifted right by r, at most 31. */
static int32_t to_unit(int32_t v, const df_act32 *a, int k, int G) {
    const int d = (int)a->d[k], mm = d & 3;
    const int K = 2 * (4 + mm), r = G - (d - mm) / 4, c = r < 31 ? r : 31;
    const int64_t x = (int64_t)v * K;
    return (int32_t)(x >= 0 ? x >> c : -((((int64_t)1 << c) - 1 - x) >> c));
}
void df_int3_matvec(int type, const uint8_t *w, int n_in, int n_out, const df_act32 *a, int G, float *y) {
    const int nrun = n_in / 32, nblk = type == 8 ? nrun : n_in / 256;
    const size_t bytes = type == 8 ? 34 : df_row_bytes(type, 256);
    int16_t *W = (int16_t *)malloc(sizeof(int16_t) * 2 * (size_t)nblk);
    for (int r = 0; r < n_out; r++) {
        const uint8_t *row = w + (size_t)r * (size_t)nblk * bytes;
        const int ex = df_row_unit3(type, row, n_in, W);
        int64_t S = 0;
        if (type == 8) {
            for (int b = 0; b < nblk; b++) {
                const uint8_t *blk = row + (size_t)b * 34;
                const int8_t *q = a->q + 32 * b;
                int32_t s = 0;
                for (int j = 0; j < 32; j++) s += (int8_t)blk[2 + j] * q[j];
                S += (int64_t)W[b] * to_unit(s, a, b, G);
            }
        } else {
            int32_t s32[8], m32[8], M[8];
            for (int b = 0; b < nblk; b++) {
                float d, dmin;
                int32_t A = 0, B = 0;
                for (int j = 0; j < 8; j++) M[j] = to_unit(a->sub[8 * b + j], a, 8 * b + j, G);
                (void)df_int_block(type, row + (size_t)b * bytes, a->q + 256 * b, M, s32, m32, &d, &dmin);
                for (int j = 0; j < 8; j++) { A += to_unit(s32[j], a, 8 * b + j, G); B += m32[j]; }
                S += (int64_t)W[2 * b] * A - (int64_t)W[2 * b + 1] * B;
            }
        }
        y[r] = G == 127 || ex == 127 ? (float)NAN : ((float)S * ldexpf(1.0f, G - 1)) * ldexpf(1.0f, ex - 15);
    }
    free(W);
}

/* ---- L-4: one reduction order for every product and sum ----
   Element k goes to stripe k mod 32. Each stripe is a left fold in ascending k from +0
   (fma for products, add for sums). The 32 partial sums combine in a fixed tree:
   j with j + 16, then j + 8, j + 4, j + 2, j + 1. */

float df_tree32(float *p) {
    for (int h = 16; h >= 1; h >>= 1) for (int j = 0; j < h; j++) p[j] = p[j] + p[j + h];
    return p[0];
}

static float dot(const float *a, const float *b, int n) {
    float p[DF_STRIPES] = {0};
    for (int k = 0; k < n; k++) p[k & 31] = fmaf(a[k], b[k], p[k & 31]);
    return df_tree32(p);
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

/* ---- L-6 exp: one algorithm, binary32 only ---- */

float df_exp1(float x) {
    if (!(x > -104.0f)) return x != x ? x : 0.0f;
    if (x >= 89.0f) return bits_f32(0x7F800000u);
    float kf = rne(x * 0x1.715476p+0f);            /* log2(e) */
    float r = fmaf(kf, -0x1.63p-1f, x);            /* ln 2, high part */
    r = fmaf(kf, 0x1.bd0106p-13f, r);              /* ln 2, low part */
    float p = 0x1.a0d2cep-13f;
    p = fmaf(p, r, 0x1.6e879cp-10f);
    p = fmaf(p, r, 0x1.111210p-7f);
    p = fmaf(p, r, 0x1.555382p-5f);
    p = fmaf(p, r, 0x1.555554p-3f);
    p = fmaf(p, r, 0x1p-1f);
    p = fmaf(p, r * r, r);
    p = p + 1.0f;
    int k = (int)kf;
    int k1 = ((k + 256) >> 1) - 128, k2 = k - k1;
    return (p * bits_f32((uint32_t)(k1 + 127) << 23)) * bits_f32((uint32_t)(k2 + 127) << 23);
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

/* ---- L-7 top-k: larger value first, then lower index ---- */

static void topk(const float *x, int n, int k, int32_t *idx) {
    int have = 0;
    for (int i = 0; i < n; i++) {
        int p = have;
        while (p > 0 && x[idx[p - 1]] < x[i]) p--;
        if (p >= k) continue;
        int last = have < k ? have : k - 1;
        for (int j = last; j > p; j--) idx[j] = idx[j - 1];
        idx[p] = i;
        if (have < k) have++;
    }
}

const df_kernels df_ref = {"ref", act_quant, iq4xs_exact, q4k_exact, iq4xs_float, q4k_float,
                           bf16_matvec, f32_matvec, sum, sumsq, rmsnorm, expv, softmax, topk, matvec, dot,
    df_act32_quant, df_int_matvec};
