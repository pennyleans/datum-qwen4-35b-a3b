/* Datum codecs and arithmetic shared by the backends. Build with contraction off. */
#include "df.h"
#include "df_bits.h"
#include <math.h>

const int8_t df_kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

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

/* ---- block decoders ---- */

void df_q4k_scales(const uint8_t *q, int sc[8], int m[8]) {
    for (int j = 0; j < 4; j++) { sc[j] = q[j] & 63; m[j] = q[j + 4] & 63; }
    for (int j = 4; j < 8; j++) {
        sc[j] = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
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

/* ---- L-4: one reduction order for every product and sum ----
   Element k goes to stripe k mod 32. Each stripe is a left fold in ascending k from +0
   (fma for products, add for sums). The 32 partial sums combine in a fixed tree:
   j with j + 16, then j + 8, j + 4, j + 2, j + 1. */

float df_tree32(float *p) {
    for (int h = 16; h >= 1; h >>= 1) for (int j = 0; j < h; j++) p[j] = p[j] + p[j + h];
    return p[0];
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

/* ---- L-7 top-k: larger value first, then lower index ---- */

void df_topk(const float *x, int n, int k, int32_t *idx) {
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
