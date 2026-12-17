/* Datum NEON backend (AArch64). Same bytes as the scalar reference.
   Vector lanes run across outputs (or across the 16 stripes of a standalone sum),
   never across the k of an ordered fold. Integer sums are exact, so their lanes are free. */
#include "df.h"
#include "df_bits.h"
#include <arm_neon.h>
#include <math.h>
#include <string.h>

/* sum of the 16 products a[i] * b[i], widened to four 32-bit lanes */
static int32x4_t dot16(int8x16_t a, int8x16_t b) {
    int32x4_t s = vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    return vpadalq_s16(s, vmull_high_s8(a, b));
}

/* ---- L-5 activation quantization ---- */

static void act_quant(const float *x, df_act *a) {
    const float32x4_t magic = vdupq_n_f32(12582912.0f);
    for (int b = 0; b < a->n / DF_QK; b++) {
        const float *xb = x + DF_QK * b;
        int8_t *qb = a->q + DF_QK * b;
        float32x4_t mx = vdupq_n_f32(0.0f);
        for (int i = 0; i < DF_QK; i += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(xb + i)));
        float amax = vmaxvq_f32(mx);
        if (amax == 0.0f) {
            a->d[b] = 0.0f;
            memset(qb, 0, DF_QK);
        } else {
            const float32x4_t inv = vdupq_n_f32(127.0f / amax);
            a->d[b] = amax / 127.0f;
            for (int i = 0; i < DF_QK; i += 4) {
                float32x4_t r = vmulq_f32(vld1q_f32(xb + i), inv);
                r = vsubq_f32(vaddq_f32(r, magic), magic);
                r = vmaxq_f32(vminq_f32(r, vdupq_n_f32(127.0f)), vdupq_n_f32(-127.0f));
                int32_t v[4];
                vst1q_s32(v, vcvtq_s32_f32(r));
                for (int j = 0; j < 4; j++) qb[i + j] = (int8_t)v[j];
            }
        }
        for (int s = 0; s < 8; s++) {
            int32_t u = 0;
            for (int i = 0; i < 32; i++) u += qb[32 * s + i];
            a->sub[8 * b + s] = u;
        }
    }
}

/* ---- L-5 exact-block products ---- */

static void iq4xs_exact(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y) {
    int nb = n_in / DF_QK;
    const int8x16_t kv = vld1q_s8(df_kv_iq4nl);
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int r = 0; r < n_out; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = w + (size_t)(r * nb + b) * DF_IQ4XS_BYTES;
            const uint8_t *qs = blk + 8, *sl = blk + 4;
            const int8_t *q = a->q + DF_QK * b;
            uint16_t sh = rd16(blk + 2);
            int32x4_t s32 = vdupq_n_s32(0);
            for (int ib = 0; ib < 8; ib++) {
                int ls = (((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
                uint8x16_t c = vld1q_u8(qs + 16 * ib);
                int32x4_t s = dot16(vqtbl1q_s8(kv, vandq_u8(c, m4)), vld1q_s8(q + 32 * ib));
                s = vaddq_s32(s, dot16(vqtbl1q_s8(kv, vshrq_n_u8(c, 4)), vld1q_s8(q + 32 * ib + 16)));
                s32 = vmlaq_n_s32(s32, s, ls);
            }
            acc = fmaf((float)vaddvq_s32(s32), df_half_to_f32(rd16(blk)) * a->d[b], acc);
        }
        y[r] = acc;
    }
}

static void q4k_exact(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y) {
    int nb = n_in / DF_QK;
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int r = 0; r < n_out; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = w + (size_t)(r * nb + b) * DF_Q4K_BYTES;
            const uint8_t *qs = blk + 16;
            const int8_t *q = a->q + DF_QK * b;
            int sc[8], m[8];
            int32_t isum2 = 0;
            df_q4k_scales(blk + 4, sc, m);
            int32x4_t s32 = vdupq_n_s32(0);
            for (int c = 0; c < 4; c++) {
                uint8x16_t v0 = vld1q_u8(qs + 32 * c), v1 = vld1q_u8(qs + 32 * c + 16);
                int32x4_t p1 = dot16(vreinterpretq_s8_u8(vandq_u8(v0, m4)), vld1q_s8(q + 64 * c));
                p1 = vaddq_s32(p1, dot16(vreinterpretq_s8_u8(vandq_u8(v1, m4)), vld1q_s8(q + 64 * c + 16)));
                int32x4_t p2 = dot16(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), vld1q_s8(q + 64 * c + 32));
                p2 = vaddq_s32(p2, dot16(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), vld1q_s8(q + 64 * c + 48)));
                s32 = vmlaq_n_s32(s32, p1, sc[2 * c]);
                s32 = vmlaq_n_s32(s32, p2, sc[2 * c + 1]);
            }
            for (int s = 0; s < 8; s++) isum2 += m[s] * a->sub[8 * b + s];
            float dx = a->d[b];
            acc = fmaf((float)vaddvq_s32(s32), df_half_to_f32(rd16(blk)) * dx, acc);
            acc = fmaf(-(float)isum2, df_half_to_f32(rd16(blk + 2)) * dx, acc);
        }
        y[r] = acc;
    }
}

/* ---- L-4: 32 stripes in eight 4-lane accumulators, then the fixed tree ---- */

typedef struct { float32x4_t a[8]; } acc32;
static inline acc32 acc_zero(void) { acc32 z; for (int g = 0; g < 8; g++) z.a[g] = vdupq_n_f32(0.0f); return z; }

/* n is a multiple of 32, or the last call for this output: a short tail is padded with +0,
   and fma(+0, +0, p) leaves a partial sum unchanged because a partial sum is never -0. */
static inline void acc_fma(acc32 *c, const float *w, const float *x, int n) {
    int k = 0;
    for (; k + 32 <= n; k += 32)
        for (int g = 0; g < 8; g++) c->a[g] = vfmaq_f32(c->a[g], vld1q_f32(w + k + 4 * g), vld1q_f32(x + k + 4 * g));
    if (k < n) {
        float tw[32] = {0}, tx[32] = {0};
        memcpy(tw, w + k, sizeof(float) * (size_t)(n - k));
        memcpy(tx, x + k, sizeof(float) * (size_t)(n - k));
        for (int g = 0; g < 8; g++) c->a[g] = vfmaq_f32(c->a[g], vld1q_f32(tw + 4 * g), vld1q_f32(tx + 4 * g));
    }
}
static inline float acc_tree(const acc32 *c) {
    float p[32];
    for (int g = 0; g < 8; g++) vst1q_f32(p + 4 * g, c->a[g]);
    return df_tree32(p);
}

static float dot(const float *a, const float *b, int n) { acc32 c = acc_zero(); acc_fma(&c, a, b, n); return acc_tree(&c); }

static void quant_float(const uint8_t *w, int bytes, void (*dec)(const uint8_t *, float *),
                        int n_in, int n_out, const float *x, float *y) {
    int nb = n_in / DF_QK;
    float t[DF_QK];
    for (int r = 0; r < n_out; r++) {
        acc32 c = acc_zero();
        for (int b = 0; b < nb; b++) {
            dec(w + (size_t)(r * nb + b) * bytes, t);
            acc_fma(&c, t, x + DF_QK * b, DF_QK);
        }
        y[r] = acc_tree(&c);
    }
}
static void iq4xs_float(const uint8_t *w, int n_in, int n_out, const float *x, float *y) { quant_float(w, DF_IQ4XS_BYTES, df_iq4xs_decode, n_in, n_out, x, y); }
static void q4k_float(const uint8_t *w, int n_in, int n_out, const float *x, float *y) { quant_float(w, DF_Q4K_BYTES, df_q4k_decode, n_in, n_out, x, y); }

static void f32_matvec(const float *w, int n_in, int n_out, const float *x, float *y) {
    for (int r = 0; r < n_out; r++) y[r] = dot(w + (size_t)r * n_in, x, n_in);
}

/* Any storage type: decode a row 256 elements at a time, accumulate, tree. */
static void matvec(int type, const void *wv, int n_in, int n_out, const float *x, float *y) {
    const uint8_t *w = (const uint8_t *)wv;
    size_t rb = df_row_bytes(type, n_in);
    float t[DF_QK];
    for (int r = 0; r < n_out; r++) {
        acc32 c = acc_zero();
        for (int k0 = 0; k0 < n_in; k0 += DF_QK) {
            int cn = n_in - k0 < DF_QK ? n_in - k0 : DF_QK;
            if (type == 0) { acc_fma(&c, (const float *)(const void *)(w + (size_t)r * rb) + k0, x + k0, cn); continue; }
            df_row_decode(type, w + (size_t)r * rb + df_row_bytes(type, k0), cn, t);
            acc_fma(&c, t, x + k0, cn);
        }
        y[r] = acc_tree(&c);
    }
}
static void bf16_matvec(const uint16_t *w, int n_in, int n_out, const float *x, float *y) { matvec(30, w, n_in, n_out, x, y); }

static float sum(const float *x, int n) {
    float32x4_t a[8];
    float p[32];
    int i = 0;
    for (int g = 0; g < 8; g++) a[g] = vdupq_n_f32(0.0f);
    for (; i + 32 <= n; i += 32) for (int g = 0; g < 8; g++) a[g] = vaddq_f32(a[g], vld1q_f32(x + i + 4 * g));
    for (int g = 0; g < 8; g++) vst1q_f32(p + 4 * g, a[g]);
    for (; i < n; i++) p[i & 31] = p[i & 31] + x[i];
    return df_tree32(p);
}

static float sumsq(const float *x, int n) { return dot(x, x, n); }

static void rmsnorm(const float *x, const float *g, int n, float eps, float *y) {
    float r = 1.0f / sqrtf(sumsq(x, n) / (float)n + eps);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vmulq_f32(vmulq_n_f32(vld1q_f32(x + i), r), vld1q_f32(g + i)));
    for (; i < n; i++) y[i] = (x[i] * r) * g[i];
}

/* ---- L-6 exp ---- */

static float32x4_t exp4(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-104.0f), hi = vdupq_n_f32(89.0f);
    const float32x4_t magic = vdupq_n_f32(12582912.0f);
    float32x4_t xc = vminq_f32(vmaxq_f32(x, lo), hi);
    float32x4_t kf = vmulq_n_f32(xc, 0x1.715476p+0f);
    kf = vsubq_f32(vaddq_f32(kf, magic), magic);
    float32x4_t r = vfmaq_n_f32(xc, kf, -0x1.63p-1f);
    r = vfmaq_n_f32(r, kf, 0x1.bd0106p-13f);
    float32x4_t p = vdupq_n_f32(0x1.a0d2cep-13f);
    p = vfmaq_f32(vdupq_n_f32(0x1.6e879cp-10f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0x1.111210p-7f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0x1.555382p-5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0x1.555554p-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0x1p-1f), p, r);
    p = vfmaq_f32(r, p, vmulq_f32(r, r));
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    int32x4_t k = vcvtq_s32_f32(kf);
    int32x4_t k1 = vsubq_s32(vshrq_n_s32(vaddq_s32(k, vdupq_n_s32(256)), 1), vdupq_n_s32(128));
    int32x4_t k2 = vsubq_s32(k, k1);
    float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k2, vdupq_n_s32(127)), 23));
    float32x4_t y = vmulq_f32(vmulq_f32(p, s1), s2);
    /* not (x > -104): zero, or x itself when x is a NaN */
    uint32x4_t below = vmvnq_u32(vcgtq_f32(x, lo)), nan = vmvnq_u32(vceqq_f32(x, x));
    y = vbslq_f32(below, vdupq_n_f32(0.0f), y);
    y = vbslq_f32(vcgeq_f32(x, hi), vreinterpretq_f32_u32(vdupq_n_u32(0x7F800000u)), y);
    return vbslq_f32(nan, x, y);
}

static void expv(const float *x, int n, float *y) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, exp4(vld1q_f32(x + i)));
    for (; i < n; i++) y[i] = df_exp1(x[i]);
}

static void softmax(const float *x, int n, float *y) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    float32x4_t mv = vdupq_n_f32(m);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, exp4(vsubq_f32(vld1q_f32(x + i), mv)));
    for (; i < n; i++) y[i] = df_exp1(x[i] - m);
    float s = sum(y, n);
    float32x4_t sv = vdupq_n_f32(s);
    for (i = 0; i + 4 <= n; i += 4) vst1q_f32(y + i, vdivq_f32(vld1q_f32(y + i), sv));
    for (; i < n; i++) y[i] = y[i] / s;
}

/* ---- L-5 exact form (edition 2): the integer sums of a block with 16-lane byte products ----
   The values are those of df_int_block; the float steps below are those of df_int_matvec, in its order. */

static inline int32_t dsum(int8x16_t w, int8x16_t q) { return vaddvq_s32(dot16(w, q)); }

static int int_block(int type, const uint8_t *blk, const int8_t *q, const int32_t *sub, int32_t s32[8], int32_t m32[8], float *d, float *dmin) {
    const uint8x16_t lo4 = vdupq_n_u8(15);
    *dmin = 0.0f;
    for (int j = 0; j < 8; j++) m32[j] = 0;
    if (type == 1001 || type == 1002) {     /* edition 3: weights -4 .. 4 unpacked to bytes, a signed byte scale per run */
        int8_t wv[256];
        df_gt_unpack(type, blk, wv);
        *d = df_half_to_f32(rd16(blk));
        for (int ib = 0; ib < 8; ib++)
            s32[ib] = (int8_t)blk[4 + ib] * (dsum(vld1q_s8(wv + 32 * ib), vld1q_s8(q + 32 * ib)) + dsum(vld1q_s8(wv + 32 * ib + 16), vld1q_s8(q + 32 * ib + 16)));
        return 0;
    }
    if (type == 23) {
        const int8x16_t kv = vld1q_s8(df_kv_iq4nl);
        const uint32_t sh = rd16(blk + 2);
        *d = df_half_to_f32(rd16(blk));
        for (int ib = 0; ib < 8; ib++) {
            const uint8x16_t c = vld1q_u8(blk + 8 + 16 * ib);
            const int32_t s = dsum(vqtbl1q_s8(kv, vandq_u8(c, lo4)), vld1q_s8(q + 32 * ib)) + dsum(vqtbl1q_s8(kv, vshrq_n_u8(c, 4)), vld1q_s8(q + 32 * ib + 16));
            s32[ib] = ((int)(((blk[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32) * s;
        }
        return 0;
    }
    if (type == 12 || type == 13) {
        const uint8_t *qh = blk + 16, *ql = type == 13 ? blk + 48 : blk + 16;
        const uint8x16_t one = vdupq_n_u8(1);
        int sc[8], m[8];
        *d = df_half_to_f32(rd16(blk)); *dmin = df_half_to_f32(rd16(blk + 2));
        df_q4k_scales(blk + 4, sc, m);
        for (int c = 0; c < 4; c++) {
            int32_t s1 = 0, s2 = 0;
            for (int hf = 0; hf < 2; hf++) {
                const uint8x16_t v = vld1q_u8(ql + 32 * c + 16 * hf);
                uint8x16_t w1 = vandq_u8(v, lo4), w2 = vshrq_n_u8(v, 4);
                if (type == 13) {
                    const uint8x16_t h = vld1q_u8(qh + 16 * hf);
                    w1 = vorrq_u8(w1, vshlq_n_u8(vandq_u8(vshlq_u8(h, vdupq_n_s8((int8_t)(-2 * c))), one), 4));
                    w2 = vorrq_u8(w2, vshlq_n_u8(vandq_u8(vshlq_u8(h, vdupq_n_s8((int8_t)(-2 * c - 1))), one), 4));
                }
                s1 += dsum(vreinterpretq_s8_u8(w1), vld1q_s8(q + 64 * c + 16 * hf));
                s2 += dsum(vreinterpretq_s8_u8(w2), vld1q_s8(q + 64 * c + 32 + 16 * hf));
            }
            s32[2 * c] = sc[2 * c] * s1; s32[2 * c + 1] = sc[2 * c + 1] * s2;
        }
        for (int j = 0; j < 8; j++) m32[j] = m[j] * sub[j];
        return 1;
    }
    /* Q6_K: a signed byte scale per 16 weights */
    const int8_t *sc = (const int8_t *)(blk + 192);
    const uint8x16_t three = vdupq_n_u8(3);
    const int8x16_t off = vdupq_n_s8(32);
    *d = df_half_to_f32(rd16(blk + 208));
    for (int h = 0; h < 2; h++) {
        int32_t t[8];
        for (int is = 0; is < 2; is++) {
            const uint8x16_t la = vld1q_u8(blk + 64 * h + 16 * is), lb = vld1q_u8(blk + 64 * h + 32 + 16 * is), qh = vld1q_u8(blk + 128 + 32 * h + 16 * is);
            const int8_t *qq = q + 128 * h + 16 * is;
            const uint8x16_t w1 = vorrq_u8(vandq_u8(la, lo4), vshlq_n_u8(vandq_u8(qh, three), 4));
            const uint8x16_t w2 = vorrq_u8(vandq_u8(lb, lo4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 2), three), 4));
            const uint8x16_t w3 = vorrq_u8(vshrq_n_u8(la, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 4), three), 4));
            const uint8x16_t w4 = vorrq_u8(vshrq_n_u8(lb, 4), vshlq_n_u8(vshrq_n_u8(qh, 6), 4));
            t[is] = dsum(vsubq_s8(vreinterpretq_s8_u8(w1), off), vld1q_s8(qq));
            t[is + 2] = dsum(vsubq_s8(vreinterpretq_s8_u8(w2), off), vld1q_s8(qq + 32));
            t[is + 4] = dsum(vsubq_s8(vreinterpretq_s8_u8(w3), off), vld1q_s8(qq + 64));
            t[is + 6] = dsum(vsubq_s8(vreinterpretq_s8_u8(w4), off), vld1q_s8(qq + 96));
        }
        for (int j = 0; j < 4; j++) s32[4 * h + j] = sc[8 * h + 2 * j] * t[2 * j] + sc[8 * h + 2 * j + 1] * t[2 * j + 1];
    }
    return 0;
}

static void int_matvec(int type, const uint8_t *w, int n_in, int n_out, const df_act32 *a, float *y) {
    if (type == 8) {
        const int nblk = n_in / 32;
        for (int r = 0; r < n_out; r++) {
            float p[32] = {0};
            for (int b = 0; b < nblk; b++) {
                const uint8_t *blk = w + ((size_t)r * (size_t)nblk + (size_t)b) * 34;
                const int8_t *q = a->q + 32 * b;
                const int32_t s = dsum(vld1q_s8((const int8_t *)blk + 2), vld1q_s8(q)) + dsum(vld1q_s8((const int8_t *)blk + 18), vld1q_s8(q + 16));
                p[b & 31] = fmaf((float)s, df_half_to_f32(rd16(blk)) * a->d[b], p[b & 31]);
            }
            y[r] = df_tree32(p);
        }
        return;
    }
    const int nblk = n_in / 256;
    const size_t bytes = df_row_bytes(type, 256);
    for (int r = 0; r < n_out; r++) {
        float p[32] = {0};
        for (int b = 0; b < nblk; b++) {
            const uint8_t *blk = w + ((size_t)r * (size_t)nblk + (size_t)b) * bytes;
            int32_t s32[8], m32[8];
            float d, dmin;
            const int has_min = int_block(type, blk, a->q + 256 * b, a->sub + 8 * b, s32, m32, &d, &dmin);
            for (int j = 0; j < 8; j++) {
                const int k = 8 * b + j;
                p[k & 31] = fmaf((float)s32[j], d * a->d[k], p[k & 31]);
                if (has_min) p[k & 31] = fmaf(-(float)m32[j], dmin * a->d[k], p[k & 31]);
            }
        }
        y[r] = df_tree32(p);
    }
}

const df_kernels df_neon = {"neon", act_quant, iq4xs_exact, q4k_exact, iq4xs_float, q4k_float,
                            bf16_matvec, f32_matvec, sum, sumsq, rmsnorm, expv, softmax, df_topk, matvec, dot,
    df_act32_quant, int_matvec};
