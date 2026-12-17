/* Datum AVX2 + FMA backend. Same bytes as the scalar reference.
   The 32 stripes of the L-4 reduction are four 8-lane accumulators; lane l of accumulator g
   is stripe 8 g + l. Integer sums are exact, so their lanes are free. */
#include "df.h"
#include "df_bits.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

static int32_t hsum32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

/* ---- L-5 activation quantization ---- */

static void act_quant(const float *x, df_act *a) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 magic = _mm256_set1_ps(12582912.0f);
    for (int b = 0; b < a->n / DF_QK; b++) {
        const float *xb = x + DF_QK * b;
        int8_t *qb = a->q + DF_QK * b;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < DF_QK; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(absm, _mm256_loadu_ps(xb + i)));
        float t[8], amax = 0.0f;
        _mm256_storeu_ps(t, mx);
        for (int i = 0; i < 8; i++) if (t[i] > amax) amax = t[i];
        if (amax == 0.0f) {
            a->d[b] = 0.0f;
            memset(qb, 0, DF_QK);
        } else {
            const __m256 inv = _mm256_set1_ps(127.0f / amax);
            a->d[b] = amax / 127.0f;
            for (int i = 0; i < DF_QK; i += 8) {
                __m256 r = _mm256_mul_ps(_mm256_loadu_ps(xb + i), inv);
                r = _mm256_sub_ps(_mm256_add_ps(r, magic), magic);
                r = _mm256_max_ps(_mm256_min_ps(r, _mm256_set1_ps(127.0f)), _mm256_set1_ps(-127.0f));
                int32_t v[8];
                _mm256_storeu_si256((__m256i *)v, _mm256_cvtps_epi32(r));
                for (int j = 0; j < 8; j++) qb[i + j] = (int8_t)v[j];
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
    const __m128i kv1 = _mm_loadu_si128((const __m128i *)df_kv_iq4nl);
    const __m256i kv = _mm256_set_m128i(kv1, kv1);
    const __m128i m4 = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < n_out; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = w + (size_t)(r * nb + b) * DF_IQ4XS_BYTES;
            const uint8_t *qs = blk + 8, *sl = blk + 4;
            const int8_t *q = a->q + DF_QK * b;
            uint16_t sh = rd16(blk + 2);
            __m256i s32 = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ib++) {
                int ls = (((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
                __m128i c = _mm_loadu_si128((const __m128i *)(qs + 16 * ib));
                __m256i code = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(c, 4), m4), _mm_and_si128(c, m4));
                __m256i wv = _mm256_shuffle_epi8(kv, code);
                __m256i xq = _mm256_loadu_si256((const __m256i *)(q + 32 * ib));
                __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xq, wv));
                s32 = _mm256_add_epi32(s32, _mm256_mullo_epi32(_mm256_madd_epi16(p, ones), _mm256_set1_epi32(ls)));
            }
            acc = fmaf((float)hsum32(s32), df_half_to_f32(rd16(blk)) * a->d[b], acc);
        }
        y[r] = acc;
    }
}

static void q4k_exact(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y) {
    int nb = n_in / DF_QK;
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < n_out; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = w + (size_t)(r * nb + b) * DF_Q4K_BYTES;
            const uint8_t *qs = blk + 16;
            const int8_t *q = a->q + DF_QK * b;
            int sc[8], m[8];
            int32_t isum2 = 0;
            df_q4k_scales(blk + 4, sc, m);
            __m256i s32 = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i v = _mm256_loadu_si256((const __m256i *)(qs + 32 * c));
                __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(q + 64 * c))), ones);
                __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(q + 64 * c + 32))), ones);
                s32 = _mm256_add_epi32(s32, _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc[2 * c])));
                s32 = _mm256_add_epi32(s32, _mm256_mullo_epi32(p2, _mm256_set1_epi32(sc[2 * c + 1])));
            }
            for (int s = 0; s < 8; s++) isum2 += m[s] * a->sub[8 * b + s];
            float dx = a->d[b];
            acc = fmaf((float)hsum32(s32), df_half_to_f32(rd16(blk)) * dx, acc);
            acc = fmaf(-(float)isum2, df_half_to_f32(rd16(blk + 2)) * dx, acc);
        }
        y[r] = acc;
    }
}

/* ---- L-4: 32 stripes in four accumulators, then the fixed tree ---- */

typedef struct { __m256 a[4]; } acc32;
static inline acc32 acc_zero(void) { acc32 z = {{_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()}}; return z; }

/* n is a multiple of 32, or the last call for this output: a short tail is padded with +0,
   and fma(+0, +0, p) leaves a partial sum unchanged because a partial sum is never -0. */
static inline void acc_fma(acc32 *c, const float *w, const float *x, int n) {
    int k = 0;
    __m256 a0 = c->a[0], a1 = c->a[1], a2 = c->a[2], a3 = c->a[3];
    for (; k + 32 <= n; k += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(x + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 8), _mm256_loadu_ps(x + k + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 16), _mm256_loadu_ps(x + k + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 24), _mm256_loadu_ps(x + k + 24), a3);
    }
    c->a[0] = a0; c->a[1] = a1; c->a[2] = a2; c->a[3] = a3;
    if (k < n) {
        float tw[32] = {0}, tx[32] = {0};
        memcpy(tw, w + k, sizeof(float) * (size_t)(n - k));
        memcpy(tx, x + k, sizeof(float) * (size_t)(n - k));
        for (int g = 0; g < 4; g++)
            c->a[g] = _mm256_fmadd_ps(_mm256_loadu_ps(tw + 8 * g), _mm256_loadu_ps(tx + 8 * g), c->a[g]);
    }
}
static inline float acc_tree(const acc32 *c) {
    __m256 v = _mm256_add_ps(_mm256_add_ps(c->a[0], c->a[2]), _mm256_add_ps(c->a[1], c->a[3]));   /* +16, then +8 */
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));                 /* +4 */
    q = _mm_add_ps(q, _mm_movehl_ps(q, q));                                                         /* +2 */
    q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));                                                     /* +1 */
    return _mm_cvtss_f32(q);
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
    __m256 a[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    int i = 0;
    for (; i + 32 <= n; i += 32) for (int g = 0; g < 4; g++) a[g] = _mm256_add_ps(a[g], _mm256_loadu_ps(x + i + 8 * g));
    float p[32];
    for (int g = 0; g < 4; g++) _mm256_storeu_ps(p + 8 * g, a[g]);
    for (; i < n; i++) p[i & 31] = p[i & 31] + x[i];
    return df_tree32(p);
}

static float sumsq(const float *x, int n) { return dot(x, x, n); }

static void rmsnorm(const float *x, const float *g, int n, float eps, float *y) {
    float r = 1.0f / sqrtf(sumsq(x, n) / (float)n + eps);
    __m256 rv = _mm256_set1_ps(r);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), rv), _mm256_loadu_ps(g + i)));
    for (; i < n; i++) y[i] = (x[i] * r) * g[i];
}

/* ---- L-6 exp ---- */

static __m256 exp8(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-104.0f), hi = _mm256_set1_ps(89.0f);
    const __m256 magic = _mm256_set1_ps(12582912.0f);
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 kf = _mm256_mul_ps(xc, _mm256_set1_ps(0x1.715476p+0f));
    kf = _mm256_sub_ps(_mm256_add_ps(kf, magic), magic);
    __m256 r = _mm256_fmadd_ps(kf, _mm256_set1_ps(-0x1.63p-1f), xc);
    r = _mm256_fmadd_ps(kf, _mm256_set1_ps(0x1.bd0106p-13f), r);
    __m256 p = _mm256_set1_ps(0x1.a0d2cep-13f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.6e879cp-10f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.111210p-7f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.555382p-5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.555554p-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1p-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r);
    p = _mm256_add_ps(p, _mm256_set1_ps(1.0f));
    __m256i k = _mm256_cvtps_epi32(kf);
    __m256i k1 = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(256)), 1), _mm256_set1_epi32(128));
    __m256i k2 = _mm256_sub_epi32(k, k1);
    __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k1, _mm256_set1_epi32(127)), 23));
    __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k2, _mm256_set1_epi32(127)), 23));
    __m256 y = _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);
    /* not (x > -104): zero, or x itself when x is a NaN */
    __m256 below = _mm256_cmp_ps(x, lo, _CMP_NGT_UQ);
    __m256 nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    y = _mm256_blendv_ps(y, _mm256_setzero_ps(), below);
    y = _mm256_blendv_ps(y, _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000)), _mm256_cmp_ps(x, hi, _CMP_GE_OQ));
    return _mm256_blendv_ps(y, x, nan);
}

static void expv(const float *x, int n, float *y) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, exp8(_mm256_loadu_ps(x + i)));
    for (; i < n; i++) y[i] = df_exp1(x[i]);
}

static void softmax(const float *x, int n, float *y) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    __m256 mv = _mm256_set1_ps(m);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), mv)));
    for (; i < n; i++) y[i] = df_exp1(x[i] - m);
    float s = sum(y, n);
    __m256 sv = _mm256_set1_ps(s);
    for (i = 0; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(y + i), sv));
    for (; i < n; i++) y[i] = y[i] / s;
}

/* ---- L-5 exact form (edition 2): the integer sums of a 256 block in one vector ----
   Run j of a block (32 weights against 32 activation codes) gives one integer; the eight of a block
   sit in the eight lanes, which are stripes 8 (b mod 4) + j of block b: accumulator b mod 4.
   Integer sums are exact in any order; the two fma steps per term are those of df_int_matvec. */

/* 32 signed weights times 32 signed codes as 8 sums of 4 products. |w| <= 128, |q| <= 127: a pair of
   products is at most 32512, inside 16 bits. */
static inline __m256i prod8s(__m256i w, __m256i q) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(q, w)), _mm256_set1_epi16(1));
}
/* The same for weights 0 .. 31 held as unsigned bytes. */
static inline __m256i prod8u(__m256i w, __m256i q) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, q), _mm256_set1_epi16(1));
}
/* Lane j of the result: the sum of the 8 lanes of r[j]. */
static inline __m256i sums8(const __m256i r[8]) {
    __m256i u0 = _mm256_hadd_epi32(_mm256_hadd_epi32(r[0], r[1]), _mm256_hadd_epi32(r[2], r[3]));
    __m256i u1 = _mm256_hadd_epi32(_mm256_hadd_epi32(r[4], r[5]), _mm256_hadd_epi32(r[6], r[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(u0, u1, 0x20), _mm256_permute2x128_si256(u0, u1, 0x31));
}
/* The eight run sums of a block times their integer scales; m: the offset codes of Q4_K and Q5_K. */
static inline int block_sums(int type, const uint8_t *blk, const int8_t *q, __m256i *S, __m256i *M, float *d, float *dmin) {
    const __m256i lo4 = _mm256_set1_epi8(15);
    __m256i r[8];
    if (type == 1001 || type == 1002) {     /* edition 3: weights -4 .. 4 unpacked to bytes, a signed byte scale per run */
        int8_t wv[256];
        int ls[8];
        df_gt_unpack(type, blk, wv);
        for (int ib = 0; ib < 8; ib++) {
            r[ib] = prod8s(_mm256_loadu_si256((const __m256i *)(wv + 32 * ib)), _mm256_loadu_si256((const __m256i *)(q + 32 * ib)));
            ls[ib] = (int8_t)blk[4 + ib];
        }
        *d = df_half_to_f32(rd16(blk));
        *S = _mm256_mullo_epi32(sums8(r), _mm256_loadu_si256((const __m256i *)ls));
        return 0;
    }
    if (type == 23) {
        const __m128i kv = _mm_loadu_si128((const __m128i *)df_kv_iq4nl), m4 = _mm_set1_epi8(15);
        const uint32_t sh = rd16(blk + 2);
        int ls[8];
        for (int ib = 0; ib < 8; ib++) {
            const __m128i c = _mm_loadu_si128((const __m128i *)(blk + 8 + 16 * ib));
            const __m128i l = _mm_shuffle_epi8(kv, _mm_and_si128(c, m4)), h = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(c, 4), m4));
            r[ib] = prod8s(_mm256_set_m128i(h, l), _mm256_loadu_si256((const __m256i *)(q + 32 * ib)));
            ls[ib] = (int)(((blk[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
        }
        *d = df_half_to_f32(rd16(blk));
        *S = _mm256_mullo_epi32(sums8(r), _mm256_loadu_si256((const __m256i *)ls));
        return 0;
    }
    if (type == 12 || type == 13) {
        const uint8_t *ql = type == 13 ? blk + 48 : blk + 16;
        const __m256i qh = type == 13 ? _mm256_loadu_si256((const __m256i *)(blk + 16)) : _mm256_setzero_si256(), one = _mm256_set1_epi8(1);
        int sc[8], m[8];
        df_q4k_scales(blk + 4, sc, m);
        for (int c = 0; c < 4; c++) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(ql + 32 * c));
            __m256i w1 = _mm256_and_si256(v, lo4), w2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), lo4);
            if (type == 13) {
                w1 = _mm256_or_si256(w1, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * c), one), 4));
                w2 = _mm256_or_si256(w2, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * c + 1), one), 4));
            }
            r[2 * c] = prod8u(w1, _mm256_loadu_si256((const __m256i *)(q + 64 * c)));
            r[2 * c + 1] = prod8u(w2, _mm256_loadu_si256((const __m256i *)(q + 64 * c + 32)));
        }
        *d = df_half_to_f32(rd16(blk)); *dmin = df_half_to_f32(rd16(blk + 2));
        *S = _mm256_mullo_epi32(sums8(r), _mm256_loadu_si256((const __m256i *)sc));
        *M = _mm256_loadu_si256((const __m256i *)m);
        return 1;
    }
    /* Q6_K: a signed byte scale per 16 weights, so each half of a run is scaled before the run is summed */
    const int8_t *sc = (const int8_t *)(blk + 192);
    const __m256i m32 = _mm256_set1_epi8(32), two = _mm256_set1_epi8(3);
    for (int h = 0; h < 2; h++) {
        const __m256i la = _mm256_loadu_si256((const __m256i *)(blk + 64 * h)), lb = _mm256_loadu_si256((const __m256i *)(blk + 64 * h + 32));
        const __m256i qh = _mm256_loadu_si256((const __m256i *)(blk + 128 + 32 * h));
        const __m256i w[4] = {
            _mm256_or_si256(_mm256_and_si256(la, lo4), _mm256_slli_epi16(_mm256_and_si256(qh, two), 4)),
            _mm256_or_si256(_mm256_and_si256(lb, lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), two), 4)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), two), 4)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), two), 4))};
        for (int j = 0; j < 4; j++) {
            const __m256i t = prod8s(_mm256_sub_epi8(w[j], m32), _mm256_loadu_si256((const __m256i *)(q + 128 * h + 32 * j)));
            const __m256i s2 = _mm256_set_m128i(_mm_set1_epi32(sc[8 * h + 2 * j + 1]), _mm_set1_epi32(sc[8 * h + 2 * j]));
            r[4 * h + j] = _mm256_mullo_epi32(t, s2);
        }
    }
    *d = df_half_to_f32(rd16(blk + 208));
    *S = sums8(r);
    return 0;
}

static void int_matvec(int type, const uint8_t *w, int n_in, int n_out, const df_act32 *a, float *y) {
    if (type == 8) {            /* Q8_0: a term per 32 weights; eight blocks give the eight lanes */
        const int nblk = n_in / 32;
        for (int r = 0; r < n_out; r++) {
            const uint8_t *row = w + (size_t)r * (size_t)nblk * 34;
            acc32 c = acc_zero();
            int b = 0;
            for (; b + 8 <= nblk; b += 8) {
                __m256i t[8];
                float dw[8];
                for (int j = 0; j < 8; j++) {
                    const uint8_t *blk = row + (size_t)(b + j) * 34;
                    t[j] = prod8s(_mm256_loadu_si256((const __m256i *)(blk + 2)), _mm256_loadu_si256((const __m256i *)(a->q + 32 * (b + j))));
                    dw[j] = df_half_to_f32(rd16(blk));
                }
                const int g = (b >> 3) & 3;
                c.a[g] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums8(t)), _mm256_mul_ps(_mm256_loadu_ps(dw), _mm256_loadu_ps(a->d + b)), c.a[g]);
            }
            if (b < nblk) {     /* a short last group: its terms one by one */
                float p[32];
                for (int g = 0; g < 4; g++) _mm256_storeu_ps(p + 8 * g, c.a[g]);
                for (; b < nblk; b++) {
                    const uint8_t *blk = row + (size_t)b * 34;
                    const int32_t sv = hsum32(prod8s(_mm256_loadu_si256((const __m256i *)(blk + 2)), _mm256_loadu_si256((const __m256i *)(a->q + 32 * b))));
                    p[b & 31] = fmaf((float)sv, df_half_to_f32(rd16(blk)) * a->d[b], p[b & 31]);
                }
                y[r] = df_tree32(p);
            } else y[r] = acc_tree(&c);
        }
        return;
    }
    const int nblk = n_in / 256;
    const size_t bytes = df_row_bytes(type, 256);
    for (int r = 0; r < n_out; r++) {
        acc32 c = acc_zero();
        for (int b = 0; b < nblk; b++) {
            const uint8_t *blk = w + ((size_t)r * (size_t)nblk + (size_t)b) * bytes;
            __m256i S, M = _mm256_setzero_si256();
            float d, dmin = 0.0f;
            const int has_min = block_sums(type, blk, a->q + 256 * b, &S, &M, &d, &dmin);
            const __m256 dx = _mm256_loadu_ps(a->d + 8 * b);
            __m256 p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(S), _mm256_mul_ps(_mm256_set1_ps(d), dx), c.a[b & 3]);
            if (has_min) {      /* fma(-(float)m, dmin * d_x, p) */
                const __m256i mv = _mm256_mullo_epi32(M, _mm256_loadu_si256((const __m256i *)(a->sub + 8 * b)));
                p = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(mv), _mm256_mul_ps(_mm256_set1_ps(dmin), dx), p);
            }
            c.a[b & 3] = p;
        }
        y[r] = acc_tree(&c);
    }
}

const df_kernels df_avx2 = {"avx2", act_quant, iq4xs_exact, q4k_exact, iq4xs_float, q4k_float,
                            bf16_matvec, f32_matvec, sum, sumsq, rmsnorm, expv, softmax, df_topk, matvec, dot,
    df_act32_quant, int_matvec};
