/* Datum codecs and arithmetic shared by the backends. Build with contraction off. */
#include "df.h"
#include "df_bits.h"
#include <math.h>
#include <string.h>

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
        case 1001: for (int b = 0; b < n / 256; b++) df_gt_decode(type, row + DF_GT1_BYTES * b, w + 256 * b); break;
        case 1002: for (int b = 0; b < n / 256; b++) df_gt_decode(type, row + DF_GT2_BYTES * b, w + 256 * b); break;
        case 1003: for (int b = 0; b < n / 128; b++) df_gt_decode(type, row + DF_GTE1_BYTES * b, w + 128 * b); break;
        case 1004: for (int b = 0; b < n / 128; b++) df_gt_decode(type, row + DF_GTE2_BYTES * b, w + 128 * b); break;
        case 1005: for (int b = 0; b < n / 128; b++) df_gt_decode(type, row + DF_GTE4_BYTES * b, w + 128 * b); break;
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
        case 1001: return (size_t)(n / 256) * DF_GT1_BYTES;
        case 1002: return (size_t)(n / 256) * DF_GT2_BYTES;
        case 1003: return (size_t)(n / 128) * DF_GTE1_BYTES;
        case 1004: return (size_t)(n / 128) * DF_GTE2_BYTES;
        case 1005: return (size_t)(n / 128) * DF_GTE4_BYTES;
        default: return 0;
    }
}

/* ---- edition 3: balanced ternary blocks (L-2b) ----
   A PT5 byte holds five trits t0..t4 in {-1, 0, +1} as the signed value t0 + 3 t1 + 9 t2 + 27 t3 + 81 t4,
   in -121 .. +121; as an unsigned byte 122 .. 134 is no code. Weight j of a block is trit j mod 5 of
   byte j / 5. Layouts (offsets in bytes):
     GT1_XS   64 B, 256 weights: d 0, reserved_zero 2, ls[8] 4, qs[52] 12;            w = t
     GT2_XS  116 B, 256 weights: d 0, reserved_zero 2, ls[8] 4, lo[52] 12, hi[52] 64; w = 3 t_hi + t_lo
     GT1_E128 32 B, 128 weights: d 0, ls[4] 2, qs[26] 6
     GT2_E128 60 B, 128 weights: d 0, reserved_zero 2, ls[4] 4, lo[26] 8, hi[26] 34
     GT4_E128 72 B, 128 weights: d 0, reserved_zero 2, ls[4] 4, qs[64] 8;           w = u - 8, u the nibble of
              weight j (low for even j, high for odd) of byte j / 2, in 1 .. 15 (0 is no code)
   d is binary16, ls a signed byte per 32 weights. Decoded weight: (d * ls) * w, two multiplies. */

typedef struct { int n, ls, lo, hi, nq, res, nib; } gt_lay;   /* weights, offsets of ls, lo, hi (0: none), bytes per plane, reserved_zero (0: none), nibbles */
static gt_lay gt_layout(int type) {
    switch (type) {
        case 1001: return (gt_lay){256, 4, 12, 0, 52, 2};
        case 1002: return (gt_lay){256, 4, 12, 64, 52, 2};
        case 1003: return (gt_lay){128, 2, 6, 0, 26, 0};
        case 1004: return (gt_lay){128, 4, 8, 34, 26, 2};
        default:   return (gt_lay){128, 4, 8, 0, 64, 2, 1};
    }
}

int df_pt5_trit(uint8_t b, int slot) {
    int u = (int)(int8_t)b + 121;
    for (int i = 0; i < slot; i++) u /= 3;
    return u % 3 - 1;
}

void df_gt_decode(int type, const uint8_t *blk, float *w) {
    gt_lay L = gt_layout(type);
    float d = df_half_to_f32(rd16(blk));
    for (int j = 0; j < L.n; j++) {
        int v = L.nib ? ((blk[L.lo + j / 2] >> (4 * (j & 1))) & 15) - 8 : df_pt5_trit(blk[L.lo + j / 5], j % 5);
        if (L.hi) v += 3 * df_pt5_trit(blk[L.hi + j / 5], j % 5);
        w[j] = (d * (float)(int8_t)blk[L.ls + j / 32]) * (float)v;
    }
}

void df_gt_unpack(int type, const uint8_t *blk, int8_t w[256]) {
    for (int p = 0; p < 52; p++) {
        int u = (int)(int8_t)blk[12 + p] + 121, v = type == 1002 ? (int)(int8_t)blk[64 + p] + 121 : 121;
        for (int i = 0; i < 5 && 5 * p + i < 256; i++) {
            w[5 * p + i] = (int8_t)(u % 3 - 1 + 3 * (v % 3 - 1));
            u /= 3; v /= 3;
        }
    }
}

int df_gt_check(int type, const uint8_t *blk) {
    gt_lay L = gt_layout(type);
    uint16_t h = rd16(blk);
    if ((h & 0x8000u) || (h & 0x7C00u) == 0x7C00u) return 1;
    if (L.res && rd16(blk + L.res)) return 2;
    for (int i = 0; i < L.n / 32; i++) if (blk[L.ls + i] == 0x80u) return 3;
    if (L.nib) {
        for (int i = 0; i < L.nq; i++) if (!(blk[L.lo + i] & 15) || !(blk[L.lo + i] >> 4)) return 6;
        return 0;
    }
    int lim = L.n == 256 ? 1 : 13;     /* the last byte carries 1 or 3 weights; the slots after them are 0 */
    for (int p = 0; p < 2; p++) {
        const uint8_t *q = blk + (p ? L.hi : L.lo);
        if (p && !L.hi) break;
        for (int i = 0; i < L.nq; i++) if (q[i] >= 122u && q[i] <= 134u) return 4;
        int last = (int8_t)q[L.nq - 1];
        if (last < -lim || last > lim) return 5;
    }
    return 0;
}

const char *df_gt_rule(int rule) {
    switch (rule) {
        case 1: return "a block scale d is not +0 or a positive finite binary16";
        case 2: return "reserved_zero is not 0";
        case 3: return "a sub-block scale ls is -128";
        case 4: return "a byte is 122 .. 134, which is no PT5 code";
        case 5: return "a padding trit after the last weight is not 0";
        case 6: return "a nibble is 0, which is no code";
        default: return "canonical";
    }
}

/* ---- edition 3: L-5b, the orthonormal Walsh-Hadamard transform of 64 ----
   (1/8) H_64 is its own inverse and 1/8 is a power of two, so the last step is exact for normal values. */
void df_fwht64_f32(float *y, const float *x, int n) {
    for (int base = 0; base < n; base += 64) {
        float v[64];
        for (int i = 0; i < 64; i++) v[i] = x[base + i];
        for (int s = 1; s < 64; s <<= 1)
            for (int i = 0; i < 64; i += 2 * s)
                for (int j = 0; j < s; j++) {
                    float a = v[i + j], b = v[i + j + s];
                    v[i + j] = a + b;
                    v[i + j + s] = a - b;
                }
        for (int i = 0; i < 64; i++) y[base + i] = v[i] * 0.125f;
    }
}

/* ---- L-5, edition 2: exact integer products against coded weights ----
   Activations become 8-bit codes with one scale per 32 elements. A product is then a sum of integers
   per 32 elements (exact, any order), and one or two fused steps per 32 elements into the L-4 stripes. */

/* Codes and scales. A block with a non-finite element gets the scale NaN and codes 0, so every product
   that reads it is NaN and the refusal of L-1 sees it. A block whose largest magnitude is below 2^-100
   is a zero block (codes 0, scale 0); above that 127 / amax and amax / 127 are finite and normal. */
/* The attention cache formats of the experiment DF_KV (df_fwd.cu says what each is; not in LAW.md): x, n values
   (n a multiple of 32), becomes what the cache gives back. binary16 in integer code, as f32_half (df_dev.h). */
uint16_t df_f32_to_half(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sg = (x >> 16) & 0x8000u, a = x & 0x7FFFFFFFu, h, rem, half;
    if (a >= 0x7F800000u) return (uint16_t)(sg | 0x7C00u | (a > 0x7F800000u ? 0x200u | ((a >> 13) & 0x3FFu) : 0u));
    if (a >= 0x477FF000u) return (uint16_t)(sg | 0x7C00u);
    if (a < 0x38800000u) {
        if (a < 0x33000000u) return (uint16_t)sg;
        uint32_t sh = 126u - (a >> 23), m = (a & 0x7FFFFFu) | 0x800000u;
        h = m >> sh; rem = m & ((1u << sh) - 1u); half = 1u << (sh - 1u);
    } else {
        h = (a - 0x38000000u) >> 13; rem = a & 0x1FFFu; half = 0x1000u;
    }
    if (rem > half || (rem == half && (h & 1u))) h++;
    return (uint16_t)(sg | h);
}
void df_kv_round(int fmt, float *x, int n) {
    if (fmt == 16) { for (int i = 0; i < n; i++) x[i] = df_half_to_f32(df_f32_to_half(x[i])); return; }
    if (fmt != 8 && fmt != 3) return;
    for (int b = 0; b < n; b += 32) {
        float *xb = x + b, t[32], m = 0.0f, d = 0.0f;
        int bad = 0, q[32] = {0};
        for (int i = 0; i < 32; i++) { float v = fabsf(xb[i]); if (!(v - v == 0.0f)) bad = 1; t[i] = v; if (v > m) m = v; }
        if (fmt == 3) {     /* mean |x|: the L-4 tree, then 2^-5 */
            for (int hh = 16; hh >= 1; hh >>= 1) for (int j = 0; j < hh; j++) t[j] = t[j] + t[j + hh];
            m = t[0] * 0x1p-5f;
        }
        if (bad) d = (float)NAN;
        else if (!(m < 0x1p-100f)) {
            if (fmt == 8) {
                float inv = 127.0f / m;
                d = m / 127.0f;
                for (int i = 0; i < 32; i++) {
                    float r = rne(xb[i] * inv);
                    if (r > 127.0f) r = 127.0f;
                    if (r < -127.0f) r = -127.0f;
                    q[i] = (int)r;
                }
            } else {
                float hm = m * 0.5f;
                d = m;
                for (int i = 0; i < 32; i++) q[i] = xb[i] > hm ? 1 : xb[i] < -hm ? -1 : 0;
            }
        }
        for (int i = 0; i < 32; i++) xb[i] = (float)q[i] * d;
    }
}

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
    return (type == 12 || type == 13 || type == 14 || type == 23 || type == 1001 || type == 1002) && n_in > 0 && n_in % 256 == 0;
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

/* ---- L-7 sampling (edition 3.2, draft) ---- */

/* SplitMix64's output number i + 1 from state seed: a counter, so a draw depends on (seed, i) alone. */
uint64_t df_counter(uint64_t seed, uint64_t i) {
    uint64_t z = seed + (i + 1) * 0x9E3779B97F4A7C15u;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    return z ^ (z >> 31);
}

int32_t df_sample(const df_sampler *s, const float *lg, int n, int64_t pos) {
    int32_t idx[DF_TOP_K_MAX];
    uint64_t w[DF_TOP_K_MAX], all = 0, keep = 0;
    if (!s || !(s->temp > 0.0f) || s->top_k <= 1) { df_topk(lg, n, 1, idx); return idx[0]; }
    int k = s->top_k < n ? s->top_k : n, m = 0;
    uint64_t top_p = s->top_p < 1000000u ? s->top_p : 1000000u;       /* the flags keep both in range; a struct may not */
    if (k > DF_TOP_K_MAX) k = DF_TOP_K_MAX;
    df_topk(lg, n, k, idx);
    w[0] = all = (uint64_t)1 << 24;
    for (int i = 1; i < k; i++) {
        float e = df_exp1((lg[idx[i]] - lg[idx[0]]) / s->temp);
        w[i] = e >= 1.0f ? (uint64_t)1 << 24 : e > 0.0f ? (uint64_t)(e * 0x1p24f) : 0;    /* NaN (not finite logits, outside L-1): 0 */
        all += w[i];
    }
    while (keep * 1000000u < top_p * all) keep += w[m++];
    uint64_t u = ((df_counter(s->seed, (uint64_t)pos) >> 32) * keep) >> 32;
    for (int i = 0;; i++) { if (u < w[i]) return idx[i]; u -= w[i]; }
}

/* "D[.DDDDDD]" as an integer count of millionths; -1 if not that form or above max. */
static long millionths(const char *v, long max) {
    long r = 0, f = 1000000;
    if (*v < '0' || *v > '9') return -1;
    for (; *v >= '0' && *v <= '9'; v++) if ((r = r * 10 + (*v - '0')) > max / 1000000 + 1) return -1;
    r *= 1000000;
    if (*v == '.' && (v[1] < '0' || v[1] > '9')) return -1;          /* "5." is not a decimal here */
    if (*v == '.') for (v++; *v >= '0' && *v <= '9'; v++) { if (f == 1) return -1; f /= 10; r += f * (*v - '0'); }
    return *v || r > max ? -1 : r;
}

int df_sampler_flag(df_sampler *s, const char *flag, const char *v) {
    long r;
    if (strcmp(flag, "--seed") && strcmp(flag, "--temp") && strcmp(flag, "--top-k") && strcmp(flag, "--top-p")) return 0;
    if (!v) return -1;      /* the flag is last, with no value */
    if (!strcmp(flag, "--seed")) {
        uint64_t x = 0;
        if (!*v) return -1;
        for (; *v; v++) {
            if (*v < '0' || *v > '9' || x > (UINT64_MAX - (uint64_t)(*v - '0')) / 10) return -1;
            x = x * 10 + (uint64_t)(*v - '0');
        }
        s->seed = x;
    } else if (!strcmp(flag, "--temp")) {
        if ((r = millionths(v, DF_TEMP_MAX)) < 0) return -1;
        s->temp = (float)r / 1000000.0f;      /* r < 2^24: exact; one rounding to the binary32 nearest the decimal */
    } else if (!strcmp(flag, "--top-k")) {
        if (strchr(v, '.') || (r = millionths(v, (long)DF_TOP_K_MAX * 1000000)) < 1000000) return -1;     /* a whole number */
        s->top_k = (int)(r / 1000000);
    } else {
        if ((r = millionths(v, 1000000)) < 1) return -1;
        s->top_p = (uint32_t)r;
    }
    return 1;
}
