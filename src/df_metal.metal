/* Datum Apple Metal device kernels (32-lane simdgroup, IEEE-754 binary32 under LAW.md).
 * Covers both the 11 standalone M1 kernels (df_kern.cu) and the full Qwen4-35B-A3B decode +
 * batched-prefill forward pass (df_fwd.cu) reading GGUF blocks zero-copy in unified memory. */
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#pragma clang fp contract(off)
using namespace metal;

typedef uchar u8;
typedef char i8;
typedef ushort u16;
typedef uint u32;
typedef ulong u64;
typedef ulong dptr;

#define CF(p) reinterpret_cast<device const float *>(p)
#define MF(p) reinterpret_cast<device float *>(p)
#define MI(p) reinterpret_cast<device int *>(p)
#define CI(p) reinterpret_cast<device const int *>(p)
#define CU8(p) reinterpret_cast<device const u8 *>(p)
#define MU8(p) reinterpret_cast<device u8 *>(p)
#define CU16(p) reinterpret_cast<device const u16 *>(p)
#define CU32(p) reinterpret_cast<device const u32 *>(p)
#define MU32(p) reinterpret_cast<device u32 *>(p)

#define FMA(a, b, c) precise::fma((a), (b), (c))
#define LOOP1 _Pragma("clang loop unroll(disable)")
#define UNROLL_ALL _Pragma("clang loop unroll(full)")

/* ---- Shared host/device structs (must match df_fwd.h byte for byte) ---- */

struct df_job {
    dptr w, x, y, aux, aux2;
    dptr pick;
    dptr ws;
    dptr w2, ws2;
    dptr pl;
    dptr xq;
    int type, n_in, n_out, row0;
    int rb;
    int post;
    int pick_i, pick_rows;
    int y_step;
    float c;
    int q0;
    int pad;
};

enum {
    DF_POST_NONE = 0,
    DF_POST_SCALE,
    DF_POST_SCALE_SILU,
    DF_POST_GATE,
    DF_POST_SIGMOID,
    DF_POST_DECAY,
    DF_POST_SWIGLU
};

enum { DF_ST_POS = 0, DF_ST_KEEP, DF_ST_IDENT, DF_ST_ZERO, DF_ST_NEXP, DF_ST_NV, DF_ST_N = 8 };
#define DF_STEP(g) reinterpret_cast<device const int *>(CF((g)->in) + (g)->E + 128)

#define DF_RMS_W 8
#define DF_QR 16
#define DF_FR 4
#define DF_FP 8
#define DF_GR 8
#define DF_GQ 4
#define DF_VR 4

struct df_dev {
    dptr res;
    dptr in;
    dptr xn, lo, inj, cur;
    dptr a, b, c;
    dptr g;
    dptr pick, pw, sg;
    dptr qf, kv, qh, qi, att;
    dptr cells, lg, aw;
    dptr sd, score;
    dptr beta, eg;
    dptr gated, nrm;
    dptr logits, flag;
    dptr injw;
    dptr sel;
    dptr qa;
    dptr dn;
    int E, hc, lr, n_head, n_head_kv, head_dim, n_expert, n_used, F, Fs;
    int idx_heads, idx_dim, kpool, max_sel, n_pool;
    int S, nk, nvh, dc, ple_kern, ple_ngram, pad;
    float eps, kq_scale, expert_scale, inv_hc, isn, epsn, idx_w, ik, isq, pad2;
};

struct df_dlayer {
    dptr hc_norm[2];
    dptr q_norm, k_norm, idx_q_norm, idx_k_norm, kc, vc, ir, ip;
    dptr ssm_conv, ssm_norm, cs, st;
    dptr ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv, ph;
    dptr ks, vs;    /* --kv: exponents of the K and V codes, a byte a run of 32 */
    dptr is;        /* --kv: exponents of the indexer raw key codes (ir) */
};

/* ---- Exact IEEE-754 binary32 primitives (L-1, L-3, L-6) ---- */

static inline float bits_f32(u32 u) { return as_type<float>(u); }
static inline u32 f32_bits(float f) { return as_type<u32>(f); }

static inline u32 rd16(device const u8 *p) { return (u32)p[0] | ((u32)p[1] << 8); }
/* Every rd32 reads a Q8_0 or Q6_K block field at an even offset of an even-sized row (34 or 210 bytes a
   block; tensors start on GGUF's 32-byte alignment), so two 16-bit loads serve. */
static inline u32 rd32(device const u8 *p) {
    device const ushort *h = reinterpret_cast<device const ushort *>(p);
    return (u32)h[0] | ((u32)h[1] << 16);
}
/* A Q8_0 block (34 bytes, at an even address) by nine aligned 32-bit loads: its scale's bits, and its
   32 codes as words A (bytes 0..15) and B (16..31). The block starts at 4m or 4m + 2; both cases load
   the same nine words and select, so the lanes of a simdgroup do not split on it. */
static inline u32 q8_block(device const u8 *blk, thread u32 *A, thread u32 *B) {
    const ulong off = reinterpret_cast<ulong>(blk) & 2ul;
    device const u32 *w = reinterpret_cast<device const u32 *>(blk - off);
    u32 v[9];
    UNROLL_ALL for (int i = 0; i < 9; i++) v[i] = w[i];
    UNROLL_ALL for (int c = 0; c < 4; c++) {
        A[c] = off ? v[1 + c] : (v[c] >> 16) | (v[c + 1] << 16);
        B[c] = off ? v[5 + c] : (v[c + 4] >> 16) | (v[c + 5] << 16);
    }
    return off ? v[0] >> 16 : v[0] & 65535u;
}

static inline float half_to_f32(u32 h) {
    u32 s = (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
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

static inline float half_f(u32 h) {
    if (((h >> 10) & 31) - 1u < 30u) return bits_f32(((h & 0x8000u) << 16) | (((h & 0x7FFFu) << 13) + 0x38000000u));
    return half_to_f32(h);
}

static inline float rne(float v) {
    float t = v + 12582912.0f;
    return t - 12582912.0f;
}

/* 0.5-ULP IEEE-754 RNE square root and unfused 1 / sqrt(x) (never approximated via rsqrt). */
static inline float sqrt_rne(float x) {
    if (!(x > 0.0f)) return x;
    u32 ux = f32_bits(x);
    if (ux >= 0x7F800000u) return x;
    float y = precise::sqrt(x);
    float r = FMA(-y, y, x);
    if (r != 0.0f) {
        u32 uy = f32_bits(y);
        float ym = bits_f32(uy - 1u), yp = bits_f32(uy + 1u);
        if (FMA(y, yp, -x) < 0.0f) y = yp;
        else if (FMA(ym, y, -x) >= 0.0f) y = ym;
    }
    return y;
}

static inline float inv_sqrt_rne(float x) {
    float s = sqrt_rne(x);
    u32 us = f32_bits(s);
    float one = bits_f32(0x3F800000u ^ (us & 0u));
    return precise::divide(one, s);
}

/* Exact IEEE-754 RNE ldexp(p, k) into 32-bit float pattern, preserving subnormals without FTZ. */
static inline u32 ldexp_rne_bits(float p, int k) {
    u32 u = f32_bits(p);
    int e = (int)((u >> 23) & 255) + k;
    if (e >= 255) return 0x7F800000u;
    if (e > 0) return (u & 0x807FFFFFu) | ((u32)e << 23);
    int sh = 1 - e;
    if (sh > 25) return 0u;
    u32 m = (u & 0x7FFFFFu) | 0x800000u;
    u32 q = sh < 32 ? (m >> sh) : 0u;
    u32 rem = m - (q << sh);
    u32 half_way = 1u << (sh - 1);
    if (rem > half_way || (rem == half_way && (q & 1u))) q++;
    return q;
}

static inline u32 exp1_bits(float x) {
    if (!(x > -104.0f)) return x != x ? f32_bits(x) : 0u;
    if (x >= 89.0f) return 0x7F800000u;
    float kf = rne(x * 0x1.715476p+0f);
    float r = FMA(kf, -0x1.63p-1f, x);
    r = FMA(kf, 0x1.bd0106p-13f, r);
    float p = 0x1.a0d2cep-13f;
    p = FMA(p, r, 0x1.6e879cp-10f);
    p = FMA(p, r, 0x1.111210p-7f);
    p = FMA(p, r, 0x1.555382p-5f);
    p = FMA(p, r, 0x1.555554p-3f);
    p = FMA(p, r, 0x1p-1f);
    p = FMA(p, r * r, r);
    p = p + 1.0f;
    return ldexp_rne_bits(p, (int)kf);
}

static inline float exp1(float x) { return bits_f32(exp1_bits(x)); }

/* Exact IEEE-754 RNE division bits_f32(eb) / sum for eb >= +0 (output of exp1_bits), preserving
 * subnormal inputs and subnormal underflow quotients to 0 ULP via single-rounding integer division. */
static inline u32 div_exp_bits_rne(u32 eb, float sum) {
    if (eb == 0u) return 0u;
    u32 sb = f32_bits(sum);
    u32 eu = (eb >> 23) & 255u, su = (sb >> 23) & 255u;
    if (eu == 255u || su == 0u || su == 255u || (sb & 0x80000000u)) {
        return f32_bits(precise::divide(bits_f32(eb), sum));
    }
    u32 me = eu ? ((eb & 0x7FFFFFu) | 0x800000u) : (eb & 0x7FFFFFu);
    u32 ms = (sb & 0x7FFFFFu) | 0x800000u;
    int ee = eu ? (int)eu - 150 : -149;
    int es = (int)su - 150;
    if (ee - es < -126 || (ee - es == -126 && me < ms)) {
        int shift = ee - es + 149;
        if (shift < -1) return 0u;
        u64 num = shift >= 0 ? ((u64)me << (u32)shift) : (u64)me;
        u64 den = shift >= 0 ? (u64)ms : ((u64)ms << 1);
        u64 q = num / den, rem = num % den;
        if (2 * rem > den || (2 * rem == den && (q & 1ull))) q++;
        return (u32)q;
    }
    if (eu == 0u) {
        float e_norm = (float)me * 0x1p-125f;
        return f32_bits(precise::divide(e_norm, sum) * 0x1p-24f);
    }
    return f32_bits(precise::divide(bits_f32(eb), sum));
}

/* Note: for normal arithmetic (1 + exp(-x)), subnormal exp(-x) < 2^-126 rounds to 1.0f under RNE anyway. */
static inline float exp1_norm(float x) {
    u32 b = exp1_bits(x);
    return (b & 0x7F800000u) ? bits_f32(b) : 0.0f;
}

static inline int kv(u32 code) {
    const u64 lo = 0xF6EADDCFBFAD9881ull, hi = 0x7159453526190D01ull;
    return (int)(i8)(u8)((code < 8 ? lo >> (8 * code) : hi >> (8 * (code - 8))) & 255);
}

static inline int iq4xs_ls(device const u8 *blk, int ib) {
    u32 sh = rd16(blk + 2);
    device const u8 *sl = blk + 4;
    return (int)(((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
}

static inline int q4k_sc(u32 a, u32 c, int j) {
    return j < 4 ? (int)((a >> (8 * j)) & 63) : (int)(((c >> (8 * (j - 4))) & 15) | (((a >> (8 * (j - 4) + 6)) & 3) << 4));
}
static inline int q4k_mn(u32 b, u32 c, int j) {
    return j < 4 ? (int)((b >> (8 * j)) & 63) : (int)(((c >> (8 * (j - 4) + 4)) & 15) | (((b >> (8 * (j - 4) + 6)) & 3) << 4));
}

static inline void q4k_scales(device const u8 *q, thread int *sc, thread int *m) {
    for (int j = 0; j < 4; j++) { sc[j] = q[j] & 63; m[j] = q[j + 4] & 63; }
    for (int j = 4; j < 8; j++) {
        sc[j] = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template<typename Ptr>
static inline float tree32a(Ptr p) {
    float s[32];
    for (int j = 0; j < 32; j++) s[j] = p[j];
    for (int h = 16; h >= 1; h >>= 1) for (int j = 0; j < h; j++) s[j] = s[j] + s[j + h];
    return s[0];
}

static inline float tree32r(thread const float *p) {
    float q[32];
    UNROLL_ALL for (int j = 0; j < 32; j++) q[j] = p[j];
    UNROLL_ALL for (int h = 16; h >= 1; h >>= 1) UNROLL_ALL for (int j = 0; j < h; j++) q[j] = q[j] + q[j + h];
    return q[0];
}

/* ---- 32-lane Apple GPU simdgroup reductions (L-4) ---- */

#define SHFL(v, h) simd_shuffle_xor((v), ushort(h))
static inline float wget(float v, int s, int src) { (void)s; return simd_shuffle(v, ushort(src & 31)); }
#define WALL(name, v) do { } while (0)
#define WAT(name, v, src) wget((v), s, (src))

static inline float wsum(float v, int s) {
    (void)s;
    v = v + SHFL(v, 16);
    v = v + SHFL(v, 8);
    v = v + SHFL(v, 4);
    v = v + SHFL(v, 2);
    v = v + SHFL(v, 1);
    return v;
}

static inline float wmax(float v, int s) {
    (void)s;
    for (int h = 16; h >= 1; h >>= 1) { float o = SHFL(v, h); v = o > v ? o : v; }
    return v;
}

static inline void finish(float acc, int s, device float *out) {
    acc = wsum(acc, s);
    if (s == 0) *out = acc;
}

/* ============================================================================
 * PART 1: M1 Standalone Kernels (df_kern.cu)
 * ============================================================================ */

kernel void k_act_quant(constant u64 &x_p [[buffer(0)]],
                        constant u64 &q_p [[buffer(1)]],
                        constant u64 &d_p [[buffer(2)]],
                        constant u64 &sub_p [[buffer(3)]],
                        constant int &nblocks [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    int b = (int)gid;
    if (b >= nblocks) return;
    device const float *xb = CF(x_p) + 256 * b;
    device i8 *qb = reinterpret_cast<device i8 *>(q_p) + 256 * b;
    device float *d = MF(d_p);
    device int *sub = MI(sub_p);
    float amax = 0.0f;
    for (int i = 0; i < 256; i++) { float v = fabs(xb[i]); if (v > amax) amax = v; }
    if (amax == 0.0f) {
        d[b] = 0.0f;
        for (int i = 0; i < 256; i++) qb[i] = 0;
    } else {
        float inv = precise::divide(127.0f, amax);
        d[b] = precise::divide(amax, 127.0f);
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

kernel void k_iq4xs_exact(constant u64 &w_p [[buffer(0)]],
                          constant u64 &q_p [[buffer(1)]],
                          constant u64 &d_p [[buffer(2)]],
                          constant u64 &y_p [[buffer(3)]],
                          constant int &nb [[buffer(4)]],
                          constant int &n_out [[buffer(5)]],
                          uint gid [[thread_position_in_grid]]) {
    int r = (int)gid;
    if (r >= n_out) return;
    device const u8 *w = CU8(w_p);
    device const i8 *q = reinterpret_cast<device const i8 *>(q_p);
    device const float *d = CF(d_p);
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        device const u8 *blk = w + (u64)(r * nb + b) * 136;
        device const u8 *qs = blk + 8;
        device const i8 *qb = q + 256 * b;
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
    MF(y_p)[r] = acc;
}

kernel void k_q4k_exact(constant u64 &w_p [[buffer(0)]],
                        constant u64 &q_p [[buffer(1)]],
                        constant u64 &d_p [[buffer(2)]],
                        constant u64 &sub_p [[buffer(3)]],
                        constant u64 &y_p [[buffer(4)]],
                        constant int &nb [[buffer(5)]],
                        constant int &n_out [[buffer(6)]],
                        uint gid [[thread_position_in_grid]]) {
    int r = (int)gid;
    if (r >= n_out) return;
    device const u8 *w = CU8(w_p);
    device const i8 *q = reinterpret_cast<device const i8 *>(q_p);
    device const float *d = CF(d_p);
    device const int *sub = CI(sub_p);
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        device const u8 *blk = w + (u64)(r * nb + b) * 144;
        device const u8 *qs = blk + 16;
        device const i8 *qb = q + 256 * b;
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
    MF(y_p)[r] = acc;
}

kernel void k_iq4xs_float(constant u64 &w_p [[buffer(0)]],
                          constant u64 &x_p [[buffer(1)]],
                          constant u64 &y_p [[buffer(2)]],
                          constant int &nb [[buffer(3)]],
                          constant int &n_out [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    device const u8 *w = CU8(w_p);
    device const float *x = CF(x_p);
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        device const u8 *blk = w + ((u64)r * (u64)nb + (u64)b) * 136;
        device const u8 *qs = blk + 8;
        device const float *xb = x + 256 * b;
        float dw = half_to_f32(rd16(blk));
        for (int ib = 0; ib < 8; ib++) {
            u32 byte = qs[16 * ib + (s & 15)];
            float dl = dw * (float)iq4xs_ls(blk, ib);
            acc = FMA(dl * (float)kv(s < 16 ? byte & 15 : byte >> 4), xb[32 * ib + s], acc);
        }
    }
    finish(acc, s, MF(y_p) + r);
}

kernel void k_q4k_float(constant u64 &w_p [[buffer(0)]],
                        constant u64 &x_p [[buffer(1)]],
                        constant u64 &y_p [[buffer(2)]],
                        constant int &nb [[buffer(3)]],
                        constant int &n_out [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    device const u8 *w = CU8(w_p);
    device const float *x = CF(x_p);
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        device const u8 *blk = w + ((u64)r * (u64)nb + (u64)b) * 144;
        device const u8 *qs = blk + 16;
        device const float *xb = x + 256 * b;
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
    finish(acc, s, MF(y_p) + r);
}

kernel void k_bf16_matvec(constant u64 &w_p [[buffer(0)]],
                          constant u64 &x_p [[buffer(1)]],
                          constant u64 &y_p [[buffer(2)]],
                          constant int &n_in [[buffer(3)]],
                          constant int &n_out [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    device const u16 *wr = CU16(w_p) + (u64)r * (u64)n_in;
    device const float *x = CF(x_p);
    float acc = 0.0f;
    for (int k = s; k < n_in; k += 32) acc = FMA(bits_f32((u32)wr[k] << 16), x[k], acc);
    finish(acc, s, MF(y_p) + r);
}

kernel void k_f32_matvec(constant u64 &w_p [[buffer(0)]],
                         constant u64 &x_p [[buffer(1)]],
                         constant u64 &y_p [[buffer(2)]],
                         constant int &n_in [[buffer(3)]],
                         constant int &n_out [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    device const float *wr = CF(w_p) + (u64)r * (u64)n_in;
    device const float *x = CF(x_p);
    float acc = 0.0f;
    for (int k = s; k < n_in; k += 32) acc = FMA(wr[k], x[k], acc);
    finish(acc, s, MF(y_p) + r);
}

kernel void k_stripes(constant u64 &x_p [[buffer(0)]],
                      constant u64 &s_p [[buffer(1)]],
                      constant int &n [[buffer(2)]],
                      constant int &sq [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    int j = (int)gid;
    if (j >= 32) return;
    device const float *x = CF(x_p);
    float acc = 0.0f;
    if (sq) for (int i = j; i < n; i += 32) acc = FMA(x[i], x[i], acc);
    else for (int i = j; i < n; i += 32) acc = acc + x[i];
    MF(s_p)[j] = acc;
}

kernel void k_tree(constant u64 &s_p [[buffer(0)]],
                   constant u64 &out_p [[buffer(1)]],
                   uint gid [[thread_position_in_grid]]) {
    if (gid == 0) MF(out_p)[0] = tree32a(CF(s_p));
}

kernel void k_rmsnorm(constant u64 &x_p [[buffer(0)]],
                      constant u64 &g_p [[buffer(1)]],
                      constant u64 &s_p [[buffer(2)]],
                      constant u64 &y_p [[buffer(3)]],
                      constant int &n [[buffer(4)]],
                      constant float &eps [[buffer(5)]],
                      uint gid [[thread_position_in_grid]]) {
    int i = (int)gid;
    if (i >= n) return;
    float r = inv_sqrt_rne(precise::divide(tree32a(CF(s_p)), (float)n) + eps);
    MF(y_p)[i] = (CF(x_p)[i] * r) * CF(g_p)[i];
}

kernel void k_exp(constant u64 &x_p [[buffer(0)]],
                  constant u64 &y_p [[buffer(1)]],
                  constant int &n [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    int i = (int)gid;
    if (i < n) MU32(y_p)[i] = exp1_bits(CF(x_p)[i]);
}

kernel void k_max(constant u64 &x_p [[buffer(0)]],
                  constant u64 &out_p [[buffer(1)]],
                  constant int &n [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    device const float *x = CF(x_p);
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    MF(out_p)[0] = m;
}

kernel void k_exp_sub(constant u64 &x_p [[buffer(0)]],
                      constant u64 &m_p [[buffer(1)]],
                      constant u64 &y_p [[buffer(2)]],
                      constant int &n [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    int i = (int)gid;
    if (i < n) MU32(y_p)[i] = exp1_bits(CF(x_p)[i] - CF(m_p)[0]);
}

kernel void k_div(constant u64 &y_p [[buffer(0)]],
                  constant u64 &s_p [[buffer(1)]],
                  constant int &n [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    int i = (int)gid;
    if (i < n) MU32(y_p)[i] = div_exp_bits_rne(CU32(y_p)[i], tree32a(CF(s_p)));
}

kernel void k_exp_bits(constant u64 &y_p [[buffer(0)]],
                       constant u32 &base [[buffer(1)]],
                       constant int &n [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    int i = (int)gid;
    if (i < n) MU32(y_p)[i] = exp1_bits(bits_f32(base + (u32)i));
}

kernel void p_nop(constant u64 &unused [[buffer(0)]]) { (void)unused; }

/* ============================================================================
 * PART 2: Full Qwen4-35B-A3B Forward Pass Kernels (df_fwd.cu, DF_PACKED)
 * ============================================================================ */

#define AT(T, p) reinterpret_cast<T>((u64)(p) + so)
#define AT_I(T, p, i) reinterpret_cast<T>((u64)(p) + (u64)(i) * slab)

static inline float trees32(thread const float *v, int n, int s, threadgroup float *sm) {
    float p[32];
    UNROLL_ALL for (int d = 0; d < n; d++) sm[32 * s + ((d + s) & 31)] = v[d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL_ALL for (int st = 0; st < 32; st++) p[st] = sm[32 * st + ((s + st) & 31)];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return tree32r(p);
}

static inline int gt_nn(float a, float b) {
    int ia = (int)f32_bits(a);
    return ia > (int)f32_bits(b) && ia <= 0x7F800000;
}

/* ---- L-6 elementwise functions ---- */
static inline float sigmoid1(float x) { return precise::divide(1.0f, 1.0f + exp1_norm(-x)); }
static inline float silu1(float x) { return precise::divide(x, 1.0f + exp1_norm(-x)); }

static inline float log1p01(float t) {
    if (t < 0x1p-12f) return FMA(-0.5f * t, t, t);
    float u = 1.0f + t;
    float c = t - (u - 1.0f);
    float v = u;
    int k = 0;
    if (v > 0x1.6a09e6p+0f) { v = v * 0.5f; k = 1; }
    float f = v - 1.0f;
    float s = precise::divide(f, 2.0f + f);
    float z = s * s, w = z * z;
    float t1 = w * (0x1.999c26p-2f + w * 0x1.f13c4cp-3f);
    float t2 = z * (0x1.555554p-1f + w * 0x1.23d3dcp-2f);
    float r = t2 + t1;
    float hfsq = (0.5f * f) * f;
    float lo = (float)k * 0x1.2fefa2p-17f + precise::divide(c, u);
    float hi = (float)k * 0x1.62e3p-1f;
    return hi - ((hfsq - (s * (hfsq + r) + lo)) - f);
}

static inline float softplus1(float x) {
    float a = x < 0.0f ? -x : x;
    float l = log1p01(exp1_norm(-a));
    return x > 0.0f ? x + l : l;
}

static inline float signed_sqrt1(float s, float floor_) {
    float a = s < 0.0f ? -s : s;
    float r = sqrt_rne(gt_nn(a, floor_) ? a : floor_);
    return s < 0.0f ? -r : (s > 0.0f ? r : 0.0f);
}

/* ---- Float-form stripe product (L-4) ---- */
#define F_RD(i, W, X) float w##i, x##i; { const int k = k8_ + i; (void)k; w##i = (W); x##i = (X); }
#define F_ACC(a) a = FMA(w0, x0, a); a = FMA(w1, x1, a); a = FMA(w2, x2, a); a = FMA(w3, x3, a); \
                 a = FMA(w4, x4, a); a = FMA(w5, x5, a); a = FMA(w6, x6, a); a = FMA(w7, x7, a);
#define FOLD8(a, m, W, X) do { \
    int k8_ = 0; \
    for (; k8_ + 8 <= (m); k8_ += 8) { \
        F_RD(0, W, X) F_RD(1, W, X) F_RD(2, W, X) F_RD(3, W, X) F_RD(4, W, X) F_RD(5, W, X) F_RD(6, W, X) F_RD(7, W, X) \
        F_ACC(a) \
    } \
    for (; k8_ < (m); k8_++) { const int k = k8_; a = FMA((W), (X), a); } \
} while (0)

#define FOLD64(a, m, W, X) do { \
    int k8_ = 0; \
    for (; k8_ + 64 <= (m); k8_ += 64) { \
        float w_[64], x_[64]; \
        UNROLL_ALL for (int i_ = 0; i_ < 64; i_++) { const int k = k8_ + i_; (void)k; w_[i_] = (W); x_[i_] = (X); } \
        UNROLL_ALL for (int i_ = 0; i_ < 64; i_++) a = FMA(w_[i_], x_[i_], a); \
    } \
    for (; k8_ < (m); k8_++) { const int k = k8_; a = FMA((W), (X), a); } \
} while (0)

#define FOLD(a, m, W, X) do { if (deep) FOLD64(a, m, W, X); else FOLD8(a, m, W, X); } while (0)

static inline float lane_dot(int type, device const u8 *row, device const float *x, int n, int s, int deep) {
    float acc = 0.0f;
    device const float *xs = x + s;
    if (type == 0) {
        device const float *w = reinterpret_cast<device const float *>(row) + s;
        FOLD(acc, (n - s + 31) / 32, w[32 * k], xs[32 * k]);
    } else if (type == 30) {
        device const u16 *w = reinterpret_cast<device const u16 *>(row) + s;
        FOLD(acc, (n - s + 31) / 32, bits_f32((u32)w[32 * k] << 16), xs[32 * k]);
    } else if (type == 1) {
        for (int k = s; k < n; k += 32) acc = FMA(half_to_f32(rd16(row + 2 * k)), x[k], acc);
    }
    return acc;
}

/* ---- L-5 (edition 2): Zero-Copy GGUF Coded Stripe Products ---- */

static inline int dp4(u32 a, u32 b, int acc) {
    char4 va = as_type<char4>(a);
    char4 vb = as_type<char4>(b);
    return acc + (int)va.x * (int)vb.x + (int)va.y * (int)vb.y + (int)va.z * (int)vb.z + (int)va.w * (int)vb.w;
}

static inline u32 minus32(u32 x) { return ((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u; }

static inline u32 iq4_val(u32 n) {
    const u64 v = (n & 8u) ? 0x7159453526190D01ull : 0xF6EADDCFBFAD9881ull;
    return (u32)(v >> (8u * (n & 7u))) & 255u;
}

static inline void iq4_word(u32 w, thread u32 *A, thread u32 *B) {
    u32 a = 0, b = 0;
    UNROLL_ALL for (int i = 0; i < 4; i++) {
        a |= iq4_val((w >> (8 * i)) & 15u) << (8 * i);
        b |= iq4_val((w >> (8 * i + 4)) & 15u) << (8 * i);
    }
    *A = a; *B = b;
}

static inline device const u8 *iq4_hd(device const u8 *row, int pl, int b) { return row + (pl ? 8 : 136) * b; }
static inline device const u8 *iq4_run(device const u8 *row, int pl, int b, int j) { return pl ? row + 8 * pl + 16 * (pl * j + b) : row + 136 * b + 8 + 16 * j; }

struct run_t { u32 A[4], B[4]; int sa, sb, mn; float dw, dmin; };

/* Edition 3 (L-2b): the 32 trits of run j of a PT5 plane q (52 bytes, five trits a byte, weight i in
   trit i mod 5 of byte i / 5) as base-4 digits t + 1, two bits each, element e at bits 2e. The run
   starts at trit o = 32 j mod 5 of byte 32 j / 5 and reaches at most 7 bytes on. As df_fwd.cu. */
static inline u32 spread2(u32 v) { return (v | (v << 6) | (v << 12) | (v << 18)) & 0x03030303u; }
/* The base-4 forms of two values u in 0 .. 242 held at bits 0 and 16: digit i of u in base 3 at
   bits 2i of each half. With q_i = u / 3^i the form is u + q1 + 4 q2 + 16 q3 + 64 q4 (digit i is
   q_i - 3 q_(i+1)). Each quotient is a multiply and a shift, exact for u <= 242; a product is under
   2^16 in its half, and the masks drop what the high half's product leaves in bits 7..15. As df_fwd.cu. */
static inline u32 pt5_pair(u32 x) {
    const u32 q1 = (x * 171u >> 9) & 0x007F007Fu, q2 = (x * 57u >> 9) & 0x001F001Fu;
    const u32 q3 = (x * 19u >> 9) & 0x000F000Fu, q4 = (q2 * 57u >> 9) & 0x00030003u;
    return x + q1 + 4u * q2 + 16u * q3 + 64u * q4;
}
/* The base-4 forms of the four PT5 bytes of w: bytes 0 and 2 in *e, 1 and 3 in *o, 16 bits apart.
   A canonical byte (df_gt_check) is -121 .. +121, so byte ^ 0x80 is 7 .. 249 and taking 7 off it
   borrows from no other byte. */
static inline void pt5_four(u32 w, thread u32 *e, thread u32 *o) {
    const u32 u = (w ^ 0x80808080u) - 0x07070707u;
    *e = pt5_pair(u & 0x00FF00FFu); *o = pt5_pair(u >> 8 & 0x00FF00FFu);
}
/* Bytes p .. p + 3 of the words a, b at p mod 4 = s (bytes 0..3 of a, then of b). */
static inline u32 bytes_at(u32 a, u32 b, int s) { return (u32)(((u64)b << 32 | (u64)a) >> (8 * s)); }
static inline u64 gt_run(device const u8 *q, int j) {
    const int p0 = 32 * j / 5, o = 32 * j - 5 * p0, s = p0 & 3;
    device const u32 *w = reinterpret_cast<device const u32 *>(q + p0 - s);   /* planes start at multiples of 4 bytes */
    /* in the plane: j = 7 reads bytes 44..51 in two words; s != 0 (j 1, 3, 4, 6) reads three, at most to
       byte 47. Keep the guard on w[2]: for j = 7 it would be bytes 52..55, past a GT1_XS block or the tensor. */
    const u32 w0 = w[0], w1 = w[1], w2 = s ? w[2] : 0u;
    u32 e0, o0, e1, o1;
    pt5_four(bytes_at(w0, w1, s), &e0, &o0);
    pt5_four(bytes_at(w1, w2, s), &e1, &o1);
    const u64 lo = (u64)(e0 & 1023u) | (u64)(o0 & 1023u) << 10 | (u64)(e0 >> 16) << 20 | (u64)(o0 >> 16) << 30
                 | (u64)(e1 & 1023u) << 40 | (u64)(o1 & 1023u) << 50 | (u64)(e1 >> 16) << 60;
    const u64 hi = (u64)((e1 >> 16) >> 4) | (u64)(o1 >> 16) << 6;
    return o ? lo >> (2 * o) | hi << (64 - 2 * o) : lo;
}
/* Signed bytes v - k from bytes v >= 0 of at most 8, k = 1 or 4: no borrow crosses a byte. */
static inline u32 minus_k(u32 x, u32 k) { return ((x | 0x80808080u) - k * 0x01010101u) ^ 0x80808080u; }
/* The words of run j of a GT1_XS or GT2_XS block: w = t, or 3 t_hi + t_lo. */
static inline void gt_words(int type, device const u8 *blk, int j, thread u32 *A, thread u32 *B) {
    const u64 lo = gt_run(blk + 12, j), hi = type == 1002 ? gt_run(blk + 64, j) : (u64)0;
    UNROLL_ALL for (int c = 0; c < 4; c++) {
        u32 a = spread2((u32)(lo >> (8 * c)) & 255u), b = spread2((u32)(lo >> (32 + 8 * c)) & 255u);
        if (type == 1002) {
            a += 3u * spread2((u32)(hi >> (8 * c)) & 255u); b += 3u * spread2((u32)(hi >> (32 + 8 * c)) & 255u);
            A[c] = minus_k(a, 4u); B[c] = minus_k(b, 4u);
        } else { A[c] = minus_k(a, 1u); B[c] = minus_k(b, 1u); }
    }
}

/* Zero-copy GGUF block reader: reads Q8_0 (34B), IQ4_XS (136B), Q4_K (144B), Q5_K (176B), and Q6_K (210B)
 * directly in their on-disk GGUF format (no host relay_block or q8_card memory duplication). */
static inline void run_load(int type, device const u8 *row, int pl, int k, int j, thread run_t *R) {
    const int b = k >> 3;
    R->mn = 0; R->dmin = 0.0f;
    if (type == 8) {
        const u32 h = q8_block(row + 34 * k, R->A, R->B);
        R->sa = R->sb = 1;
        R->dw = half_f(h);
    } else if (type == 23) {
        const u64 hd = *reinterpret_cast<device const u64 *>(iq4_hd(row, pl, b));
        const u32 h = (u32)hd, sl = (u32)(hd >> 32), sh = h >> 16;
        device const u64 *cp = reinterpret_cast<device const u64 *>(iq4_run(row, pl, b, j));
        const u64 c0 = cp[0], c1 = cp[1];
        UNROLL_ALL for (int c = 0; c < 4; c++) {
            const u32 w = c < 2 ? (u32)(c0 >> (32 * c)) : (u32)(c1 >> (32 * (c - 2)));
            iq4_word(w, &R->A[c], &R->B[c]);
        }
        R->sa = R->sb = (int)(((sl >> (4 * j)) & 15) | (((sh >> (2 * j)) & 3) << 4)) - 32;
        R->dw = half_f(h & 65535u);
    } else if (type == 12 || type == 13) {
        device const u8 *blk = row + (type == 13 ? 176 : 144) * b;
        const uint4 hd = *reinterpret_cast<device const uint4 *>(blk);
        const u32 h = hd.x, pa = hd.y, pb = hd.z, pc = hd.w;
        device const u8 *ql = blk + (type == 13 ? 48 : 16) + 32 * (j >> 1);
        const u32 sh = (u32)(4 * (j & 1));
        const uint4 qla = *reinterpret_cast<device const uint4 *>(ql);
        const uint4 qlb = *reinterpret_cast<device const uint4 *>(ql + 16);
        uint4 A4 = (qla >> sh) & 0x0F0F0F0Fu;
        uint4 B4 = (qlb >> sh) & 0x0F0F0F0Fu;
        if (type == 13) {
            const uint4 qha = *reinterpret_cast<device const uint4 *>(blk + 16);
            const uint4 qhb = *reinterpret_cast<device const uint4 *>(blk + 32);
            A4 |= ((qha >> (u32)j) & 0x01010101u) << 4;
            B4 |= ((qhb >> (u32)j) & 0x01010101u) << 4;
        }
        R->A[0] = A4.x; R->A[1] = A4.y; R->A[2] = A4.z; R->A[3] = A4.w;
        R->B[0] = B4.x; R->B[1] = B4.y; R->B[2] = B4.z; R->B[3] = B4.w;
        R->sa = R->sb = q4k_sc(pa, pc, j); R->mn = q4k_mn(pb, pc, j);
        R->dw = half_f(h & 65535u); R->dmin = half_f(h >> 16);
    } else if (type == 1001 || type == 1002) {          /* edition 3: s = ls * sum(w * q), the same integer as df_int_block */
        device const u8 *blk = row + (type == 1002 ? 116 : 64) * b;
        gt_words(type, blk, j, R->A, R->B);
        R->sa = R->sb = (int)(i8)blk[4 + j];
        R->dw = half_f(rd16(blk));
    } else {
        device const u8 *blk = row + 210 * b;
        device const u8 *ql = blk + 64 * (j >> 2) + 32 * (j & 1);
        device const u8 *qh = blk + 128 + 32 * (j >> 2);
        const u32 sh = (u32)(4 * ((j >> 1) & 1)), qsh = (u32)(2 * (j & 3));
        UNROLL_ALL for (int c = 0; c < 4; c++) {
            const u32 qla = rd32(ql + 4 * c), qlb = rd32(ql + 16 + 4 * c);
            const u32 qha = rd32(qh + 4 * c), qhb = rd32(qh + 16 + 4 * c);
            R->A[c] = minus32(((qla >> sh) & 0x0F0F0F0Fu) | (((qha >> qsh) & 0x03030303u) << 4));
            R->B[c] = minus32(((qlb >> sh) & 0x0F0F0F0Fu) | (((qhb >> qsh) & 0x03030303u) << 4));
        }
        R->sa = (int)(i8)blk[192 + 2 * j];
        R->sb = (int)(i8)blk[192 + 2 * j + 1];
        R->dw = half_f(rd16(blk + 208));
    }
}

/* Stripe k of the codes: its 32 bytes, its scale and (Q4_K, Q5_K) its sum. */
struct xs_t { u32 qa[4], qb[4]; float fx; int mx; };
static inline xs_t x_load(int type, device const u8 *xq, int n, int k) {
    xs_t X;
    device const uint4 *qv = reinterpret_cast<device const uint4 *>(xq + 32 * k);
    const uint4 qa4 = qv[0], qb4 = qv[1];
    X.qa[0] = qa4.x; X.qa[1] = qa4.y; X.qa[2] = qa4.z; X.qa[3] = qa4.w;
    X.qb[0] = qb4.x; X.qb[1] = qb4.y; X.qb[2] = qb4.z; X.qb[3] = qb4.w;
    X.fx = reinterpret_cast<device const float *>(xq + n)[k];
    X.mx = type == 12 || type == 13 ? reinterpret_cast<device const int *>(xq + n + 4 * (n / 32))[k] : 0;
    return X;
}
static inline float x_term(int type, thread const run_t *R, thread const xs_t &X, float acc) {
    int ta = 0, tb = 0;
    UNROLL_ALL for (int c = 0; c < 4; c++) { ta = dp4(R->A[c], X.qa[c], ta); tb = dp4(R->B[c], X.qb[c], tb); }
    acc = FMA((float)(R->sa * ta + R->sb * tb), R->dw * X.fx, acc);
    if (type == 12 || type == 13) acc = FMA(-(float)(R->mn * X.mx), R->dmin * X.fx, acc);
    return acc;
}
static inline float run_term(int type, thread const run_t *R, device const u8 *xq, int n, int k, float acc) {
    const xs_t X = x_load(type, xq, n, k);
    return x_term(type, R, X, acc);
}

/* Two products in one multiply. For a pair word D = d0 + d1 * 2^16 and an x pair word B = x1 + x0 * 2^16
   (as integers), D * B = d0 x1 + (d0 x0 + d1 x1) 2^16 + d1 x0 2^32. Summed over pairs mod 2^32, the middle
   S = sum (d0 x0 + d1 x1) comes back as (sum + 2^15) >> 16 (arithmetic) whenever |S| < 2^15 and the low
   sum |L| = |sum d0 x1| < 2^15, which every use below keeps (codes |x| <= 127):
     GT1_XS, GT2_XS digit planes d in 0..2, 8 pairs a half: |S| <= 4,064, |L| <= 2,032;
     Q6_K values -32..31, 4 pairs a quarter: |S| <= 32,512, |L| <= 16,256.
   So ta and tb are the same integers run_term forms, and every float operation after them is unchanged.
   Pairing: GT elements (e, e + 8) of a half (digits e and e + 8 of a 32-bit plane word sit 16 bits apart);
   Q6_K elements (4c + i, 4c + i + 2) of a half (bytes i and i + 2 of word c). Q4_K by pairs measured no gain. */
struct xp_t { u32 b[16]; int sa, sb; };
static inline xp_t x_pairs(int type, thread const xs_t &X) {
    xp_t P;
    P.sa = 0; P.sb = 0;
    if (type == 14) {
        UNROLL_ALL for (int c = 0; c < 4; c++) {
            const char4 va = as_type<char4>(X.qa[c]), vb = as_type<char4>(X.qb[c]);
            P.b[2 * c]         = (u32)((int)va.z + (int)va.x * 65536); P.b[2 * c + 1]     = (u32)((int)va.w + (int)va.y * 65536);
            P.b[8 + 2 * c]     = (u32)((int)vb.z + (int)vb.x * 65536); P.b[8 + 2 * c + 1] = (u32)((int)vb.w + (int)vb.y * 65536);
        }
        return P;
    }
    UNROLL_ALL for (int h = 0; h < 2; h++) {
        const u32 w0 = h ? X.qb[0] : X.qa[0], w1 = h ? X.qb[1] : X.qa[1], w2 = h ? X.qb[2] : X.qa[2], w3 = h ? X.qb[3] : X.qa[3];
        const char4 lo0 = as_type<char4>(w0), lo1 = as_type<char4>(w1), hi0 = as_type<char4>(w2), hi1 = as_type<char4>(w3);
        const int e0[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
        const int e8[8] = {hi0.x, hi0.y, hi0.z, hi0.w, hi1.x, hi1.y, hi1.z, hi1.w};
        int sum = 0;
        UNROLL_ALL for (int e = 0; e < 8; e++) { P.b[8 * h + e] = (u32)(e8[e] + e0[e] * 65536); sum += e0[e] + e8[e]; }
        if (h) P.sb = sum; else P.sa = sum;
    }
    return P;
}
static inline int pair_mid(u32 acc) { return (int)(acc + 0x8000u) >> 16; }
/* The middle sums of one 32-bit GT plane word against a half's pairs. */
static inline int gt_half(u32 w, thread const u32 *b) {
    u32 acc = 0u;
    UNROLL_ALL for (int e = 0; e < 8; e++) acc += ((w >> (2 * e)) & 0x00030003u) * b[e];
    return pair_mid(acc);
}
/* run_load + run_term for GT1_XS, GT2_XS and Q4_K by pair words; the same acc. */
static inline float pair_term(int type, device const u8 *row, int k, int j, thread const xs_t &X, thread const xp_t &P, float acc) {
    const int b = k >> 3;
    if (type == 14) {
        device const u8 *blk = row + 210 * b;
        device const u8 *ql = blk + 64 * (j >> 2) + 32 * (j & 1);
        device const u8 *qh = blk + 128 + 32 * (j >> 2);
        const u32 sh = (u32)(4 * ((j >> 1) & 1)), qsh = (u32)(2 * (j & 3));
        int t[2];
        UNROLL_ALL for (int h = 0; h < 2; h++) {
            int sum = 0;
            UNROLL_ALL for (int q = 0; q < 2; q++) {
                u32 acc2 = 0u;
                UNROLL_ALL for (int c = 2 * q; c < 2 * q + 2; c++) {
                    const u32 wl = rd32(ql + 16 * h + 4 * c), wh = rd32(qh + 16 * h + 4 * c);
                    UNROLL_ALL for (int i = 0; i < 2; i++) {
                        const u32 d = (((wl >> (sh + 8u * (u32)i)) & 0x000F000Fu) | (((wh >> (qsh + 8u * (u32)i)) & 0x00030003u) << 4)) - 0x00200020u;
                        acc2 += d * P.b[8 * h + 2 * c + i];
                    }
                }
                sum += pair_mid(acc2);
            }
            t[h] = sum;
        }
        return FMA((float)((int)(i8)blk[192 + 2 * j] * t[0] + (int)(i8)blk[192 + 2 * j + 1] * t[1]), half_f(rd16(blk + 208)) * X.fx, acc);
    }
    device const u8 *blk = row + (type == 1002 ? 116 : 64) * b;
    const u64 lo = gt_run(blk + 12, j);
    int ta = gt_half((u32)lo, P.b), tb = gt_half((u32)(lo >> 32), P.b + 8);
    if (type == 1002) {
        const u64 hi = gt_run(blk + 64, j);
        ta = ta + 3 * gt_half((u32)hi, P.b) - 4 * P.sa; tb = tb + 3 * gt_half((u32)(hi >> 32), P.b + 8) - 4 * P.sb;
    } else { ta -= P.sa; tb -= P.sb; }
    const int sc = (int)(i8)blk[4 + j];
    return FMA((float)(sc * ta + sc * tb), half_f(rd16(blk)) * X.fx, acc);
}
static inline bool pair_type(int type) { return type == 14 || type == 1001 || type == 1002; }

constant i8 k_iq4_lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline float lane_int(int type, device const u8 *row, int pl, device const u8 *xq, int n, int s) {
    const int nt = n / 32, j = s & 7;
    float acc = 0.0f;
    if (type == 23) {
        device const float *d_x = reinterpret_cast<device const float *>(xq + n);
        for (int k = s; k < nt; k += 32) {
            const int b = k >> 3;
            const u64 hd = *reinterpret_cast<device const u64 *>(iq4_hd(row, pl, b));
            const u32 h = (u32)hd, sl = (u32)(hd >> 32), sh = h >> 16;
            const int ls = (int)(((sl >> (4 * j)) & 15u) | (((sh >> (2 * j)) & 3u) << 4)) - 32;
            const float dw = half_f(h & 65535u);
            device const u64 *cp = reinterpret_cast<device const u64 *>(iq4_run(row, pl, b, j));
            const u64 c0 = cp[0], c1 = cp[1];
            device const uint4 *qv = reinterpret_cast<device const uint4 *>(xq + 32 * k);
            const uint4 qa4 = qv[0], qb4 = qv[1];
            const u32 w4[4] = {(u32)c0, (u32)(c0 >> 32), (u32)c1, (u32)(c1 >> 32)};
            const u32 qa[4] = {qa4.x, qa4.y, qa4.z, qa4.w};
            const u32 qb[4] = {qb4.x, qb4.y, qb4.z, qb4.w};
            int ssum = 0;
            UNROLL_ALL for (int c = 0; c < 4; c++) {
                const uchar4 wb = as_type<uchar4>(w4[c]);
                const char4 va = as_type<char4>(qa[c]), vb = as_type<char4>(qb[c]);
                ssum += (int)k_iq4_lut[wb.x & 15u] * (int)va.x + (int)k_iq4_lut[wb.y & 15u] * (int)va.y
                      + (int)k_iq4_lut[wb.z & 15u] * (int)va.z + (int)k_iq4_lut[wb.w & 15u] * (int)va.w
                      + (int)k_iq4_lut[wb.x >> 4]  * (int)vb.x + (int)k_iq4_lut[wb.y >> 4]  * (int)vb.y
                      + (int)k_iq4_lut[wb.z >> 4]  * (int)vb.z + (int)k_iq4_lut[wb.w >> 4]  * (int)vb.w;
            }
            acc = FMA((float)(ls * ssum), dw * d_x[k], acc);
        }
        return acc;
    }
    if (pair_type(type)) {
        for (int k = s; k < nt; k += 32) {
            const xs_t X = x_load(type, xq, n, k);
            const xp_t P = x_pairs(type, X);
            acc = pair_term(type, row, k, j, X, P, acc);
        }
        return acc;
    }
    for (int k = s; k < nt; k += 32) {
        run_t R;
        run_load(type, row, pl, k, j, &R);
        acc = run_term(type, &R, xq, n, k, acc);
    }
    return acc;
}

struct code_t { int qi; float dv, tot; };

static inline code_t act32_run(float v, device u8 *q, int n, int k, int s) {
    code_t c = {0, 0.0f, 0.0f};
    const float a = bits_f32(f32_bits(v) & 0x7FFFFFFFu);
    const float nbad = wsum(a - a == 0.0f ? 0.0f : 1.0f, s);
    const float amax = wmax(a, s);
    if (nbad > 0.0f) c.dv = bits_f32(0x7FC00000u);
    else if (!(amax < 0x1p-100f)) {
        const float inv = precise::divide(127.0f, amax);
        float r = rne(v * inv);
        c.dv = precise::divide(amax, 127.0f);
        if (r > 127.0f) r = 127.0f;
        if (r < -127.0f) r = -127.0f;
        c.qi = (int)r;
    }
    q[32 * k + s] = (u8)(i8)c.qi;
    c.tot = wsum((float)c.qi, s);
    if (s == 0) {
        reinterpret_cast<device float *>(q + n)[k] = c.dv;
        reinterpret_cast<device int *>(q + n + 4 * (n / 32))[k] = (int)c.tot;
    }
    return c;
}

static inline void block_code(float v, device u8 *xq, int n, int i, int s, threadgroup float *sb) {
    if (s == 0) sb[i & 31] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((i & 31) == 0 && i < n) act32_run(sb[s], xq, n, i >> 5, s);
}

static inline void act32_body(int t, device const df_job *jobs, int njobs) {
    int w = t >> 5, s = t & 31, j = 0;
    while (j < njobs && (jobs[j].q0 < 0 || w >= jobs[j].q0 + jobs[j].n_in / 32)) j++;
    if (j == njobs) return;
    device const df_job *b = jobs + j;
    const int k = w - b->q0, n = b->n_in;
    if (k < 0) return;
    act32_run(CF(b->x)[32 * k + s], MU8(b->xq), n, k, s);
}

kernel void k_act32(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    act32_body((int)gid, reinterpret_cast<device const df_job *>(jobs), njobs);
}
kernel void k_act32_b(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]],
                      constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    act32_body(t, AT(device const df_job *, jobs), njobs);
}

#define TYPE_OF(b, T) ((T) < 0 ? (b)->type : (T) == 12 ? ((b)->type == 13 ? 13 : 12) : (T))
#define CODED(ty) ((ty) == 8 || (ty) == 12 || (ty) == 13 || (ty) == 14 || (ty) == 23 || (ty) == 1001 || (ty) == 1002)

static inline float q8_stripe(device const u8 *row, device const u8 *xq, int s) {
    const int N = 8;
    device const uint4 *x = reinterpret_cast<device const uint4 *>(xq);
    device const float *sx = reinterpret_cast<device const float *>(xq + 1024 * N);
    uint4 wa[N], wb[N], xa[N], xb[N];
    float scale[N];
    UNROLL_ALL for (int i = 0; i < N; i++) {
        const int k = s + 32 * i;
        u32 A[4], B[4];
        const u32 h = q8_block(row + 34 * k, A, B);
        wa[i] = uint4(A[0], A[1], A[2], A[3]);
        wb[i] = uint4(B[0], B[1], B[2], B[3]);
        xa[i] = x[2 * k]; xb[i] = x[2 * k + 1];
        scale[i] = half_f(h) * sx[k];
    }
    float acc = 0.0f;
    UNROLL_ALL for (int i = 0; i < N; i++) {
        int a = 0, b = 0;
        a = dp4(wa[i].x, xa[i].x, a); a = dp4(wa[i].y, xa[i].y, a);
        a = dp4(wa[i].z, xa[i].z, a); a = dp4(wa[i].w, xa[i].w, a);
        b = dp4(wb[i].x, xb[i].x, 0); b = dp4(wb[i].y, xb[i].y, b);
        b = dp4(wb[i].z, xb[i].z, b); b = dp4(wb[i].w, xb[i].w, b);
        acc = FMA((float)(a + b), scale[i], acc);
    }
    return acc;
}

static inline float row_lane(device const df_job *b, dptr w, u64 row, int deep, int ty, int s) {
    device const u8 *r = CU8(w) + row * (u64)b->rb;
    if (ty == 8 && deep && b->n_in == 8192)
        return q8_stripe(r, CU8(b->xq), s);
    if (CODED(ty)) return lane_int(ty, r, (int)b->pl, CU8(b->xq), b->n_in, s);
    return lane_dot(ty, r, CF(b->x), b->n_in, s, deep);
}
#define ROW_DOT(b, w, row, deep, TY) wsum(row_lane(b, w, row, deep, TY, s), s)

#define GRP_L(nt) ((nt) <= 8 ? 8 : 16)
static inline float grp_sum(float v, int L, int s) {
    (void)s;
    v = v + 0.0f;
    if (L == 8) v = v + 0.0f; else v = v + SHFL(v, 8);
    v = v + SHFL(v, 4); v = v + SHFL(v, 2); v = v + SHFL(v, 1);
    return v;
}

static inline float mv_put(device const df_job *b, int r, int p, float v) {
    if (b->post == DF_POST_SCALE) v = v * b->c;
    else if (b->post == DF_POST_SCALE_SILU) v = silu1(v * b->c);
    else if (b->post == DF_POST_GATE) v = CF(b->aux)[r] * sigmoid1(v);
    else if (b->post == DF_POST_SIGMOID) v = sigmoid1(v);
    else if (b->post == DF_POST_DECAY) v = exp1(softplus1(v + CF(b->aux)[r]) * CF(b->aux2)[r]);
    MF(b->y)[(u64)p * (u64)b->y_step + r] = v;
    return v;
}

static inline float mv_row(int t, device const df_job *jobs, int njobs, device const int *pp, int deep, int T) {
    int r = t >> 5, s = t & 31, j = 0, p = *pp;
    while (j < njobs && r >= jobs[j].row0 + jobs[j].n_out) j++;
    if (j == njobs) return 0.0f;
    device const df_job *b = jobs + j;
    r -= b->row0;
    u64 row = (u64)r;
    if (b->pick) row += (u64)CI(b->pick)[b->pick_i] * (u64)b->pick_rows;
    float v;
#define MV_DOT(TY) do { v = ROW_DOT(b, b->w, row, deep, TY); \
                        if (b->post == DF_POST_SWIGLU) v = silu1(v) * ROW_DOT(b, b->w2, row, deep, TY); } while (0)
    if (!deep && T >= 0 && b->type == 0) MV_DOT(0); else MV_DOT(TYPE_OF(b, T));
    return s == 0 ? mv_put(b, r, p, v) : v;
}

#define DEF_K_MV(name, deep, T) \
kernel void name(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]], constant u64 &pp [[buffer(2)]], \
                 uint gid [[thread_position_in_grid]]) { \
    (void)mv_row((int)gid, reinterpret_cast<device const df_job *>(jobs), njobs, CI(pp), deep, T); \
} \
kernel void name##_b(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]], constant u64 &pp [[buffer(2)]], \
                     constant int &per [[buffer(3)]], constant int &nslot [[buffer(4)]], constant u64 &slab [[buffer(5)]], \
                     uint gid [[thread_position_in_grid]]) { \
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab; \
    (void)mv_row(t, AT(device const df_job *, jobs), njobs, AT(device const int *, pp), deep, T); \
}

/* RW rows a simdgroup (a step's non-deep stage): each lane's code stripes are read once and serve every
   row (and, for DF_POST_SWIGLU, the rows of w2). Every row folds its terms exactly as mv_row does: lane
   s takes k = s, s + 32, ... in order, then wsum. A group that straddles two jobs, or a job lane_int does
   not take this way, goes row by row through mv_row. */
template<int RW, bool SW>
static inline void lane_rows(int type, device const u8 *wa, device const u8 *va, u64 rb,
                             int pl, device const u8 *xq, int n, int s, thread float *acc) {
    const int nt = n / 32, j = s & 7;
    UNROLL_ALL for (int i = 0; i < 2 * RW; i++) acc[i] = 0.0f;
    if (pair_type(type)) {
        for (int k = s; k < nt; k += 32) {
            const xs_t X = x_load(type, xq, n, k);
            const xp_t P = x_pairs(type, X);
            UNROLL_ALL for (int i = 0; i < RW; i++) acc[i] = pair_term(type, wa + (u64)i * rb, k, j, X, P, acc[i]);
            if (SW) {
                UNROLL_ALL for (int i = 0; i < RW; i++) acc[RW + i] = pair_term(type, va + (u64)i * rb, k, j, X, P, acc[RW + i]);
            }
        }
        return;
    }
    for (int k = s; k < nt; k += 32) {
        const xs_t X = x_load(type, xq, n, k);
        run_t Q;
        UNROLL_ALL for (int i = 0; i < RW; i++) { run_load(type, wa + (u64)i * rb, pl, k, j, &Q); acc[i] = x_term(type, &Q, X, acc[i]); }
        if (SW) {
            UNROLL_ALL for (int i = 0; i < RW; i++) { run_load(type, va + (u64)i * rb, pl, k, j, &Q); acc[RW + i] = x_term(type, &Q, X, acc[RW + i]); }
        }
    }
}

template<int RW>
static inline void mv_rows(int t, device const df_job *jobs, int njobs, device const int *pp, int T) {
    const int w = t >> 5, s = t & 31, r0 = RW * w;
    int j = 0;
    while (j < njobs && r0 >= jobs[j].row0 + jobs[j].n_out) j++;
    if (j == njobs) return;
    device const df_job *b = jobs + j;
    const int ra = r0 - b->row0, ty = TYPE_OF(b, T);
    if (ra + RW > b->n_out || b->type == 0 || !CODED(ty) || ty == 23) {
        UNROLL_ALL for (int i = 0; i < RW; i++) (void)mv_row(32 * (r0 + i) + s, jobs, njobs, pp, 0, T);
        return;
    }
    const int p = *pp;
    u64 row = (u64)ra;
    if (b->pick) row += (u64)CI(b->pick)[b->pick_i] * (u64)b->pick_rows;
    device const u8 *wa = CU8(b->w) + row * (u64)b->rb;
    float acc[2 * RW];
    if (b->post == DF_POST_SWIGLU) {
        lane_rows<RW, true>(ty, wa, CU8(b->w2) + row * (u64)b->rb, (u64)b->rb, (int)b->pl, CU8(b->xq), b->n_in, s, acc);
        UNROLL_ALL for (int i = 0; i < RW; i++) {
            const float g = wsum(acc[i], s), u = wsum(acc[RW + i], s);
            if (s == 0) (void)mv_put(b, ra + i, p, silu1(g) * u);
        }
    } else {
        lane_rows<RW, false>(ty, wa, wa, (u64)b->rb, (int)b->pl, CU8(b->xq), b->n_in, s, acc);
        UNROLL_ALL for (int i = 0; i < RW; i++) {
            const float v = wsum(acc[i], s);
            if (s == 0) (void)mv_put(b, ra + i, p, v);
        }
    }
}
#define DEF_K_MVR(name, T, RW) \
kernel void name(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]], constant u64 &pp [[buffer(2)]], \
                 uint gid [[thread_position_in_grid]]) { \
    mv_rows<RW>((int)gid, reinterpret_cast<device const df_job *>(jobs), njobs, CI(pp), T); \
}
DEF_K_MVR(k_mv2_q8, 8, 2)
DEF_K_MVR(k_mv2_qk, 12, 2)
DEF_K_MVR(k_mv2_q6, 14, 2)
DEF_K_MVR(k_mv2_gt1, 1001, 2)
DEF_K_MVR(k_mv2_gt2, 1002, 2)

DEF_K_MV(k_mv, 0, -1)
DEF_K_MV(k_mv_q8, 0, 8)
DEF_K_MV(k_mv_qk, 0, 12)
DEF_K_MV(k_mv_q6, 0, 14)
DEF_K_MV(k_mv_iq4, 0, 23)
DEF_K_MV(k_mv_gt1, 0, 1001)
DEF_K_MV(k_mv_gt2, 0, 1002)

#define DEF_K_MVD(name, T) \
kernel void name(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]], constant u64 &pp [[buffer(2)]], \
                 constant u64 &xq [[buffer(3)]], constant int &n [[buffer(4)]], uint gid [[thread_position_in_grid]]) { \
    threadgroup float sb[32]; \
    int t = (int)gid; \
    float v = mv_row(t, reinterpret_cast<device const df_job *>(jobs), njobs, CI(pp), 1, T); \
    if (xq) block_code(v, MU8(xq), n, t >> 5, t & 31, sb); \
} \
kernel void name##_b(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]], constant u64 &pp [[buffer(2)]], \
                     constant u64 &xq [[buffer(3)]], constant int &n [[buffer(4)]], \
                     constant int &per [[buffer(5)]], constant int &nslot [[buffer(6)]], constant u64 &slab [[buffer(7)]], \
                     uint gid [[thread_position_in_grid]]) { \
    (void)xq; (void)n; \
    int t = (int)gid, sbi = t / per; if (sbi >= nslot) return; t -= sbi * per; const u64 so = (u64)sbi * slab; \
    (void)mv_row(t, AT(device const df_job *, jobs), njobs, AT(device const int *, pp), 1, T); \
}

DEF_K_MVD(k_mv_deep, -1)
DEF_K_MVD(k_mv_q8_deep, 8)

/* A step's deep Q8_0 stage, one row a threadgroup of 256: thread k takes stripe k's integer sum and
   scale (the same two numbers q8_stripe and run_term form), then lane s of simdgroup 0 folds its chain
   k = s, s + 32, ... in that order and wsum sums the lanes. The bytes and the order of every float
   operation are those of k_mv_q8_deep; only who computes each integer changes (the stage held 32 threads
   a row, too few to keep the GPU's loads in flight). Jobs: Q8_0, no pick, codes in xq, n_in / 32 <= 256. */
kernel void k_mv_q8_split(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]], constant u64 &pp [[buffer(2)]],
                          uint tg [[threadgroup_position_in_grid]], uint ti [[thread_position_in_threadgroup]]) {
    threadgroup float sd[256], sc[256];
    device const df_job *J = reinterpret_cast<device const df_job *>(jobs);
    int r = (int)tg, j = 0;
    while (j < njobs && r >= J[j].row0 + J[j].n_out) j++;
    if (j == njobs) return;
    device const df_job *b = J + j;
    r -= b->row0;
    const int n = b->n_in, nt = n / 32, k = (int)ti;
    device const u8 *xq = CU8(b->xq);
    if (k < nt) {
        device const u8 *blk = CU8(b->w) + (u64)r * (u64)b->rb + 34 * k;
        device const uint4 *x = reinterpret_cast<device const uint4 *>(xq);
        const uint4 xa = x[2 * k], xb = x[2 * k + 1];
        u32 A[4], B[4];
        const u32 hb = q8_block(blk, A, B);
        const uint4 wa = uint4(A[0], A[1], A[2], A[3]), wb = uint4(B[0], B[1], B[2], B[3]);
        int a = 0, c = 0;
        a = dp4(wa.x, xa.x, a); a = dp4(wa.y, xa.y, a); a = dp4(wa.z, xa.z, a); a = dp4(wa.w, xa.w, a);
        c = dp4(wb.x, xb.x, 0); c = dp4(wb.y, xb.y, c); c = dp4(wb.z, xb.z, c); c = dp4(wb.w, xb.w, c);
        sd[k] = (float)(a + c);
        sc[k] = half_f(hb) * reinterpret_cast<device const float *>(xq + n)[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti >= 32) return;
    const int s = (int)ti;
    float acc = 0.0f;
    for (int q = s; q < nt; q += 32) acc = FMA(sd[q], sc[q], acc);
    const float v = wsum(acc, s);
    if (s == 0) (void)mv_put(b, r, *CI(pp), v);
}

template<bool BF>
static inline void mv_float_tile(device const df_job *b, device const int *pp, int slot0, int row0, int s, u64 slab) {
    const int n = b->n_in;
    device const float *x = AT_I(device const float *, b->x, slot0) + s;
    device const u8 *w = CU8(b->w) + (u64)row0 * b->rb + s * (BF ? 2 : 4);
    float acc[32] = {};
    LOOP1 for (int k = 0; k < n; k += 64) {
        UNROLL_ALL for (int i = 0; i < 64; i += 32) {
            float a[8], v[4];
            UNROLL_ALL for (int p = 0; p < 8; p++) a[p] = AT_I(device const float *, (u64)x, p)[k + i];
            UNROLL_ALL for (int r = 0; r < 4; r++) {
                device const u8 *wr = w + (u64)r * b->rb;
                v[r] = BF ? bits_f32((u32)reinterpret_cast<device const u16 *>(wr)[k + i] << 16)
                          : reinterpret_cast<device const float *>(wr)[k + i];
            }
            UNROLL_ALL for (int r = 0; r < 4; r++) UNROLL_ALL for (int p = 0; p < 8; p++)
                acc[8 * r + p] = FMA(v[r], a[p], acc[8 * r + p]);
        }
    }
    const int slot = slot0 + (s & 7);
    UNROLL_ALL for (int gap = 16; gap; gap >>= 1) {
        const int upper = s & gap;
        UNROLL_ALL for (int j = 0; j < gap; j++) {
            const float u = acc[j], v = acc[j + gap];
            const float other = wget(upper ? u : v, s, s ^ gap);
            acc[j] = upper ? other + v : u + other;
        }
    }
    mv_put(AT_I(device const df_job *, (u64)b, slot), row0 + (s >> 3), *AT_I(device const int *, (u64)pp, slot), acc[0]);
}

kernel void k_mvf_b(constant u64 &jobs_p [[buffer(0)]], constant int &njobs [[buffer(1)]], constant u64 &pp_p [[buffer(2)]],
                    constant int &per [[buffer(3)]], constant int &nslot [[buffer(4)]], constant u64 &slab [[buffer(5)]],
                    uint gid [[thread_position_in_grid]]) {
    device const df_job *jobs = reinterpret_cast<device const df_job *>(jobs_p);
    device const int *pp = CI(pp_p);
    const int t = (int)gid, s = t & 31, warp = t >> 5;
    const int ng = (nslot + DF_FP - 1) / DF_FP, nt = per >> 5;
    if (warp >= nt * ng) return;
    const int span = nt <= 192 ? nt : 32;
    const int base = (warp / (span * ng)) * span;
    const int rows = nt - base >= span ? span : nt - base;
    const int local_warp = warp - base * ng;
    const int pg = local_warp / rows, tw = base + local_warp % rows;
    const int slot0 = DF_FP * pg;

    int w = tw, j_ = 0;
    while (j_ < njobs) { const int ntl = (jobs[j_].n_out + DF_FR - 1) / DF_FR; if (w < ntl) break; w -= ntl; j_++; }
    if (j_ == njobs) return;
    device const df_job *b = jobs + j_;
    if ((b->type != 0 && b->type != 30) || b->pick) return;
    const int bf = b->type == 30, n = b->n_in;
    const int nrow = b->n_out - DF_FR * w < DF_FR ? b->n_out - DF_FR * w : DF_FR;
    const int npos = nslot - slot0 < DF_FP ? nslot - slot0 : DF_FP;
    const int nh = b->post == DF_POST_SWIGLU ? 2 : 1;
    if (nh == 1 && npos == 8 && !(n & 63) && nrow == 4) {
        if (bf) mv_float_tile<true>(b, pp, slot0, 4 * w, s, slab);
        else mv_float_tile<false>(b, pp, slot0, 4 * w, s, slab);
        return;
    }
    device const float *x[DF_FP];
    UNROLL_ALL for (int p = 0; p < DF_FP; p++) x[p] = AT_I(device const float *, b->x, slot0 + (p < npos ? p : npos - 1)) + s;
    float v[2];
    LOOP1 for (int h = 0; h < nh; h++) {
        device const u8 *wr[DF_FR];
        float acc[32];
        UNROLL_ALL for (int r = 0; r < DF_FR; r++)
            wr[r] = CU8(h ? b->w2 : b->w) + (u64)(DF_FR * w + (r < nrow ? r : nrow - 1)) * (u64)b->rb + (bf ? 2 : 4) * s;
        UNROLL_ALL for (int i = 0; i < 32; i++) acc[i] = 0.0f;
        #pragma unroll 2
        for (int k = 0; k + s < n; k += 32) {
            float wv[DF_FR], xv[DF_FP];
            UNROLL_ALL for (int r = 0; r < DF_FR; r++)
                wv[r] = bf ? bits_f32((u32)reinterpret_cast<device const u16 *>(wr[r])[k] << 16)
                           : reinterpret_cast<device const float *>(wr[r])[k];
            UNROLL_ALL for (int p = 0; p < DF_FP; p++) xv[p] = x[p][k];
            UNROLL_ALL for (int r = 0; r < DF_FR; r++) UNROLL_ALL for (int p = 0; p < DF_FP; p++)
                acc[DF_FP * r + p] = FMA(wv[r], xv[p], acc[DF_FP * r + p]);
        }
        UNROLL_ALL for (int gap = 16; gap; gap >>= 1) {
            const int upper = s & gap;
            UNROLL_ALL for (int j = 0; j < gap; j++) {
                const float vx = acc[j], vy = acc[j + gap];
                const float vz = wget(upper ? vx : vy, s, s ^ gap);
                acc[j] = upper ? vz + vy : vx + vz;
            }
        }
        v[h] = acc[0];
    }
    const int r = s / DF_FP, p = s % DF_FP;
    if (r < nrow && p < npos)
        mv_put(AT_I(device const df_job *, (u64)b, slot0 + p), DF_FR * w + r, *AT_I(device const int *, (u64)pp, slot0 + p),
               nh == 2 ? silu1(v[0]) * v[1] : v[0]);
}

/* ---- Hyper-Connection ---- */

static inline void rms_body(int t, device const df_dev *g, device const float *wn, device u8 *xq, int n, int W) {
    int w = t >> 5, s = t & 31, E = g->E, st = w / W, part = w % W;
    if (st >= g->hc) return;
    device const float *r = CF(g->res) + st * E + s;
    float acc = 0.0f;
    int m = (E - s + 31) / 32;
    FOLD8(acc, m, r[32 * k], r[32 * k]);
    float rr = inv_sqrt_rne(precise::divide(wsum(acc, s), (float)E) + g->eps);
    device float *xn = MF(g->xn) + st * E + s;
    wn += st * E + s;
    for (int k = part; k < m; k += W) {
        const float v = (r[32 * k] * rr) * wn[32 * k];
        xn[32 * k] = v;
        if (xq) act32_run(v, xq, n, st * (E / 32) + k, s);
    }
}

kernel void k_rms(constant u64 &g [[buffer(0)]], constant u64 &wn [[buffer(1)]], constant u64 &xq [[buffer(2)]],
                  constant int &n [[buffer(3)]], constant int &W [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    rms_body((int)gid, reinterpret_cast<device const df_dev *>(g), CF(wn), xq ? MU8(xq) : nullptr, n, W);
}
kernel void k_rms_b(constant u64 &g [[buffer(0)]], constant u64 &wn [[buffer(1)]], constant u64 &xq [[buffer(2)]],
                    constant int &n [[buffer(3)]], constant int &W [[buffer(4)]],
                    constant int &per [[buffer(5)]], constant int &nslot [[buffer(6)]], constant u64 &slab [[buffer(7)]],
                    uint gid [[thread_position_in_grid]]) {
    (void)xq; (void)n;
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    rms_body(t, AT(device const df_dev *, g), CF(wn), nullptr, 0, W);
}

static inline void res_add(device const df_dev *g, int i, float v) {
    device float *r = MF(g->res) + i;
    device const float *wgt = CF(g->injw);
    for (int st = 0; st < g->hc; st++) r[st * g->E] = r[st * g->E] + v * wgt[st];
}

static inline void up_mix_body(int t, device const df_dev *g, device const df_job *b, int T, device u8 *xq, threadgroup float *sb) {
    int i = t >> 5, s = t & 31, E = g->E;
    if (i >= E) return;
    float acc = 0.0f;
    const int ty = TYPE_OF(b, T), nt = b->n_in / 32, hc = g->hc;
    if (T >= 0 || (CODED(ty) && nt <= 16)) {
        const int L = GRP_L(nt), G = 32 / L;
        for (int st0 = 0; st0 < hc; st0 += G) {
            const int st = st0 + (s >> (L == 8 ? 3 : 4));
            const u64 row = (u64)(st < hc ? st : 0) * (u64)E + (u64)i;
            float tv = 0.0f;
            if (st < hc) tv = row_lane(b, b->w, row, 0, ty, s & (L - 1));
            tv = CF(b->aux)[row] * sigmoid1(grp_sum(tv, L, s));
            WALL(tt, tv);
            for (int q = 0; q < G && st0 + q < hc; q++) {
                const float x = WAT(tt, tv, q * L);
                acc = st0 + q == 0 ? x : acc + x;
            }
        }
    } else for (int st = 0; st < hc; st++) {
        u64 row = (u64)st * (u64)E + (u64)i;
        float v = ROW_DOT(b, b->w, row, 0, ty);
        float tv = CF(b->aux)[row] * sigmoid1(v);
        acc = st == 0 ? tv : acc + tv;
    }
    const float v = acc * g->inv_hc;
    if (s == 0) {
        MF(g->cur)[i] = v;
        if (i < g->hc) MF(g->injw)[i] = sigmoid1(CF(g->inj)[i]) * 2.0f;
    }
    if (xq) block_code(v, xq, E, i, s, sb);
}

#define DEF_K_UP(name, T) \
kernel void name(constant u64 &g [[buffer(0)]], constant u64 &b [[buffer(1)]], constant u64 &xq [[buffer(2)]], \
                 uint gid [[thread_position_in_grid]]) { \
    threadgroup float sb[32]; \
    up_mix_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_job *>(b), T, xq ? MU8(xq) : nullptr, sb); \
} \
kernel void name##_b(constant u64 &g [[buffer(0)]], constant u64 &b [[buffer(1)]], constant u64 &xq [[buffer(2)]], \
                     constant int &per [[buffer(3)]], constant int &nslot [[buffer(4)]], constant u64 &slab [[buffer(5)]], \
                     uint gid [[thread_position_in_grid]]) { \
    (void)xq; \
    int t = (int)gid, sbi = t / per; if (sbi >= nslot) return; t -= sbi * per; const u64 so = (u64)sbi * slab; \
    up_mix_body(t, AT(device const df_dev *, g), AT(device const df_job *, b), T, nullptr, nullptr); \
}

DEF_K_UP(k_up_mix, -1)
DEF_K_UP(k_up_mix_q6, 14)

static inline void out_res_body(int t, device const df_dev *g, device const df_job *b, int T) {
    int i = t >> 5, s = t & 31;
    if (i >= g->E) return;
    float v = ROW_DOT(b, b->w, (u64)i, 0, TYPE_OF(b, T));
    if (s == 0) res_add(g, i, v);
}

#define DEF_K_OUT_RES(name, T) \
kernel void name(constant u64 &g [[buffer(0)]], constant u64 &b [[buffer(1)]], uint gid [[thread_position_in_grid]]) { \
    out_res_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_job *>(b), T); \
} \
kernel void name##_b(constant u64 &g [[buffer(0)]], constant u64 &b [[buffer(1)]], \
                     constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]], \
                     uint gid [[thread_position_in_grid]]) { \
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab; \
    out_res_body(t, AT(device const df_dev *, g), AT(device const df_job *, b), T); \
}

DEF_K_OUT_RES(k_out_res, -1)
DEF_K_OUT_RES(k_out_res_q8, 8)

/* A step's output product into the residual, two rows a simdgroup (lane_rows; each row as out_res_body). */
static inline void out_res_body2(int t, device const df_dev *g, device const df_job *b, int T) {
    const int i = 2 * (t >> 5), s = t & 31, ty = TYPE_OF(b, T);
    if (i >= g->E) return;
    if (i + 1 >= g->E || b->pick || !CODED(ty) || ty == 23) {
        out_res_body(32 * i + s, g, b, T);
        out_res_body(32 * (i + 1) + s, g, b, T);
        return;
    }
    float acc[4];
    device const u8 *r = CU8(b->w) + (u64)i * (u64)b->rb;
    lane_rows<2, false>(ty, r, r, (u64)b->rb, (int)b->pl, CU8(b->xq), b->n_in, s, acc);
    const float v0 = wsum(acc[0], s), v1 = wsum(acc[1], s);
    if (s == 0) { res_add(g, i, v0); res_add(g, i + 1, v1); }
}
kernel void k_out_res2_q8(constant u64 &g [[buffer(0)]], constant u64 &b [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    out_res_body2((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_job *>(b), 8);
}

static inline void finite_body(int i, device const df_dev *g) {
    if (i >= g->hc * g->E) return;
    float v = CF(g->res)[i];
    if (!(v - v == 0.0f)) MI(g->flag)[0] = 1;
}
kernel void k_finite(constant u64 &g [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    finite_body((int)gid, reinterpret_cast<device const df_dev *>(g));
}
kernel void k_finite_b(constant u64 &g [[buffer(0)]], constant int &per [[buffer(1)]], constant int &nslot [[buffer(2)]], constant u64 &slab [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    finite_body(t, AT(device const df_dev *, g));
}

/* ---- Linear Layer (Gated DeltaNet) ---- */

static inline void gdn_conv_body(int t, device const df_dev *g, device const df_dlayer *l) {
    int v = t >> 5, s = t & 31, S = g->S, dc = g->dc;
    if (v >= 2 * g->nk + g->nvh) return;
    int cd = (2 * g->nk + g->nvh) * S, isqk = v < 2 * g->nk;
    device const float *x = CF(g->a), *wc = CF(l->ssm_conv);
    device float *hist = MF(l->cs), *out = MF(g->c);
    float rr = 0.0f, sq = 0.0f;
    float hv[8][3], wv[8][3], wl[8], xv[8], cv[8];
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < S) {
        int ch = v * S + s + 32 * q;
        UNROLL_ALL for (int i = 0; i < 3; i++) if (i < dc - 1) {
            hv[q][i] = hist[(u64)i * cd + ch];
            wv[q][i] = wc[i + dc * ch];
        }
        wl[q] = wc[dc - 1 + dc * ch]; xv[q] = x[ch];
    }
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < S) {
        float acc = 0.0f;
        UNROLL_ALL for (int i = 0; i < 3; i++) if (i < dc - 1) acc = FMA(hv[q][i], wv[q][i], acc);
        acc = FMA(xv[q], wl[q], acc);
        cv[q] = silu1(acc);
        sq = FMA(cv[q], cv[q], sq);
    }
    if (isqk) rr = inv_sqrt_rne(precise::divide(wsum(sq, s), (float)S) + g->epsn);
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < S) {
        int ch = v * S + s + 32 * q;
        out[ch] = isqk ? (cv[q] * rr) * g->isn : cv[q];
        UNROLL_ALL for (int i = 0; i < 2; i++) if (i + 2 < dc) hist[(u64)i * cd + ch] = hv[q][i + 1];
        if (dc > 1) hist[(u64)(dc - 2) * cd + ch] = xv[q];
    }
}

kernel void k_gdn_conv(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    gdn_conv_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_dlayer *>(l));
}

kernel void k_gdn_conv_b(constant u64 &g_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]],
                         constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    device const df_dev *d = AT(device const df_dev *, g_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    if (d->S == 128 && d->dc == 4 && !(l->ssm_conv & 15)) {
        const int v = t >> 5, s = t & 31, n = 2 * d->nk + d->nvh;
        if (v >= n) return;
        const int ch = v * 128 + s;
        device const float *x[4];
        UNROLL_ALL for (int i = 0; i < 4; i++) {
            const int p = sb + i - 3;
            x[i] = (p < 0 ? CF(l->cs) + (p + 3) * 128 * n : CF(g->a + (u64)p * slab)) + ch;
        }
        device const float4 *wc = reinterpret_cast<device const float4 *>(l->ssm_conv) + ch;
        float z[4], sq = 0.0f;
        UNROLL_ALL for (int q = 0; q < 4; q++) {
            const float4 w = wc[32 * q];
            float a = 0.0f;
            a = FMA(x[0][32 * q], w.x, a);
            a = FMA(x[1][32 * q], w.y, a);
            a = FMA(x[2][32 * q], w.z, a);
            a = FMA(x[3][32 * q], w.w, a);
            z[q] = silu1(a);
            sq = FMA(z[q], z[q], sq);
        }
        const int qk = v < 2 * d->nk;
        const float rr = qk ? inv_sqrt_rne(precise::divide(wsum(sq, s), 128.0f) + d->epsn) : 0.0f;
        UNROLL_ALL for (int q = 0; q < 4; q++)
            MF(d->c)[ch + 32 * q] = qk ? (z[q] * rr) * d->isn : z[q];
        return;
    }
    const int v = t >> 5, s = t & 31, S = d->S, dc = d->dc;
    const int n = 2 * d->nk + d->nvh;
    if (v >= n) return;
    device const float *wc = CF(l->ssm_conv);
    float sq = 0.0f;
    LOOP1 for (int i = s; i < S; i += 32) {
        const int ch = v * S + i;
        float a = 0.0f;
        LOOP1 for (int j = 0; j < dc; j++) {
            const int p = sb + j - (dc - 1);
            device const float *x = p < 0 ? CF(l->cs) + (p + dc - 1) * S * n : CF(g->a + (u64)p * slab);
            a = FMA(x[ch], wc[j + dc * ch], a);
        }
        const float z = silu1(a);
        MF(d->c)[ch] = z;
        sq = FMA(z, z, sq);
    }
    if (v < 2 * d->nk) {
        const float rr = inv_sqrt_rne(precise::divide(wsum(sq, s), (float)S) + d->epsn);
        LOOP1 for (int i = s; i < S; i += 32) {
            const int ch = v * S + i;
            MF(d->c)[ch] = (MF(d->c)[ch] * rr) * d->isn;
        }
    }
}

/* Snapshots of the recurrent state (MTP verify passes, df_metal.m): with sd not 0, the state after
   position b of a pass, b < nslot - 1, also goes to its live address + sd + b * ss bytes. As df_fwd.cu. */
#define SNAP(p, b) MF((u64)(p) + sd + (u64)(b) * ss)

/* Thread per channel, after k_gdn_conv_b: the history takes the inputs of the launch's last
   positions (g is its first). A thread reads its channel's columns, then writes them; the
   snapshots first, since they read history columns the last write replaces. */
kernel void k_gdn_hist_b(constant u64 &g_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]],
                         constant int &nslot [[buffer(2)]], constant u64 &slab [[buffer(3)]],
                         constant u64 &sd [[buffer(4)]], constant u64 &ss [[buffer(5)]],
                         uint gid [[thread_position_in_grid]]) {
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    int ch = (int)gid, dc = g->dc, cd = (2 * g->nk + g->nvh) * g->S;
    if (ch >= cd) return;
    device float *hist = MF(l->cs);
    float v[3];
    if (sd) LOOP1 for (int b = 0; b + 1 < nslot; b++)
        UNROLL_ALL for (int i = 0; i < 3; i++) if (i < dc - 1) {
            int q = b + 1 - (dc - 1) + i;
            SNAP(l->cs, b)[(u64)i * cd + ch] = q < 0 ? hist[(u64)(i + b + 1) * cd + ch] : CF(g->a + (u64)q * slab)[ch];
        }
    UNROLL_ALL for (int i = 0; i < 3; i++) if (i < dc - 1) {
        int q = nslot - (dc - 1) + i;
        v[i] = q < 0 ? hist[(u64)(i + nslot) * cd + ch] : CF(g->a + (u64)q * slab)[ch];
    }
    UNROLL_ALL for (int i = 0; i < 3; i++) if (i < dc - 1) hist[(u64)i * cd + ch] = v[i];
}

kernel void k_gdn_ab(constant u64 &g_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    int t = (int)gid, w = t >> 5, s = t & 31, S = g->S, h = w / S, j = w % S;
    if (h >= g->nvh) return;
    int kd = S * g->nk;
    device const float *conv = CF(g->c), *qh = conv + (h % g->nk) * S, *kh = conv + kd + (h % g->nk) * S, *vh = conv + 2 * kd + h * S;
    device float *row = MF(l->st) + ((u64)h * S + j) * S;
    float eg = CF(g->eg)[h], acc = 0.0f;
    for (int i = s; i < S; i += 32) acc = FMA(row[i] * eg, kh[i], acc);
    float dj = (vh[j] - wsum(acc, s)) * CF(g->beta)[h];
    acc = 0.0f;
    for (int i = s; i < S; i += 32) acc = FMA(FMA(kh[i], dj, row[i] * eg), qh[i], acc);
    float o = wsum(acc, s);
    for (int i = s; i < S; i += 32) row[i] = FMA(kh[i], dj, row[i] * eg);
    if (s == 0) MF(g->b)[h * S + j] = o * g->isn;
}

static inline float gdn_row_sum(thread float *v, int s) {
    UNROLL_ALL for (int d = 4; d; d >>= 1) {
        UNROLL_ALL for (int r = 0; r < d; r++) {
            const float x = v[r], y = wget(v[r + d], s, s ^ (4 * d));
            v[r] = s & (4 * d) ? y + x : x + y;
        }
    }
    float x = v[0];
    UNROLL_ALL for (int d = 2; d; d >>= 1) {
        const float y = wget(x, s, s ^ d);
        x = s & d ? y + x : x + y;
    }
    return x;
}

struct gdn_input { float k[4], q[4], v, e, beta; };
static inline gdn_input gdn_read(device const df_dev *g, int h, int j, int s, int b, u64 slab) {
    const int kd = 128 * g->nk, ko = 128 * (h % g->nk);
    const u64 so = (u64)b * slab;
    device const float *c = CF(g->c + so);
    gdn_input in;
    UNROLL_ALL for (int q = 0; q < 4; q++) {
        in.k[q] = c[kd + ko + s + 32 * q];
        in.q[q] = c[ko + s + 32 * q];
    }
    in.v = c[2 * kd + 128 * h + j];
    in.e = CF(g->eg + so)[h];
    in.beta = CF(g->beta + so)[h];
    return in;
}

#define GDN_IN(K, Q, V, EG, BE, b_) do { \
    const u64 so_ = (u64)(b_) * slab; \
    device const float *conv_ = CF(g->c + so_); \
    UNROLL_ALL for (int q = 0; q < DF_GQ; q++) if (s + 32 * q < S) { K[q] = conv_[kd + ko + s + 32 * q]; Q[q] = conv_[ko + s + 32 * q]; } \
    V = conv_[2 * kd + h * S + js]; EG = CF(g->eg + so_)[h]; BE = CF(g->beta + so_)[h]; \
} while (0)

kernel void k_gdn_ab_b(constant u64 &g_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]],
                       constant int &nslot [[buffer(2)]], constant u64 &slab [[buffer(3)]],
                       constant u64 &sd [[buffer(4)]], constant u64 &ss [[buffer(5)]],
                       uint gid [[thread_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float sm_all[8 * 1024];
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    const int t = (int)gid, w = t >> 5, s = t & 31, S = g->S, nw = (S + DF_GR - 1) / DF_GR, h = w / nw, j0 = DF_GR * (w % nw);
    if (h >= g->nvh) return;
    if (S == 128 && nslot > 0) {
        const int row = s >> 2, j = j0 + row;
        device float *st = MF(l->st) + ((u64)h * 128 + j0) * 128 + s;
        float a[8][4];
        UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int q = 0; q < 4; q++)
            a[r][q] = st[128 * (row ^ r) + 32 * q];
        gdn_input in = gdn_read(g, h, j, s, 0, slab);
        LOOP1 for (int b = 0; b < nslot; b++) {
            const gdn_input now = in;
            if (b + 1 < nslot) in = gdn_read(g, h, j, s, b + 1, slab);
            float key[8] = {}, out[8] = {};
            UNROLL_ALL for (int q = 0; q < 4; q++) UNROLL_ALL for (int r = 0; r < 8; r++) {
                a[r][q] *= now.e;
                key[r] = FMA(a[r][q], now.k[q], key[r]);
            }
            const float dj = (now.v - gdn_row_sum(key, s)) * now.beta;
            WALL(deltas, dj);
            UNROLL_ALL for (int r = 0; r < 8; r++) {
                const float delta = WAT(deltas, dj, s ^ (4 * r));
                UNROLL_ALL for (int q = 0; q < 4; q++) {
                    a[r][q] = FMA(now.k[q], delta, a[r][q]);
                    out[r] = FMA(a[r][q], now.q[q], out[r]);
                }
            }
            const float y = gdn_row_sum(out, s);
            if (!(s & 3)) MF(g->b + (u64)b * slab)[128 * h + j] = y * g->isn;
            if (sd && b + 1 < nslot) {
                device float *sn = SNAP(l->st, b) + ((u64)h * 128 + j0) * 128 + s;
                UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int q = 0; q < 4; q++)
                    sn[128 * (row ^ r) + 32 * q] = a[r][q];
            }
        }
        UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int q = 0; q < 4; q++)
            st[128 * (row ^ r) + 32 * q] = a[r][q];
        return;
    }
    threadgroup float *sm = sm_all + 1024 * (lid >> 5);
    const int kd = S * g->nk, ko = (h % g->nk) * S, js = j0 + s < S ? j0 + s : S - 1;
    device float *st = MF(l->st) + (u64)h * S * S;
    float rv[DF_GR][DF_GQ], kn[DF_GQ], qn[DF_GQ], vn, en, bn;
    UNROLL_ALL for (int q = 0; q < DF_GQ; q++) kn[q] = qn[q] = 0.0f;
    UNROLL_ALL for (int r = 0; r < DF_GR; r++) UNROLL_ALL for (int q = 0; q < DF_GQ; q++)
        rv[r][q] = j0 + r < S && s + 32 * q < S ? st[(u64)(j0 + r) * S + s + 32 * q] : 0.0f;
    GDN_IN(kn, qn, vn, en, bn, 0);
    LOOP1 for (int b = 0; b < nslot; b++) {
        float kq[DF_GQ], qv[DF_GQ], d[DF_GR][DF_GQ], acc[DF_GR], dj[DF_GR];
        const float vj = vn, eg = en, be = bn;
        UNROLL_ALL for (int q = 0; q < DF_GQ; q++) { kq[q] = kn[q]; qv[q] = qn[q]; }
        if (b + 1 < nslot) GDN_IN(kn, qn, vn, en, bn, b + 1);
        UNROLL_ALL for (int i = 0; i < DF_GR; i++) acc[i] = 0.0f;
        UNROLL_ALL for (int q = 0; q < DF_GQ; q++) if (s + 32 * q < S)
            UNROLL_ALL for (int r = 0; r < DF_GR; r++) { d[r][q] = rv[r][q] * eg; acc[r] = FMA(d[r][q], kq[q], acc[r]); }
        sm[s] = (vj - trees32(acc, DF_GR, s, sm)) * be;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL_ALL for (int r = 0; r < DF_GR; r++) dj[r] = sm[r];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL_ALL for (int i = 0; i < DF_GR; i++) acc[i] = 0.0f;
        UNROLL_ALL for (int q = 0; q < DF_GQ; q++) if (s + 32 * q < S)
            UNROLL_ALL for (int r = 0; r < DF_GR; r++) { rv[r][q] = FMA(kq[q], dj[r], d[r][q]); acc[r] = FMA(rv[r][q], qv[q], acc[r]); }
        const float o = trees32(acc, DF_GR, s, sm);
        if (s < DF_GR && j0 + s < S) MF(g->b + (u64)b * slab)[h * S + j0 + s] = o * g->isn;
        if (sd && b + 1 < nslot) {
            device float *sn = SNAP(l->st, b) + (u64)h * S * S;
            UNROLL_ALL for (int r = 0; r < DF_GR; r++) UNROLL_ALL for (int q = 0; q < DF_GQ; q++)
                if (j0 + r < S && s + 32 * q < S) sn[(u64)(j0 + r) * S + s + 32 * q] = rv[r][q];
        }
    }
    UNROLL_ALL for (int r = 0; r < DF_GR; r++) UNROLL_ALL for (int q = 0; q < DF_GQ; q++)
        if (j0 + r < S && s + 32 * q < S) st[(u64)(j0 + r) * S + s + 32 * q] = rv[r][q];
}

static inline void gdn_norm_body(int t, device const df_dev *g, device const df_dlayer *l, device u8 *xq) {
    const int w = t >> 5, s = t & 31, S = g->S, h = xq ? 32 * w / S : w;
    if (h >= g->nvh) return;
    device float *o = MF(g->b) + h * S;
    device const float *z = CF(g->a) + (2 * g->nk + g->nvh) * S + h * S, *nw = CF(l->ssm_norm);
    float acc = 0.0f;
    for (int i = s; i < S; i += 32) acc = FMA(o[i], o[i], acc);
    float rr = inv_sqrt_rne(precise::divide(wsum(acc, s), (float)S) + g->eps);
    if (xq) {
        const int i = 32 * w - h * S + s;
        const float v = ((o[i] * rr) * nw[i]) * sigmoid1(z[i]);
        act32_run(v, xq, g->nvh * S, w, s);
    } else {
        for (int i = s; i < S; i += 32) o[i] = ((o[i] * rr) * nw[i]) * sigmoid1(z[i]);
    }
}

kernel void k_gdn_norm_code(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]], constant u64 &xq [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    gdn_norm_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_dlayer *>(l), xq ? MU8(xq) : nullptr);
}
kernel void k_gdn_norm_code_b(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]], constant u64 &xq [[buffer(2)]],
                              constant int &per [[buffer(3)]], constant int &nslot [[buffer(4)]], constant u64 &slab [[buffer(5)]],
                              uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    gdn_norm_body(t, AT(device const df_dev *, g), reinterpret_cast<device const df_dlayer *>(l), xq ? AT(device u8 *, xq) : nullptr);
}

/* ---- Softmax ---- */
static inline void softmax_body(int t, device const float *x, device u32 *y, device const int *np, int nvec, int stride) {
    int w = t >> 5, s = t & 31, n = *np;
    if (w >= nvec) return;
    x += (u64)w * stride; y += (u64)w * stride;
    float m = bits_f32(0xFF800000u), acc = 0.0f;
    for (int k = s; k < n; k += 32) if (x[k] > m) m = x[k];
    m = wmax(m, s);
    for (int k = s; k < n; k += 32) acc = acc + exp1_norm(x[k] - m);
    float sum = wsum(acc, s);
    for (int k = s; k < n; k += 32) y[k] = div_exp_bits_rne(exp1_bits(x[k] - m), sum);
}

kernel void k_softmax(constant u64 &x [[buffer(0)]], constant u64 &y [[buffer(1)]], constant u64 &np [[buffer(2)]],
                      constant int &nvec [[buffer(3)]], constant int &stride [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    softmax_body((int)gid, CF(x), MU32(y), CI(np), nvec, stride);
}
kernel void k_softmax_b(constant u64 &x [[buffer(0)]], constant u64 &y [[buffer(1)]], constant u64 &np [[buffer(2)]],
                        constant int &nvec [[buffer(3)]], constant int &stride [[buffer(4)]],
                        constant int &per [[buffer(5)]], constant int &nslot [[buffer(6)]], constant u64 &slab [[buffer(7)]],
                        uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    softmax_body(t, AT(device const float *, x), AT(device u32 *, y), AT(device const int *, np), nvec, stride);
}

/* ---- FFN Router & Combine ---- */

static inline void route_body(int t, device const df_dev *g, device const float *x, device const int *np, int group) {
    const int first = (t >> 5) * group, s = t & 31, n = *np;
    if (first >= n) return;
    float m = bits_f32(0xFF800000u), acc = 0.0f, xl[8];
    u32 eb[8] = {}, mine_b = 0u;
    UNROLL_ALL for (int q = 0; q < 8; q++) { int k = s + 32 * q; xl[q] = k < n ? x[k] : m; }
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n && xl[q] > m) m = xl[q];
    m = wmax(m, s);
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n) {
        u32 b = exp1_bits(xl[q] - m);
        eb[q] = b;
        acc = acc + ((b & 0x7F800000u) ? bits_f32(b) : 0.0f);
    }
    float sum = wsum(acc, s);
    bool nonfin = !(sum > 0.0f);
    float ef[8] = {};
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n) {
        eb[q] = div_exp_bits_rne(eb[q], sum);
        ef[q] = bits_f32(eb[q]);
        if (q == first >> 5) mine_b = eb[q];
    }
    UNROLL_ALL for (int a = 0; a < group; a++) {
        const int i = first + a;
        if (i < n) {
            const u32 pi_b = f32_bits(wget(bits_f32(mine_b), s, i & 31));
            const float pi_f = bits_f32(pi_b);
            int cnt = 0;
            UNROLL_ALL for (int q = 0; q < 8; q++) {
                const int k = s + 32 * q;
                if (k < n) {
                    if (nonfin) cnt += ef[q] > pi_f || (ef[q] == pi_f && k < i);
                    else cnt += eb[q] > pi_b || (eb[q] == pi_b && k < i);
                }
            }
            const int rank = (int)wsum((float)cnt, s);
            if (s == 0 && rank < g->n_used) { MI(g->pick)[rank] = i; MU32(g->pw)[rank] = pi_b; }
        }
    }
}

kernel void k_route_group(constant u64 &g [[buffer(0)]], constant u64 &x [[buffer(1)]], constant u64 &np [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    route_body((int)gid, reinterpret_cast<device const df_dev *>(g), CF(x), CI(np), 1);
}

kernel void k_route_group_b(constant u64 &g_p [[buffer(0)]], constant u64 &x_p [[buffer(1)]], constant u64 &np_p [[buffer(2)]],
                            constant int &per [[buffer(3)]], constant int &nslot [[buffer(4)]], constant u64 &slab [[buffer(5)]],
                            uint gid [[thread_position_in_grid]]) {
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    if (g->n_used == 8 && g->n_expert >= 8) {
        const int p = (int)gid >> 5, s = (int)gid & 31;
        if (p >= nslot) return;
        const int n = *AT_I(device const int *, np_p, p);
        device const df_dev *d = AT_I(device const df_dev *, g_p, p);
        device const float *logits = AT_I(device const float *, x_p, p);
        float m = bits_f32(0xff800000u), acc = 0.0f, xl[8];
        u32 eb[8] = {};
        UNROLL_ALL for (int q = 0; q < 8; q++) {
            const int k = s + 32 * q;
            xl[q] = k < n ? logits[k] : m;
            if (k < n && xl[q] > m) m = xl[q];
        }
        m = wmax(m, s);
        UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n) {
            u32 b = exp1_bits(xl[q] - m);
            eb[q] = b;
            acc = acc + ((b & 0x7F800000u) ? bits_f32(b) : 0.0f);
        }
        const float sum = wsum(acc, s);
        if (!(sum > 0.0f)) {
            for (int j = s; j < per; j += 32) route_body(j, d, logits, AT_I(device const int *, np_p, p), 8);
            return;
        }
        int keys[8];
        UNROLL_ALL for (int q = 0; q < 8; q++) keys[q] = s + 32 * q < n ? (int)div_exp_bits_rne(eb[q], sum) : -1;
        LOOP1 for (int i = 0; i < 8; i++) {
            int win = -1;
            UNROLL_ALL for (int q = 0; q < 8; q++) if (keys[q] > win) win = keys[q];
            UNROLL_ALL for (int h = 16; h; h >>= 1) {
                const int o = (int)f32_bits(wget(bits_f32((u32)win), s, s ^ h));
                if (o > win) win = o;
            }
            int k = 256;
            UNROLL_ALL for (int q = 7; q >= 0; q--) if (keys[q] == win) k = s + 32 * q;
            UNROLL_ALL for (int h = 16; h; h >>= 1) {
                const int o = (int)f32_bits(wget(bits_f32((u32)k), s, s ^ h));
                if (o < k) k = o;
            }
            if (!s) {
                MI(d->pick)[i] = k;
                MU32(d->pw)[i] = (u32)win;
            }
            UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q == k) keys[q] = -1;
        }
        return;
    }
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    route_body(t, AT(device const df_dev *, g_p), AT(device const float *, x_p), AT(device const int *, np_p), 8);
}

#define PW(j) ((j) < U ? 0.0f + pw[j] : 0.0f)
#define PW16(j) (PW(j) + PW((j) + 16))
#define PW8(j) (PW16(j) + PW16((j) + 8))
#define PW4(j) (PW8(j) + PW8((j) + 4))
#define PW2(j) (PW4(j) + PW4((j) + 2))

static inline void ffn_out_body(int t, device const df_dev *g, device const df_job *jobs, int TE, int TS) {
    int i = t >> 5, s = t & 31, U = g->n_used;
    if (i >= g->E) return;
    device const float *pw = CF(g->pw);
    float ws = PW2(0) + PW2(1), acc = 0.0f;
    if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
#define FFN_ADD(a, y) do { \
        if ((a) == U) acc = acc + (y) * CF(g->sg)[0]; \
        else { \
            float w = precise::divide(pw[a], ws); \
            if (g->expert_scale != 0.0f && g->expert_scale != 1.0f) w = w * g->expert_scale; \
            acc = (a) == 0 ? (y) * w : acc + (y) * w; \
        } } while (0)
    const int nt = (jobs[0].n_in > jobs[U].n_in ? jobs[0].n_in : jobs[U].n_in) / 32;
    if (TE >= 0 || (CODED(TYPE_OF(jobs, TE)) && CODED(TYPE_OF(jobs + U, TS)) && nt <= 16)) {
        const int L = GRP_L(nt), G = 32 / L;
        for (int a0 = 0; a0 <= U; a0 += G) {
            const int a = a0 + (s >> (L == 8 ? 3 : 4));
            float y = 0.0f;
            if (a <= U) {
                device const df_job *b = jobs + a;
                u64 row = (u64)i;
                if (b->pick) row += (u64)CI(b->pick)[b->pick_i] * (u64)b->pick_rows;
                y = row_lane(b, b->w, row, 0, a == U ? TYPE_OF(b, TS) : TYPE_OF(b, TE), s & (L - 1));
            }
            y = grp_sum(y, L, s);
            WALL(yy, y);
            for (int q = 0; q < G && a0 + q <= U; q++) { const float x = WAT(yy, y, q * L); FFN_ADD(a0 + q, x); }
        }
    } else for (int a = 0; a <= U; a++) {
        device const df_job *b = jobs + a;
        u64 row = (u64)i;
        if (b->pick) row += (u64)CI(b->pick)[b->pick_i] * (u64)b->pick_rows;
        float y;
        if (TE == TS) y = ROW_DOT(b, b->w, row, 0, TYPE_OF(b, TE));
        else y = a == U ? ROW_DOT(b, b->w, row, 0, TYPE_OF(b, TS)) : ROW_DOT(b, b->w, row, 0, TYPE_OF(b, TE));
        FFN_ADD(a, y);
    }
    if (s == 0) res_add(g, i, acc);
}

#define DEF_K_FFN_OUT(name, TE, TS) \
kernel void name(constant u64 &g [[buffer(0)]], constant u64 &jobs [[buffer(1)]], uint gid [[thread_position_in_grid]]) { \
    ffn_out_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_job *>(jobs), TE, TS); \
} \
kernel void name##_b(constant u64 &g [[buffer(0)]], constant u64 &jobs [[buffer(1)]], \
                     constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]], \
                     uint gid [[thread_position_in_grid]]) { \
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab; \
    ffn_out_body(t, AT(device const df_dev *, g), AT(device const df_job *, jobs), TE, TS); \
}

DEF_K_FFN_OUT(k_ffn_out, -1, -1)
DEF_K_FFN_OUT(k_ffn_out_qk8, 12, 8)

/* A step's FFN output, two rows a simdgroup: on the grouped path (as ffn_out_body takes it) each lane's
   code stripe of a job serves both rows; each row sums, scales and adds its terms in ffn_out_body's order.
   Otherwise both rows go through ffn_out_body. */
#define FFN_ADDV(acc, a, y) do { \
        if ((a) == U) acc = acc + (y) * CF(g->sg)[0]; \
        else { \
            float w = precise::divide(pw[a], ws); \
            if (g->expert_scale != 0.0f && g->expert_scale != 1.0f) w = w * g->expert_scale; \
            acc = (a) == 0 ? (y) * w : acc + (y) * w; \
        } } while (0)
static inline void ffn_out_body2(int t, device const df_dev *g, device const df_job *jobs, int TE, int TS) {
    const int i = 2 * (t >> 5), s = t & 31, U = g->n_used;
    if (i >= g->E) return;
    const int nt = (jobs[0].n_in > jobs[U].n_in ? jobs[0].n_in : jobs[U].n_in) / 32;
    const int te = TYPE_OF(jobs, TE), ts = TYPE_OF(jobs + U, TS);
    if (i + 1 >= g->E || !(TE >= 0 || (CODED(te) && CODED(ts) && nt <= 16)) || te == 23 || ts == 23) {
        ffn_out_body(32 * i + s, g, jobs, TE, TS);
        ffn_out_body(32 * (i + 1) + s, g, jobs, TE, TS);
        return;
    }
    device const float *pw = CF(g->pw);
    float ws = PW2(0) + PW2(1), acc0 = 0.0f, acc1 = 0.0f;
    if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
    const int L = GRP_L(nt), G = 32 / L;
    for (int a0 = 0; a0 <= U; a0 += G) {
        const int a = a0 + (s >> (L == 8 ? 3 : 4));
        float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};   /* lane_rows<2, false> sets 2 RW entries */
        if (a <= U) {
            device const df_job *b = jobs + a;
            u64 row = (u64)i;
            if (b->pick) row += (u64)CI(b->pick)[b->pick_i] * (u64)b->pick_rows;
            device const u8 *r = CU8(b->w) + row * (u64)b->rb;
            lane_rows<2, false>(a == U ? ts : te, r, r, (u64)b->rb, (int)b->pl, CU8(b->xq), b->n_in, s & (L - 1), y);
        }
        const float y0 = grp_sum(y[0], L, s), y1 = grp_sum(y[1], L, s);
        for (int q = 0; q < G && a0 + q <= U; q++) {
            const float x0 = WAT(yy, y0, q * L), x1 = WAT(yy, y1, q * L);
            FFN_ADDV(acc0, a0 + q, x0); FFN_ADDV(acc1, a0 + q, x1);
        }
    }
    if (s == 0) { res_add(g, i, acc0); res_add(g, i + 1, acc1); }
}
#define DEF_K_FFN_OUT2(name, TE, TS) \
kernel void name(constant u64 &g [[buffer(0)]], constant u64 &jobs [[buffer(1)]], uint gid [[thread_position_in_grid]]) { \
    ffn_out_body2((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_job *>(jobs), TE, TS); \
}
DEF_K_FFN_OUT2(k_ffn_out2, -1, -1)
DEF_K_FFN_OUT2(k_ffn_out2_qk8, 12, 8)

/* ---- the attention cache's cell format (an experiment, DF_KV; not in LAW.md): df_fwd.cu says what each is.
   Integers only: codes and an exponent byte a run of 32, value = code * 2^e.
   The host puts "#define DF_KV n" in front of this source for --kv n. ---- */
#ifndef DF_KV
#define DF_KV 0
#endif
#if DF_KV == 0
typedef device const float *kvp;
#define KVK(l) CF((l)->kc)
#define KVV(l) CF((l)->vc)
#define KVI(l) CF((l)->ir)
#define KV4(p) (*reinterpret_cast<device const float4 *>(p))
#else
static inline float kv_pow(int e) { return bits_f32(e == -128 ? 0x7FC00000u : (u32)(127 + e) << 23); }
static inline float kv_w(device const u8 *c, device const i8 *ex, long i) {
#if DF_KV == 16
    return (float)(int)reinterpret_cast<device const short *>(c)[i] * kv_pow(ex[i >> 5]);
#else
    return (float)(int)(i8)c[i] * kv_pow(ex[i >> 5]);
#endif
}
struct kvp {
    device const u8 *c; device const i8 *ex; long e;
    kvp operator+(long n) const { kvp r = {c, ex, e + n}; return r; }
    float operator[](long i) const { return kv_w(c, ex, e + i); }
};
static inline kvp kv_at(dptr c, dptr ex) { kvp r = {reinterpret_cast<device const u8 *>(c), reinterpret_cast<device const i8 *>(ex), 0}; return r; }
#define KVK(l) kv_at((l)->kc, (l)->ks)
#define KVV(l) kv_at((l)->vc, (l)->vs)
#define KVI(l) kv_at((l)->ir, (l)->is)
static inline float4 kv_w4(kvp p) {
    const float d = kv_pow(p.ex[p.e >> 5]);
#if DF_KV == 16
    const uint2 u = *reinterpret_cast<device const uint2 *>(p.c + 2 * p.e);
    return float4((float)(int)(short)(ushort)(u.x & 0xFFFFu) * d, (float)(int)(short)(ushort)(u.x >> 16) * d,
                  (float)(int)(short)(ushort)(u.y & 0xFFFFu) * d, (float)(int)(short)(ushort)(u.y >> 16) * d);
#else
    const u32 u = *reinterpret_cast<device const u32 *>(p.c + p.e);
    return float4((float)(int)(i8)(u8)u * d, (float)(int)(i8)(u8)(u >> 8) * d, (float)(int)(i8)(u8)(u >> 16) * d, (float)(int)(i8)(u8)(u >> 24) * d);
#endif
}
#define KV4(p) kv_w4(p)
/* Element e0 + s of the run from element e0 (a multiple of 32), lane s holding v; every lane comes. */
static inline void kv_put(dptr c, dptr ex, u64 e0, float v, int s) {
    const float a = bits_f32(as_type<u32>(v) & 0x7FFFFFFFu);
    const float nbad = wsum(a - a == 0.0f ? 0.0f : 1.0f, s);
#if DF_KV == 3
    const float m = wsum(a, s) * 0x1p-5f;
#else
    const float m = wmax(a, s);
#endif
    int e = 0, q = 0;
    if (nbad > 0.0f) e = -128;
    else if (!(m < 0x1p-100f)) {
        const u32 mb = as_type<u32>(m);
        const int E = (int)(mb >> 23) - 127;
#if DF_KV == 3
        e = E + ((mb & 0x7FFFFFu) >= 0x400000u ? 1 : 0);
        if (e > 127) e = 127;
        const float h = bits_f32((u32)(126 + e) << 23);
        q = v > h ? 1 : v < -h ? -1 : 0;
#else
        const float lim = DF_KV == 16 ? 32767.0f : 127.0f;
        e = E - (DF_KV == 16 ? 14 : 6);
        float r = rne(v * bits_f32((u32)(127 - e) << 23));
        if (r > lim) r = lim;
        if (r < -lim) r = -lim;
        q = (int)r;
#endif
    }
#if DF_KV == 16
    reinterpret_cast<device short *>(c)[e0 + s] = (short)q;
#else
    reinterpret_cast<device u8 *>(c)[e0 + s] = (u8)(i8)q;
#endif
    if (s == 0) reinterpret_cast<device i8 *>(ex)[e0 >> 5] = (i8)e;
}
#endif

/* ---- Sparse Attention (QSA) ---- */

static inline void norm_rope(device const float *x, device const float *nw, device float *y, int n, float eps, device const float *cs, int s) {
    float acc = 0.0f;
    for (int k = s; k < n; k += 32) acc = FMA(x[k], x[k], acc);
    float rr = inv_sqrt_rne(precise::divide(wsum(acc, s), (float)n) + eps);
    float x0 = (x[s] * rr) * nw[s], x1 = (x[s + 32] * rr) * nw[s + 32];
    for (int k = s + 64; k < n; k += 32) y[k] = (x[k] * rr) * nw[k];
    float c = cs[s], sn = cs[32 + s];
    y[s] = x0 * c - x1 * sn;
    y[s + 32] = x0 * sn + x1 * c;
}

static inline void qsa_norm_body(int t, device const df_dev *g, device const df_dlayer *l) {
    int w = t >> 5, s = t & 31, hd = g->head_dim, nkv = g->n_head_kv, id = g->idx_dim, p = DF_STEP(g)[DF_ST_POS];
    device const float *cs = CF(g->in) + g->E;
    if (w < nkv) {
#if DF_KV
        device float *kx = MF(g->kv) + w * hd;
        device const float *vx = CF(g->kv) + nkv * hd + w * hd;
        const u64 e0 = (u64)p * (u64)(nkv * hd) + w * hd;
        norm_rope(kx, CF(l->k_norm), kx, hd, g->eps, cs, s);
        for (int k = 0; k < hd; k += 32) { kv_put(l->kc, l->ks, e0 + k, kx[k + s], s); kv_put(l->vc, l->vs, e0 + k, vx[k + s], s); }
        if (w == 0) {   /* the indexer's raw key (the slot's kv after V) */
            device const float *ix = CF(g->kv) + 2 * nkv * hd;
            for (int k = 0; k < id; k += 32) kv_put(l->ir, l->is, (u64)p * (u64)id + k, ix[k + s], s);
        }
#else
        norm_rope(CF(g->kv) + w * hd, CF(l->k_norm), MF(l->kc) + (u64)p * (u64)(nkv * hd) + w * hd, hd, g->eps, cs, s);
#endif
    } else if (w < nkv + g->n_head) {
        int h = w - nkv;
        norm_rope(CF(g->qf) + h * 2 * hd, CF(l->q_norm), MF(g->qh) + h * hd, hd, g->eps, cs, s);
    } else if (w < nkv + g->n_head + g->idx_heads) {
        device float *q = MF(g->qi) + (w - nkv - g->n_head) * id;
        norm_rope(q, CF(l->idx_q_norm), q, id, g->eps, cs, s);
    }
}

static inline int use_value_copy(device const df_dev *g, int nslot) {
    if (DF_KV) return 0;    /* the copy moves binary32 cells */
    const u64 rows = (u64)DF_STEP(g)[DF_ST_POS] + nslot;
    return g->head_dim == 256 && g->n_head_kv == 2 && !(g->kpool & 1)
        && (u64)g->E * g->hc >= 8192 && ((rows + 31) >> 5) * 2 <= (u64)nslot;
}

static inline void copy_values(int tid, device const df_dev *g, device const df_dlayer *l, int per, int nslot, u64 slab) {
    if (!use_value_copy(g, nslot)) return;
    const int s = tid & 31, n = DF_STEP(g)[DF_ST_POS] + nslot;
    for (int j = tid >> 5; j < 2 * n; j += (per >> 5) * nslot) {
        const int cell = j >> 1, head = j & 1;
        const int plane = 2 * (cell >> 5) + head;
        device const float *src = CF(l->vc) + (u64)j * 256 + 8 * s;
        if (g->n_head == 16) {
            device float *tile = AT_I(device float *, g->xn, plane) + 256 * s + 4 * (cell & 31);
            *reinterpret_cast<device uint4 *>(tile) = *reinterpret_cast<device const uint4 *>(src);
            *reinterpret_cast<device uint4 *>(tile + 128) = *reinterpret_cast<device const uint4 *>(src + 4);
            continue;
        }
        device float *dst = AT_I(device float *, g->xn, plane) + 512 * (s >> 1) + 256 * (cell & 1)
                          + 128 * (s & 1) + 8 * ((cell >> 1) & 15);
        *reinterpret_cast<device uint4 *>(dst) = *reinterpret_cast<device const uint4 *>(src);
        *reinterpret_cast<device uint4 *>(dst + 4) = *reinterpret_cast<device const uint4 *>(src + 4);
    }
}

kernel void k_qsa_norm(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    qsa_norm_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_dlayer *>(l));
}
kernel void k_qsa_norm_b(constant u64 &g0_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]],
                         constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    int tid = (int)gid, t = tid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    device const df_dev *g0 = reinterpret_cast<device const df_dev *>(g0_p);
    device const df_dev *g = AT(device const df_dev *, g0_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    copy_values(tid, g0, l, per, nslot, slab);
    const int h = (t >> 5) - g->n_head_kv, s = t & 31;
    if (h >= 0 && h < g->n_head && g->n_head == 8 * g->n_head_kv) {
        const int hd = g->head_dim;
        norm_rope(CF(g->qf) + h * 2 * hd, CF(l->q_norm), MF(g->qh) + (h ^ (s >> 2)) * hd,
                  hd, g->eps, CF(g->in) + g->E, s);
        return;
    }
    qsa_norm_body(t, g, l);
}

static inline float pool1(kvp r0, int d, int id, int kp, float ik) {
    float acc = r0[d];
    for (int i = 1; i < kp; i++) acc = acc + r0[(u64)i * id + d];
    return acc * ik;
}

static inline void qsa_pool_body(int t, device const df_dev *g, device const df_dlayer *l) {
    int s = t & 31, id = g->idx_dim, kp = g->kpool, p = DF_STEP(g)[DF_ST_POS];
    if (t >= 32 || (p + 1) % kp) return;
    const kvp r0 = KVI(l) + (u64)(p - kp + 1) * id;
    device const float *nw = CF(l->idx_k_norm), *cs = CF(g->in) + g->E + 64;
    device float *y = MF(l->ip) + (u64)(p / kp) * id;
    float acc = 0.0f;
    for (int d = s; d < id; d += 32) { float v = pool1(r0, d, id, kp, g->ik); acc = FMA(v, v, acc); }
    float rr = inv_sqrt_rne(precise::divide(wsum(acc, s), (float)id) + g->eps);
    float x0 = (pool1(r0, s, id, kp, g->ik) * rr) * nw[s], x1 = (pool1(r0, s + 32, id, kp, g->ik) * rr) * nw[s + 32];
    for (int d = s + 64; d < id; d += 32) y[d] = (pool1(r0, d, id, kp, g->ik) * rr) * nw[d];
    float c = cs[s], sn = cs[32 + s];
    y[s] = x0 * c - x1 * sn;
    y[s + 32] = x0 * sn + x1 * c;
}

kernel void k_qsa_pool(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    qsa_pool_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_dlayer *>(l));
}
kernel void k_qsa_pool_b(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]],
                         constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    qsa_pool_body(t, AT(device const df_dev *, g), reinterpret_cast<device const df_dlayer *>(l));
}

template<int N, int L, int Perm>
static inline float qsa_fold(thread float *v, int s) {
    UNROLL_ALL for (int d = N / 2; d; d >>= 1) {
        const int hi = s & (d * L);
        UNROLL_ALL for (int j = 0; j < d; j++) {
            const float x = v[j], y = v[j + d];
            const float send = d >= Perm ? y : (hi ? x : y);
            const float z = SHFL(send, d * L);
            v[j] = hi ? z + (d >= Perm ? x : y) : x + z;
        }
    }
    return v[0];
}

static inline void qsa_dot_body(int t, device const df_dev *g, device const df_dlayer *l) {
    int nv = DF_STEP(g)[DF_ST_NV];
    if (DF_STEP(g)[DF_ST_IDENT]) return;
    int w = t >> 5, s = t & 31, id = g->idx_dim, h = w / nv, j = w % nv;
    if (h >= g->idx_heads) return;
    device const float *k = CF(l->ip) + (u64)j * id, *q = CF(g->qi) + h * id;
    float acc = 0.0f;
    for (int i = s; i < id; i += 32) acc = FMA(k[i], q[i], acc);
    float v = wsum(acc, s);
    if (s == 0) MF(g->sd)[(u64)h * g->n_pool + j] = v;
}

kernel void k_qsa_dot(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    qsa_dot_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_dlayer *>(l));
}
kernel void k_qsa_dot_b(constant u64 &g0_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]],
                        constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    int tid = (int)gid;
    if (tid < 0) return;
    device const df_dev *g0 = reinterpret_cast<device const df_dev *>(g0_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    if (g0->idx_dim != 128 || g0->idx_heads != 4) {
        int t = tid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
        qsa_dot_body(t, AT(device const df_dev *, g0_p), l);
        return;
    }
    const int t = tid, s = t & 31, wave = t >> 5;
    const int count = ((per >> 7) + 7) >> 3;
    if (wave >= count * nslot) return;
    const int sb = wave / count, j0 = 8 * (wave % count);
    device const df_dev *g = AT_I(device const df_dev *, g0_p, sb);
    const int nv = DF_STEP(g)[DF_ST_NV];
    if (DF_STEP(g)[DF_ST_IDENT] || j0 >= nv) return;
    float x[4][4], acc[32] = {};
    UNROLL_ALL for (int r = 0; r < 4; r++) UNROLL_ALL for (int j = 0; j < 4; j++)
        x[r][j] = CF(g->qi)[128 * (r ^ (s >> 3)) + 32 * j + s];
    UNROLL_ALL for (int i = 0; i < 8; i++) {
        const int k = j0 + i < nv ? j0 + i : nv - 1;
        UNROLL_ALL for (int j = 0; j < 4; j++) {
            const float v = CF(l->ip)[(u64)k * 128 + 32 * j + s];
            UNROLL_ALL for (int r = 0; r < 4; r++) acc[8 * r + i] = FMA(v, x[r][j], acc[8 * r + i]);
        }
    }
    const float y = qsa_fold<32, 1, 8>(acc, s);
    const int k = j0 + (s & 7);
    if (k < nv) MF(g->sd)[(u64)(s >> 3) * g->n_pool + k] = y;
}

static inline void qsa_score_body(int j, device const df_dev *g) {
    if (DF_STEP(g)[DF_ST_IDENT] || j >= DF_STEP(g)[DF_ST_NV]) return;
    float sc = 0.0f;
    int bad = 0;
    for (int h = 0; h < g->idx_heads; h++) {
        float dq = CF(g->sd)[(u64)h * g->n_pool + j];
        bad |= !(dq - dq == 0.0f);
        sc = FMA(gt_nn(dq, 0.0f) ? dq : 0.0f, g->idx_w, sc);
    }
    bad |= !(sc - sc == 0.0f);
    MF(g->score)[j] = sc;
    if (bad) MI(g->flag)[0] = 1;
}
kernel void k_qsa_score(constant u64 &g [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    qsa_score_body((int)gid, reinterpret_cast<device const df_dev *>(g));
}
kernel void k_qsa_score_b(constant u64 &g [[buffer(0)]], constant int &per [[buffer(1)]], constant int &nslot [[buffer(2)]], constant u64 &slab [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    qsa_score_body(t, AT(device const df_dev *, g));
}

static inline void qsa_rank_body(int t, device const df_dev *g) {
    int nv = DF_STEP(g)[DF_ST_NV], j = t >> 5, s = t & 31, cnt = 0;
    if (DF_STEP(g)[DF_ST_IDENT] || j >= nv) return;
    device const float *sc = CF(g->score);
    float mine = sc[j];
    for (int i = s; i < nv; i += 32) cnt += sc[i] > mine || (sc[i] == mine && i < j);
    int rank = (int)wsum((float)cnt, s);
    if (s == 0) MI(g->sel)[j] = rank < (g->max_sel - g->kpool) / g->kpool;
}
kernel void k_qsa_rank(constant u64 &g [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    qsa_rank_body((int)gid, reinterpret_cast<device const df_dev *>(g));
}
kernel void k_qsa_rank_b(constant u64 &g [[buffer(0)]], constant int &per [[buffer(1)]], constant int &nslot [[buffer(2)]], constant u64 &slab [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    qsa_rank_body(t, AT(device const df_dev *, g));
}

static inline void qsa_cells_body(int t, device const df_dev *g) {
    int nv = DF_STEP(g)[DF_ST_NV], j = t >> 5, s = t & 31, kp = g->kpool, p = DF_STEP(g)[DF_ST_POS], cnt = 0;
    if (DF_STEP(g)[DF_ST_IDENT] || j >= nv) return;
    device const int *sel = CI(g->sel);
    device int *cells = MI(g->cells);
    int n_tail = (p + 1) % kp;
    if (j == 0 && s < n_tail) cells[(g->max_sel - kp) / kp * kp + s] = p - (n_tail - 1) + s;
    if (!sel[j]) return;
    for (int i = s; i < j; i += 32) cnt += sel[i];
    int place = (int)wsum((float)cnt, s);
    if (s < kp) cells[place * kp + s] = j * kp + s;
}
kernel void k_qsa_cells(constant u64 &g [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    qsa_cells_body((int)gid, reinterpret_cast<device const df_dev *>(g));
}
kernel void k_qsa_cells_b(constant u64 &g0_p [[buffer(0)]], constant int &per [[buffer(1)]], constant int &nslot [[buffer(2)]], constant u64 &slab [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    const int t = (int)gid, s = t & 31, wave = (int)((u32)t >> 5);
    const int count = ((per >> 5) + 31) >> 5;
    if (wave >= count * nslot) return;
    const int sb = wave / count, j0 = 32 * (wave % count);
    device const df_dev *g = AT_I(device const df_dev *, g0_p, sb);
    const int nv = DF_STEP(g)[DF_ST_NV], kp = g->kpool;
    if (DF_STEP(g)[DF_ST_IDENT] || j0 >= nv) return;
    device const int *sel = CI(g->sel);
    device int *cells = MI(g->cells);
    const int p = DF_STEP(g)[DF_ST_POS], tail = (p + 1) % kp;
    if (!j0 && s < tail) cells[(g->max_sel - kp) / kp * kp + s] = p + 1 - tail + s;
    int cnt = 0;
    for (int i = s; i < j0; i += 32) cnt += sel[i];
    UNROLL_ALL for (int d = 16; d; d >>= 1)
        cnt += (int)f32_bits(wget(bits_f32((u32)cnt), s, s ^ d));
    const int j = j0 + s;
    const int keep = j < nv ? sel[j] : 0;
    float prefix = (float)keep;
    UNROLL_ALL for (int d = 1; d < 32; d *= 2) {
        const float earlier = wget(prefix, s, (s - d) & 31);
        if (s >= d) prefix += earlier;
    }
    if (keep) {
        const int place = cnt + (int)prefix - 1;
        for (int i = 0; i < kp; i++) cells[place * kp + i] = j * kp + i;
    }
}

static inline void qsa_logit1_body(int t, device const df_dev *g, device const df_dlayer *l) {
    int n_keep = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    int w = t >> 5, s = t & 31, hd = g->head_dim, h = w / n_keep, a = w % n_keep;
    if (h >= g->n_head) return;
    int cell = ident ? a : CI(g->cells)[a], gk = h / (g->n_head / g->n_head_kv);
    const kvp k = KVK(l) + (u64)cell * (u64)(g->n_head_kv * hd) + gk * hd;
    device const float *q = CF(g->qh) + h * hd;
    float acc = 0.0f;
    for (int i = s; i < hd; i += 32) acc = FMA(k[i], q[i], acc);
    float v = wsum(acc, s);
    if (s == 0) MF(g->lg)[(u64)h * g->max_sel + a] = v * g->kq_scale;
}

static inline void qsa_logits(device const df_dev *g, device const df_dlayer *l, int nk, int R, int hd, int gk,
                              int n, int ident, int a0, int s) {
    const u64 step = (u64)nk * hd;
    const kvp kc = KVK(l) + gk * hd + s;
    device const float *qh = CF(g->qh) + gk * R * hd + s;
    device const int *cells = CI(g->cells);
    float q[8][8];
    UNROLL_ALL for (int r = 0; r < 8; r++) {
        const int u = R == 8 ? r : r ^ (s >> 2);
        UNROLL_ALL for (int j = 0; j < 8; j++)
            q[r][j] = u < R && 32 * j < hd ? qh[u * hd + 32 * j] : 0.0f;
    }
    LOOP1 for (int a = a0; a < a0 + 32 && a < n; a += 4) {
        float acc[32] = {};
        UNROLL_ALL for (int c = 0; c < 4; c++) {
            const int ac = a + c < n ? a + c : n - 1;
            const kvp k = kc + (u64)(ident ? ac : cells[ac]) * step;
            UNROLL_ALL for (int j = 0; j < 8; j++) if (32 * j < hd) {
                const float x = k[32 * j];
                UNROLL_ALL for (int r = 0; r < 8; r++)
                    acc[4 * r + c] = FMA(x, q[r][j], acc[4 * r + c]);
            }
        }
        const float v = qsa_fold<32, 1, 4>(acc, s);
        const int c = s & 3, r = s >> 2;
        if (r < R && a + c < n) MF(g->lg)[(u64)(gk * R + r) * g->max_sel + a + c] = v * g->kq_scale;
    }
}

kernel void k_qsa_logit(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    qsa_logit1_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_dlayer *>(l));
}
kernel void k_qsa_logit_b(constant u64 &g0_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]],
                          constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
    const int t = (int)gid, s = t & 31, wave = t >> 5, count = per >> 5;
    if (wave >= count * nslot) return;
    const int first = (wave / count) & ~(8 - 1);
    const int m = nslot - first < 8 ? nslot - first : 8;
    const int rel = wave - first * count;
    const int sb = first + rel % m, w = rel / m;
    device const df_dev *g = AT_I(device const df_dev *, g0_p, sb);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    const int n = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int nk = g->n_head_kv, R = g->n_head / nk, hd = g->head_dim;
    const int a0 = 32 * (w / nk), gk = w % nk;
    if (a0 >= n) return;
    if (R == 8 && hd == 256) qsa_logits(g, l, nk, 8, 256, gk, n, ident, a0, s);
    else qsa_logits(g, l, nk, R, hd, gk, n, ident, a0, s);
}

kernel void k_qsa_val4(constant u64 &g_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    const int t = (int)gid, w = t >> 5, s = t & 31, hd = g->head_dim;
    const int h = (4 * w) / hd, d = (4 * w) % hd;
    if (h >= g->n_head) return;
    const int n_keep = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int gk = h / (g->n_head / g->n_head_kv);
    const u64 cell_sz = (u64)g->n_head_kv * hd;
    device const float *aw = CF(g->aw) + (u64)h * g->max_sel;
    const kvp vc = KVV(l) + gk * hd + d;
    device const int *cells = CI(g->cells);
    float acc[4] = {};
    #pragma unroll 4
    for (int a = s; a < n_keep; a += 32) {
        const float4 v = KV4(vc + (u64)(ident ? a : cells[a]) * cell_sz);
        const float wt = aw[a];
        acc[0] = FMA(wt, v.x, acc[0]);
        acc[1] = FMA(wt, v.y, acc[1]);
        acc[2] = FMA(wt, v.z, acc[2]);
        acc[3] = FMA(wt, v.w, acc[3]);
    }
    UNROLL_ALL for (int j = 0; j < 4; j++) {
        const float o = wsum(acc[j], s);
        if (s == j) MF(g->att)[h * hd + d + j] = o * sigmoid1(CF(g->qf)[h * 2 * hd + hd + d + j]);
    }
}

static inline void qsa_value_pair(thread float x[2][16], const kvp vc, thread const float *aw) {
    float4 v[2];
    UNROLL_ALL for (int j = 0; j < 2; j++) v[j] = KV4(vc + 8 * j);
    UNROLL_ALL for (int r = 0; r < 4; r++) {
        const float weight = aw[r];
        UNROLL_ALL for (int j = 0; j < 8; j++) {
            const int i = r * 8 + j;
            const float vj = j < 4 ? v[0][j] : v[1][j - 4];
            x[i / 16][i % 16] = FMA(weight, vj, x[i / 16][i % 16]);
        }
    }
}

static inline void qsa_tile8(device const df_dev *g0, device const df_dev *g, int w, int s, u64 slab) {
    const int gk = w >> 5, dim = w & 31;
    const int n = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    device const int *cells = CI(g->cells);
    device const float *tile = AT_I(device const float *, g0->xn, gk) + 256 * dim;
    device const float *aw[8];
    UNROLL_ALL for (int r = 0; r < 8; r++) aw[r] = CF(g->aw) + (u64)(8 * gk + r) * g->max_sel;
    float acc[2][32] = {};
    LOOP1 for (int a = s; a < n; a += 32) {
        const int cell = ident ? a : cells[a];
        device const float *src = AT_I(device const float *, (u64)tile, 2 * (cell >> 5)) + 4 * (cell & 31);
        const float4 v0 = *reinterpret_cast<device const float4 *>(src);
        const float4 v1 = *reinterpret_cast<device const float4 *>(src + 128);
        UNROLL_ALL for (int r = 0; r < 8; r++) {
            const float wt = aw[r][a];
            UNROLL_ALL for (int j = 0; j < 8; j++) {
                const float vj = j < 4 ? v0[j] : v1[j - 4];
                acc[r >> 2][8 * (r & 3) + j] = FMA(wt, vj, acc[r >> 2][8 * (r & 3) + j]);
            }
        }
    }
    UNROLL_ALL for (int p = 0; p < 2; p++) {
        const float y = qsa_fold<32, 1, 32>(acc[p], s);
        const int h = 8 * gk + 4 * p + (s >> 3), d = 8 * dim + (s & 7);
        MF(g->att)[h * 256 + d] = y * sigmoid1(CF(g->qf)[h * 512 + 256 + d]);
    }
}

kernel void k_qsa_val4_b(constant u64 &g0_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]],
                         constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    device const df_dev *g0 = reinterpret_cast<device const df_dev *>(g0_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    const int t = (int)gid, s = t & 31, wave = t >> 5;
    const int count = per >> 6;
    if (wave >= count * nslot) return;
    const int sb = wave / count, w = wave % count;
    device const df_dev *g = AT_I(device const df_dev *, g0_p, sb);
    const int hd = g->head_dim, nk = g->n_head_kv, R = g->n_head / nk;
    if (g0->n_head == 16 && use_value_copy(g0, nslot)) {
        qsa_tile8(g0, g, w, s, slab);
        return;
    }
    const int nr = (R + 3) / 4, nd = hd / 16, gk = w / (nd * nr);
    const int r0 = 4 * (w % nr), d0 = 16 * ((w / nr) % nd) + 4 * (s % 2);
    const int n = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    device const int *cells = CI(g->cells);
    const u64 step = (u64)nk * hd;
    const kvp vc = KVV(l) + gk * hd + d0;
    device const float *aw[4];
    UNROLL_ALL for (int r = 0; r < 4; r++) {
        const int u = r ^ (s >> 4);
        const int h = gk * R + (r0 + u < R ? r0 + u : R - 1);
        aw[r] = CF(g->aw) + (u64)h * g->max_sel;
    }
    float acc[2][2][16] = {};
    const int aligned = !((g->aw | g->cells | (4ull * g->max_sel)) & 7);
    const int end = aligned ? n & ~31 : 0;
    const int stripe = s / 2;
    const int a0 = 2 * stripe;

    if (use_value_copy(g0, nslot)) {
        device const float *tile = AT_I(device const float *, g0->xn, gk) + 512 * (d0 >> 4) + (d0 & 15);
        LOOP1 for (int b = 0; b < end; b += 32) {
            const int a = b + a0;
            const int cell = ident ? a : cells[a];
            device const float *src = AT_I(device const float *, (u64)tile, 2 * (cell >> 5)) + 8 * ((cell >> 1) & 15);
            float4 v[2][2];
            UNROLL_ALL for (int p = 0; p < 2; p++) UNROLL_ALL for (int j = 0; j < 2; j++)
                v[p][j] = *reinterpret_cast<device const float4 *>(src + 256 * p + 128 * j);
            UNROLL_ALL for (int r = 0; r < 4; r++) {
                const u64 wpair = *reinterpret_cast<device const u64 *>(aw[r] + a);
                UNROLL_ALL for (int p = 0; p < 2; p++) {
                    const float wt = bits_f32((u32)(wpair >> (32 * p)));
                    UNROLL_ALL for (int j = 0; j < 8; j++) {
                        const int i = 8 * r + j;
                        const float vj = j < 4 ? v[p][0][j] : v[p][1][j - 4];
                        acc[p][i / 16][i % 16] = FMA(wt, vj, acc[p][i / 16][i % 16]);
                    }
                }
            }
        }
    } else {
        LOOP1 for (int b = 0; b < end; b += 32) {
            const int a = b + a0;
            int2 cell = int2(0, 0);
            if (!ident) cell = *reinterpret_cast<device const int2 *>(cells + a);
            float weight[4][2];
            UNROLL_ALL for (int r = 0; r < 4; r++) {
                const u64 v = *reinterpret_cast<device const u64 *>(aw[r] + a);
                weight[r][0] = bits_f32((u32)v);
                weight[r][1] = bits_f32((u32)(v >> 32));
            }
            UNROLL_ALL for (int p = 0; p < 2; p++) {
                float x[4];
                UNROLL_ALL for (int r = 0; r < 4; r++) x[r] = weight[r][p];
                qsa_value_pair(acc[p], vc + (u64)(ident ? a + p : (p == 0 ? cell.x : cell.y)) * step, x);
            }
        }
    }
    LOOP1 for (int b = end; b < n; b += 32) {
        UNROLL_ALL for (int p = 0; p < 2; p++) {
            const int a = b + a0 + p;
            if (a < n) {
                float x[4];
                UNROLL_ALL for (int r = 0; r < 4; r++) x[r] = aw[r][a];
                qsa_value_pair(acc[p], vc + (u64)(ident ? a : cells[a]) * step, x);
            }
        }
    }
    UNROLL_ALL for (int k = 0; k < 2; k++) {
        float y[2];
        UNROLL_ALL for (int p = 0; p < 2; p++) y[p] = qsa_fold<16, 2, 8>(acc[p][k], s);
        y[0] = y[0] + y[1];
        const int i = 16 * k + stripe, r = r0 + i / 8, j = i % 8;
        const int h = gk * R + r, d = d0 + 8 * (j / 4) + j % 4;
        if (r < R) MF(g->att)[h * hd + d] = y[0] * sigmoid1(CF(g->qf)[h * 2 * hd + hd + d]);
    }
}

/* ---- N-gram Layer (PLE) ---- */

static inline void ple_gate_body(int t, device const df_dev *g, device const df_dlayer *l) {
    int w = t >> 5, s = t & 31, E = g->E;
    if (w >= g->hc) return;
    device const float *key = CF(g->a) + w * E, *res = CF(g->res) + w * E, *val = CF(g->b);
    device const float *nk = CF(l->ple_norm_key) + w * E, *nq = CF(l->ple_norm_query) + w * E, *nc = CF(l->ple_norm_conv) + w * E;
    float acc = 0.0f;
    for (int k = s; k < E; k += 32) acc = FMA(key[k], key[k], acc);
    float r1 = inv_sqrt_rne(precise::divide(wsum(acc, s), (float)E) + g->eps);
    acc = 0.0f;
    for (int k = s; k < E; k += 32) acc = FMA(res[k], res[k], acc);
    float r2 = inv_sqrt_rne(precise::divide(wsum(acc, s), (float)E) + g->eps);
    acc = 0.0f;
    for (int k = s; k < E; k += 32) acc = FMA((key[k] * r1) * nk[k], (res[k] * r2) * nq[k], acc);
    float sv = wsum(acc, s) * g->isq;
    int bad = !(sv - sv == 0.0f);
    float gate = sigmoid1(signed_sqrt1(sv, 1e-6f));
    acc = 0.0f;
    for (int k = s; k < E; k += 32) { float gv = val[k] * gate; acc = FMA(gv, gv, acc); }
    float r4 = inv_sqrt_rne(precise::divide(wsum(acc, s), (float)E) + g->eps);
    if (bad) MI(g->flag)[0] = 1;
    for (int k = s; k < E; k += 32) {
        float gv = val[k] * gate;
        MF(g->gated)[w * E + k] = gv;
        MF(g->nrm)[w * E + k] = (gv * r4) * nc[k];
    }
}

/* Edition 3, L-5b: y = (1/8) H_64 x on each 64 elements of n, a simdgroup per 64, lane s holding elements
   s and s + 32; the stages of df_fwht64_f32 in its order (pairs 1, 2, 4, 8, 16 apart through the group,
   then 32 apart in the lane), each a + b and a - b with a the lower element. y may be x. As df_fwd.cu. */
static inline void fwht64_body(int t, device const float *x, device float *y, int n) {
    const int w = t >> 5, s = t & 31;
    if (64 * w >= n) return;
    device const float *xb = x + 64 * w;
    float v0 = xb[s], v1 = xb[s + 32];
    UNROLL_ALL for (int h = 1; h < 32; h <<= 1) {
        const float o0 = SHFL(v0, h), o1 = SHFL(v1, h);
        v0 = (s & h) ? o0 - v0 : v0 + o0;
        v1 = (s & h) ? o1 - v1 : v1 + o1;
    }
    device float *yb = y + 64 * w;
    yb[s] = (v0 + v1) * 0.125f;
    yb[s + 32] = (v0 - v1) * 0.125f;
}
kernel void k_fwht64(constant u64 &x [[buffer(0)]], constant u64 &y [[buffer(1)]], constant int &n [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    fwht64_body((int)gid, CF(x), reinterpret_cast<device float *>(y), n);
}
kernel void k_fwht64_b(constant u64 &x [[buffer(0)]], constant u64 &y [[buffer(1)]], constant int &n [[buffer(2)]],
                       constant int &per [[buffer(3)]], constant int &nslot [[buffer(4)]], constant u64 &slab [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    fwht64_body(t, AT(device const float *, x), AT(device float *, y), n);
}

kernel void k_ple_gate(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    ple_gate_body((int)gid, reinterpret_cast<device const df_dev *>(g), reinterpret_cast<device const df_dlayer *>(l));
}
kernel void k_ple_gate_b(constant u64 &g [[buffer(0)]], constant u64 &l [[buffer(1)]],
                         constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    ple_gate_body(t, AT(device const df_dev *, g), reinterpret_cast<device const df_dlayer *>(l));
}

kernel void k_ple_conv(constant u64 &g_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    int ch = (int)gid, hcd = g->hc * g->E, Kc = g->ple_kern, dil = g->ple_ngram, hist = (Kc - 1) * dil;
    if (ch >= hcd) return;
    device const float *nrm = CF(g->nrm), *wc = CF(l->ple_conv);
    device float *ph = MF(l->ph);
    float acc = 0.0f;
    for (int k = 0; k < Kc; k++) {
        int back = (Kc - 1 - k) * dil;
        float x = back == 0 ? nrm[ch] : ph[(u64)(hist - back) * hcd + ch];
        acc = FMA(wc[k + Kc * ch], x, acc);
    }
    MF(g->res)[ch] = CF(g->res)[ch] + (CF(g->gated)[ch] + silu1(acc));
    for (int r = 0; r + 1 < hist; r++) ph[(u64)r * hcd + ch] = ph[(u64)(r + 1) * hcd + ch];
    if (hist > 0) ph[(u64)(hist - 1) * hcd + ch] = nrm[ch];
}

kernel void k_ple_conv_b(constant u64 &g0_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]],
                         constant int &per [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    device const df_dev *g = AT(device const df_dev *, g0_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    int ch = t, hcd = g->hc * g->E, Kc = g->ple_kern, dil = g->ple_ngram, hist = (Kc - 1) * dil;
    if (ch >= hcd) return;
    device const float *nrm = CF(g->nrm), *wc = CF(l->ple_conv), *ph = CF(l->ph);
    float acc = 0.0f;
    for (int k = 0; k < Kc; k++) {
        int back = (Kc - 1 - k) * dil;
        float x = back <= sb ? reinterpret_cast<device const float *>((u64)nrm - (u64)back * slab)[ch] : ph[(u64)(hist - back + sb) * hcd + ch];
        acc = FMA(wc[k + Kc * ch], x, acc);
    }
    MF(g->res)[ch] = CF(g->res)[ch] + (CF(g->gated)[ch] + silu1(acc));
}

kernel void k_in_b(constant u64 &stage_p [[buffer(0)]], constant u64 &res_p [[buffer(1)]],
                   constant int &nw [[buffer(2)]], constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]],
                   uint gid [[thread_position_in_grid]]) {
    const int t = (int)gid, sb = t / nw;
    if (sb >= nslot) return;
    reinterpret_cast<device float *>(res_p + (u64)sb * slab)[t - sb * nw] = CF(stage_p)[t];
}

/* Thread per channel, after k_ple_conv_b: the history takes the inputs of the launch's last
   positions (g is its first). A row is read from a later row or from a slot, then written; the
   snapshots first (k_gdn_hist_b). */
kernel void k_ple_hist_b(constant u64 &g_p [[buffer(0)]], constant u64 &l_p [[buffer(1)]],
                         constant int &nslot [[buffer(2)]], constant u64 &slab [[buffer(3)]],
                         constant u64 &sd [[buffer(4)]], constant u64 &ss [[buffer(5)]],
                         uint gid [[thread_position_in_grid]]) {
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    device const df_dlayer *l = reinterpret_cast<device const df_dlayer *>(l_p);
    int ch = (int)gid, hcd = g->hc * g->E, hist = (g->ple_kern - 1) * g->ple_ngram;
    if (ch >= hcd) return;
    device float *ph = MF(l->ph);
    if (sd) LOOP1 for (int b = 0; b + 1 < nslot; b++)
        for (int r = 0; r < hist; r++) {
            int q = b + 1 - hist + r;
            SNAP(l->ph, b)[(u64)r * hcd + ch] = q < 0 ? ph[(u64)(r + b + 1) * hcd + ch] : CF(g->nrm + (u64)q * slab)[ch];
        }
    for (int r = 0; r < hist; r++) {
        int q = nslot - hist + r;
        ph[(u64)r * hcd + ch] = q < 0 ? ph[(u64)(r + nslot) * hcd + ch] : CF(g->nrm + (u64)q * slab)[ch];
    }
}

/* ---- MTP (GRAPH.md "MTP block") ---- */

/* Thread per word: y = x (the MTP feed keeps a residual for the next pair; a verify pass puts the
   recurrent state back from a snapshot). */
kernel void k_copy(constant u64 &y [[buffer(0)]], constant u64 &x [[buffer(1)]], constant int &n [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
    const int t = (int)gid;
    if (t < n) MF(y)[t] = CF(x)[t];
}
/* The MTP block's pair, W simdgroups per position of a launch: h_norm = rms_norm(h over all hc E
   elements) * hnorm and e_norm = rms_norm(e) * enorm, where e is the token row in the slot's n-gram
   input and h the residual streams `back` slots before (mh for a slot before the first). Out:
   pair[s] = [e_norm ; h_norm_s], 2 E elements per stream, the input of eh_proj. Each simdgroup
   computes both sums (lane s holds stripe s), then writes one in W of the outputs. The rounding is
   that of rms_body. As df_fwd.cu. */
kernel void k_mtp_pair_b(constant u64 &g0 [[buffer(0)]], constant u64 &hnorm [[buffer(1)]], constant u64 &enorm [[buffer(2)]],
                         constant u64 &mh [[buffer(3)]], constant u64 &pair [[buffer(4)]], constant int &back [[buffer(5)]],
                         constant int &W [[buffer(6)]], constant int &per [[buffer(7)]], constant int &nslot [[buffer(8)]],
                         constant u64 &slab [[buffer(9)]], uint gid [[thread_position_in_grid]]) {
    int t = (int)gid, sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab;
    device const df_dev *g = AT(device const df_dev *, g0);
    const int w = t >> 5, s = t & 31, E = g->E, hcd = g->hc * E;
    if (w >= W) return;
    device const float *h = sb < back ? CF(mh) : CF(g->res - (u64)back * slab), *e = CF(g->in);
    device const float *hn = CF(hnorm), *en = CF(enorm);
    float ah = 0.0f, ae = 0.0f;
    const int nh = (hcd - s + 31) / 32, ne = (E - s + 31) / 32;
    FOLD8(ah, nh, h[s + 32 * k], h[s + 32 * k]);
    FOLD8(ae, ne, e[s + 32 * k], e[s + 32 * k]);
    const float rh = inv_sqrt_rne(precise::divide(wsum(ah, s), (float)hcd) + g->eps);
    const float re = inv_sqrt_rne(precise::divide(wsum(ae, s), (float)E) + g->eps);
    device float *out = AT(device float *, pair);
    for (int i = s + 32 * w; i < 2 * hcd; i += 32 * W) {
        const int st = i / (2 * E), o = i - st * 2 * E;
        out[i] = o < E ? (e[o] * re) * en[o] : (h[st * E + o - E] * rh) * hn[st * E + o - E];
    }
}

/* ---- Tiled pass products (v0.3.2) ----
   In a prefill pass one tile of 32 weight rows serves 32 columns (positions, or the (position, pick)
   pairs of one expert). A run's integer sum (L-5: s = sa * (first 16 terms) + sb * (last 16), and for
   Q4_K and Q5_K m = mn * sum(q)) comes from simdgroup 8 x 8 products of the decoded weights and the
   codes: every product and every partial sum is an integer below 2^24 in magnitude, so binary32 holds
   it exactly in any order of addition. Each output then folds its terms as lane_int and wsum do: the
   terms of stripe k in the chain of lane k mod 32 in increasing k, p = fma((float)s, d_w * d_x, p)
   (then p = fma(-(float)m, dmin * d_x, p)), and the 32 chains in the tree of L-4 (tree32), held as
   five partial sums while the chains go by in that tree's order (as gt_expert_tile in df_fwd.cu).
   A thread holds row fm of its simdgroup's 8 rows and columns 8 cf + fn, fn + 1 (the element layout of
   a simdgroup 8 x 8 matrix). */
#define TT_ROWS 32
#define TT_COLS 32
#define TT_THREADS 128
struct tt_row { int sa, sb, mn; float dw, dmin; };
struct tt_col { float fx; int xs; };
/* TT_HX(JM): the columns' codes are staged as binary16 (exact: |code| <= 127), so a simdgroup reads its
   8 x 8 B operand with one simdgroup_load in place of byte loads and converts. JM 1 and 2 only: JM 4
   measured slower (k_mvt4 attn_out +0.12 ms/pos), JM 8 would not fit 32 KB. */
#define TT_HX(JM) (TT_SR(JM) <= 2)
#define TT_XS(JM) (32 * (JM) + 8)
#ifndef DF_TTX
#define DF_TTX 0   /* the host defines it only for a measurement: 1 no products, 2 no device reads in staging,
                           4 no per-stripe fold (scales, fma), 8 operand loads without the MMA (binary16 staging only),
                           64 B operands loaded at kk 0 only, 128 A operands at kk 0 only (both: products kept, threadgroup
                           reads cut by 3/4), 256 no barriers in a chain round (races: timing only) */
#endif
/* TT_SR(JM): stripes staged a sub-round. A chain round of J stripes runs as ceil(J / TT_SR) sub-rounds in
   increasing stripe order, so each chain's terms keep their order. */
#define TT_SR(JM) ((JM) > 2 ? 2 : (JM))   /* JM 4 / 8 as 2-stripe binary16 sub-rounds: k_mvt8 0.50 -> 0.35 ms/pos */
/* TT_WH(JM): the rows' codes are staged as binary16 as well, so A is one simdgroup_load like B: on the M4
   -3.0% prefill GPU time with JM 2 (k_mvt2 -0.18 ms/pos, k_ffx_t2 -0.10); JM 1 measured slower (k_ffd_t1 +0.05). */
#define TT_WH(JM) (TT_SR(JM) == 2)
template<int JM, int NM = 1>
struct tt_share {
    uchar4 w[NM * TT_ROWS][TT_WH(JM) ? 1 : TT_SR(JM) * 8];
    half wh[TT_WH(JM) ? NM * TT_ROWS : 1][TT_WH(JM) ? TT_XS(TT_SR(JM)) : 1];
    uchar4 x[TT_COLS][TT_HX(JM) ? 1 : TT_SR(JM) * 8];
    half xh[TT_COLS][TT_HX(JM) ? TT_XS(TT_SR(JM)) : 1];
    tt_row rs[TT_SR(JM)][NM * TT_ROWS];
    alignas(16) tt_col cs[TT_SR(JM)][TT_COLS];   /* 16-byte pairs: a thread's columns 8 cf + fn, fn + 1 (fn even) */
};
struct tt_place { short fm, fn; };
static inline tt_place tt_at(int s) {
    const int qid = s >> 2;
    tt_place p;
    p.fm = (short)((qid & 4) + ((s >> 1) & 3));
    p.fn = (short)((qid & 2) * 2 + (s & 1) * 2);
    return p;
}
static inline float tt_byte(threadgroup const uchar4 *v, int e) { return (float)(i8)v[e >> 2][e & 3]; }
static inline thread float2 &tt_el(thread simdgroup_float8x8 &m) { return reinterpret_cast<thread float2 &>(m.thread_elements()); }
static inline thread half2 &tt_elh(thread simdgroup_half8x8 &m) { return reinterpret_cast<thread half2 &>(m.thread_elements()); }

/* The tree roots of the outputs of one tile (out[8 m + 2 cf + i]: row 8 sg + fm of matrix m, column
   8 cf + fn + i). NM matrices share the columns, so each run of codes is staged and read once for all of
   them (gate and up). wrow[32 m + r]: row r of matrix m's address or 0; xcol[c]: column c's codes (n bytes, n / 32 binary32 d_x, n / 32 sums)
   or 0. ncf: column groups of 8 that hold a live column. */
/* SPLIT: two accumulators a stripe (sa on its first 16 terms, sb on the last 16), Q6_K only. Every
   other coded type has sa == sb, so one accumulator d over all 32 terms gives sa * d, the same integer
   (|sa * d| < 2^24) and so the same float as sa * da + sb * db. */
/* One staging round of chain ch: stripes j0 .. j0 + Jr - 1 of it, staged and folded into p in increasing
   stripe order. A round of TT_SR(JM) == JM stripes is the whole chain (called once, as before sub-rounds). */
template<int JM, bool SPLIT, int NM>
static inline void tt_round(threadgroup tt_share<JM, NM> &sh, threadgroup const u64 *wrow, threadgroup const u64 *xcol,
                            int ty, int n, int nt, int pl, int ncf, int t, int r, tt_place q, int kmin, int ch, int j0,
                            int Jr, thread float (&p)[NM * 8]) {
            if (!(DF_TTX & 256)) threadgroup_barrier(mem_flags::mem_threadgroup);
            /* one loop over the row runs, then the column runs: the threads split the whole round (a pass of
               one stripe would leave half of them idle if rows and columns went one after the other) */
            for (int u0 = t; u0 < (NM * TT_ROWS + TT_COLS) * Jr; u0 += TT_THREADS) if (u0 < NM * TT_ROWS * Jr) {
                const int u = u0;
                const int rr = (u & (TT_ROWS - 1)) + TT_ROWS * ((u >> 5) % NM), jj = (u >> 5) / NM, k = ch + 32 * (j0 + jj);
                const u64 wp = (DF_TTX & 2) ? 0 : wrow[rr];
                run_t R;
                if (wp) run_load(ty, CU8(wp), pl, k, k & 7, &R);
                else { UNROLL_ALL for (int c = 0; c < 4; c++) { R.A[c] = 0u; R.B[c] = 0u; } R.sa = R.sb = R.mn = 0; R.dw = R.dmin = 0.0f; }
                if (TT_WH(JM)) {
                    threadgroup half4 *d = reinterpret_cast<threadgroup half4 *>(&sh.wh[rr][32 * jj]);
                    UNROLL_ALL for (int c = 0; c < 4; c++) { d[c] = half4(as_type<char4>(R.A[c])); d[4 + c] = half4(as_type<char4>(R.B[c])); }
                } else {
                    threadgroup uchar4 *d = sh.w[rr] + 8 * jj;
                    UNROLL_ALL for (int c = 0; c < 4; c++) { d[c] = as_type<uchar4>(R.A[c]); d[4 + c] = as_type<uchar4>(R.B[c]); }
                }
                tt_row h; h.sa = R.sa; h.sb = R.sb; h.mn = R.mn; h.dw = R.dw; h.dmin = R.dmin;
                sh.rs[jj][rr] = h;
            } else {
                const int u = u0 - NM * TT_ROWS * Jr;
                const int cc = u & (TT_COLS - 1), jj = u >> 5, k = ch + 32 * (j0 + jj);
                const u64 xp = (DF_TTX & 2) ? 0 : xcol[cc];
                tt_col h; h.fx = 0.0f; h.xs = 0;
                uint4 a = uint4(0u), b = uint4(0u);
                if (xp) {
                    device const uint4 *qv = reinterpret_cast<device const uint4 *>(CU8(xp) + 32 * k);
                    a = qv[0]; b = qv[1];
                    h.fx = CF(xp + (u64)n)[k];
                    if (kmin) h.xs = CI(xp + (u64)n + 4 * (u64)nt)[k];
                }
                if (TT_HX(JM)) {
                    threadgroup half4 *d = reinterpret_cast<threadgroup half4 *>(&sh.xh[cc][32 * jj]);
                    const uint wv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    UNROLL_ALL for (int c = 0; c < 8; c++) d[c] = half4(as_type<char4>(wv[c]));
                } else {
                    threadgroup uchar4 *d = sh.x[cc] + 8 * jj;
                    d[0] = as_type<uchar4>(a.x); d[1] = as_type<uchar4>(a.y); d[2] = as_type<uchar4>(a.z); d[3] = as_type<uchar4>(a.w);
                    d[4] = as_type<uchar4>(b.x); d[5] = as_type<uchar4>(b.y); d[6] = as_type<uchar4>(b.z); d[7] = as_type<uchar4>(b.w);
                }
                sh.cs[jj][cc] = h;
            }
            if (!(DF_TTX & 256)) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int jj = 0; jj < ((DF_TTX & 1) ? 0 : Jr); jj++) {
                simdgroup_float8x8 da[NM][4], db[NM][SPLIT ? 4 : 1];
                UNROLL_ALL for (int m = 0; m < NM; m++) {
                    UNROLL_ALL for (int cf = 0; cf < 4; cf++) da[m][cf] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    if (SPLIT) UNROLL_ALL for (int cf = 0; cf < 4; cf++) db[m][cf] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
#if (DF_TTX & 192)
                simdgroup_half8x8 Ah[NM], Bh[4];
#endif
                if (TT_HX(JM)) UNROLL_ALL for (int kk = 0; kk < 4; kk++) {
                    simdgroup_half8x8 A[NM];
                    UNROLL_ALL for (int m = 0; m < NM; m++) {
                        if (TT_WH(JM)) simdgroup_load(A[m], &sh.wh[TT_ROWS * m + r][32 * jj + 8 * kk], TT_XS(TT_SR(JM)));   /* A[r][k] = code k of row r */
                        else {
                        threadgroup const uchar4 *wr = sh.w[TT_ROWS * m + r + q.fm] + 8 * jj;
#if (DF_TTX & 128)
                        if (kk == 0) tt_elh(Ah[m]) = half2(as_type<char2>(reinterpret_cast<threadgroup const ushort *>(wr)[q.fn >> 1]));
                        A[m] = Ah[m];
#else
                        /* the two codes (fn even) as one 16-bit word, converted as a pair (-1.3% prefill on the M4) */
                        tt_elh(A[m]) = half2(as_type<char2>(reinterpret_cast<threadgroup const ushort *>(wr)[4 * kk + (q.fn >> 1)]));
#endif
                        }
                    }
                    UNROLL_ALL for (int cf = 0; cf < 4; cf++) if (cf < ncf) {
                        simdgroup_half8x8 B;   /* B[k][c] = code k of column 8 cf + c */
#if (DF_TTX & 64)
                        if (kk == 0) simdgroup_load(Bh[cf], &sh.xh[8 * cf][32 * jj], TT_XS(TT_SR(JM)), ulong2(0, 0), true);
                        B = Bh[cf];
#else
                        simdgroup_load(B, &sh.xh[8 * cf][32 * jj + 8 * kk], TT_XS(TT_SR(JM)), ulong2(0, 0), true);
#endif
                        UNROLL_ALL for (int m = 0; m < NM; m++) {
                            if (DF_TTX & 8) {   /* measurement: the operands' loads without the product */
                                tt_el(da[m][cf])[0] += (float)tt_elh(A[m])[0] + (float)tt_elh(B)[0];
                                tt_el(da[m][cf])[1] += (float)tt_elh(A[m])[1] + (float)tt_elh(B)[1];
                            }
                            else if (!SPLIT || kk < 2) simdgroup_multiply_accumulate(da[m][cf], A[m], B, da[m][cf]);
                            else simdgroup_multiply_accumulate(db[m][SPLIT ? cf : 0], A[m], B, db[m][SPLIT ? cf : 0]);
                        }
                    }
                }
                else UNROLL_ALL for (int kk = 0; kk < 4; kk++) {
                    simdgroup_float8x8 A[NM];
                    UNROLL_ALL for (int m = 0; m < NM; m++) {
                        threadgroup const uchar4 *wr = sh.w[TT_ROWS * m + r + q.fm] + 8 * jj;
                        tt_el(A[m])[0] = tt_byte(wr, 8 * kk + q.fn);
                        tt_el(A[m])[1] = tt_byte(wr, 8 * kk + q.fn + 1);
                    }
                    UNROLL_ALL for (int cf = 0; cf < 4; cf++) if (cf < ncf) {
                        simdgroup_float8x8 B;
                        tt_el(B)[0] = tt_byte(sh.x[8 * cf + q.fn] + 8 * jj, 8 * kk + q.fm);
                        tt_el(B)[1] = tt_byte(sh.x[8 * cf + q.fn + 1] + 8 * jj, 8 * kk + q.fm);
                        UNROLL_ALL for (int m = 0; m < NM; m++) {
                            if (!SPLIT || kk < 2) simdgroup_multiply_accumulate(da[m][cf], A[m], B, da[m][cf]);
                            else simdgroup_multiply_accumulate(db[m][SPLIT ? cf : 0], A[m], B, db[m][SPLIT ? cf : 0]);
                        }
                    }
                }
                if (DF_TTX & 4) {   /* measurement: the products without the per-stripe fold (no scales read, no fma) */
                    UNROLL_ALL for (int m = 0; m < NM; m++) UNROLL_ALL for (int cf = 0; cf < 4; cf++) if (cf < ncf)
                        UNROLL_ALL for (int i = 0; i < 2; i++) p[8 * m + 2 * cf + i] += tt_el(da[m][cf])[i];
                }
                else if (!SPLIT) {
                    /* The lean fold (-1.6% prefill on the M4). p is never -0 (it starts at +0, and a sum is -0 only from two -0), so fma(fa * d + 0, w, p)
                       == fma(fa * d, w, p): the + 0.0f goes. A column pair's {fx, xs} are one 16-byte read. */
                    float fx[8]; int xs[8];
                    UNROLL_ALL for (int cf = 0; cf < 4; cf++) if (cf < ncf) {
                        const float4 c2 = *reinterpret_cast<threadgroup const float4 *>(&sh.cs[jj][8 * cf + q.fn]);
                        fx[2 * cf] = c2.x; fx[2 * cf + 1] = c2.z;
                        xs[2 * cf] = as_type<int>(c2.y); xs[2 * cf + 1] = as_type<int>(c2.w);
                    }
                    UNROLL_ALL for (int m = 0; m < NM; m++) {
                        const tt_row h = sh.rs[jj][TT_ROWS * m + r + q.fm];
                        const float fa = (float)h.sa;
                        UNROLL_ALL for (int cf = 0; cf < 4; cf++) if (cf < ncf) UNROLL_ALL for (int i = 0; i < 2; i++) {
                            float a = FMA(fa * tt_el(da[m][cf])[i], h.dw * fx[2 * cf + i], p[8 * m + 2 * cf + i]);
                            if (kmin) a = FMA(-(float)(h.mn * xs[2 * cf + i]), h.dmin * fx[2 * cf + i], a);
                            p[8 * m + 2 * cf + i] = a;
                        }
                    }
                }
                else UNROLL_ALL for (int m = 0; m < NM; m++) {
                    const tt_row h = sh.rs[jj][TT_ROWS * m + r + q.fm];
                    const float fa = (float)h.sa, fb = (float)h.sb;
                    UNROLL_ALL for (int cf = 0; cf < 4; cf++) if (cf < ncf) {
                        UNROLL_ALL for (int i = 0; i < 2; i++) {
                            const tt_col cx = sh.cs[jj][8 * cf + q.fn + i];
                            const float v = SPLIT ? (fa * tt_el(da[m][cf])[i] + fb * tt_el(db[m][SPLIT ? cf : 0])[i]) + 0.0f
                                                  : fa * tt_el(da[m][cf])[i] + 0.0f;
                            float a = FMA(v, h.dw * cx.fx, p[8 * m + 2 * cf + i]);
                            if (kmin) a = FMA(-(float)(h.mn * cx.xs), h.dmin * cx.fx, a);
                            p[8 * m + 2 * cf + i] = a;
                        }
                    }
                }
            }
}
template<int JM, bool SPLIT, int NM>
static inline void tt_fold_q(threadgroup tt_share<JM, NM> &sh, threadgroup const u64 *wrow, threadgroup const u64 *xcol,
                             int ty, int n, int pl, int ncf, int t, thread float *out) {
    const int nt = n >> 5, sg = t >> 5, s = t & 31, r = 8 * sg;
    const tt_place q = tt_at(s);
    const int kmin = ty == 12 || ty == 13;
    float l1[NM * 8], l2[NM * 8], l4[NM * 8], l8[NM * 8], l16[NM * 8];
    LOOP1 for (int i1 = 0; i1 < 2; i1++) {
    LOOP1 for (int i2 = 0; i2 < 4; i2 += 2) {
    LOOP1 for (int i4 = 0; i4 < 8; i4 += 4) {
    LOOP1 for (int outer = 0; outer < 2; outer++) {
    LOOP1 for (int inner = 0; inner < 2; inner++) {
        const int ch = i1 + i2 + i4 + 8 * outer + 16 * inner;
        const int J = ch < nt ? (nt - 1 - ch) / 32 + 1 : 0;
        float p[NM * 8];
        UNROLL_ALL for (int e = 0; e < NM * 8; e++) p[e] = 0.0f;
        if (TT_SR(JM) == JM) { if (J) tt_round<JM, SPLIT, NM>(sh, wrow, xcol, ty, n, nt, pl, ncf, t, r, q, kmin, ch, 0, J, p); }
        else for (int j0 = 0; j0 < J; j0 += TT_SR(JM))
            tt_round<JM, SPLIT, NM>(sh, wrow, xcol, ty, n, nt, pl, ncf, t, r, q, kmin, ch, j0, J - j0 < TT_SR(JM) ? J - j0 : TT_SR(JM), p);
        UNROLL_ALL for (int e = 0; e < NM * 8; e++) l16[e] = inner ? l16[e] + p[e] : p[e];
    }
        UNROLL_ALL for (int e = 0; e < NM * 8; e++) l8[e] = outer ? l8[e] + l16[e] : l16[e];
    }
        UNROLL_ALL for (int e = 0; e < NM * 8; e++) l4[e] = i4 ? l4[e] + l8[e] : l8[e];
    }
        UNROLL_ALL for (int e = 0; e < NM * 8; e++) l2[e] = i2 ? l2[e] + l4[e] : l4[e];
    }
        UNROLL_ALL for (int e = 0; e < NM * 8; e++) l1[e] = i1 ? l1[e] + l2[e] : l2[e];
    }
    UNROLL_ALL for (int e = 0; e < NM * 8; e++) out[e] = l1[e];
}
template<int JM, int NM>
static inline void tt_fold(threadgroup tt_share<JM, NM> &sh, threadgroup const u64 *wrow, threadgroup const u64 *xcol,
                           int ty, int n, int pl, int ncf, int t, thread float *out) {
    if (ty == 14) tt_fold_q<JM, true, NM>(sh, wrow, xcol, ty, n, pl, ncf, t, out);
    else tt_fold_q<JM, false, NM>(sh, wrow, xcol, ty, n, pl, ncf, t, out);
}

/* The groups of a pass's (position, pick) pairs by expert, as k_ffn_cnt_m and k_ffn_grp_m in
   df_fwd.cu: perm lists the pairs (slot * n_used + pick) expert by expert, grp cuts it into groups of
   at most 32 pairs of one expert {expert, first place in perm, pairs}, gmax records. A simdgroup per
   expert; lane c takes the slots c ch .. (c + 1) ch - 1. */
#define TX_OPEN const int t = (int)gid, s = t & 31, e = t >> 5, U = g->n_used, NE = g->n_expert, ch = (nslot + 31) >> 5; \
    if (e >= NE) return; \
    const int b0 = s * ch, b1 = b0 + ch < nslot ? b0 + ch : nslot
kernel void k_ffn_cnt_t(constant u64 &g_p [[buffer(0)]], constant u64 &cnt_p [[buffer(1)]], constant int &nslot [[buffer(2)]],
                        constant u64 &slab [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    device int *cnt = MI(cnt_p);
    TX_OPEN;
    int n = 0, before = 0;
    for (int b = b0; b < b1; b++) {
        device const int *pk = AT_I(device const int *, g->pick, b);
        for (int a = 0; a < U; a++) n += pk[a] == e;
    }
    const float f = (float)n;
    for (int i = 0; i < 31; i++) { const int o = (int)wget(f, s, i); before += o & -(i < s); }
    cnt[NE + 32 * e + s] = before;
    if (s == 31) cnt[e] = before + n;
}
kernel void k_ffn_grp_t(constant u64 &g_p [[buffer(0)]], constant u64 &cnt_p [[buffer(1)]], constant u64 &perm_p [[buffer(2)]],
                        constant u64 &grp_p [[buffer(3)]], constant int &nslot [[buffer(4)]], constant u64 &slab [[buffer(5)]],
                        constant int &gmax [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    device const df_dev *g = reinterpret_cast<device const df_dev *>(g_p);
    device const int *cnt = CI(cnt_p);
    device int *perm = MI(perm_p), *grp = MI(grp_p);
    TX_OPEN;
    int rl = 0, gl = 0, n = 0;
    for (int i = s; i < e; i += 32) { rl += cnt[i]; gl += (cnt[i] + 31) >> 5; }
    const int r = (int)wsum((float)rl, s), gi = (int)wsum((float)gl, s), c = cnt[e], ng = (c + 31) >> 5;
    if (s == 0) {
        for (int i = 0; i < ng; i++) { device int *G = grp + 3 * (gi + i); G[0] = e; G[1] = r + 32 * i; G[2] = c - 32 * i < 32 ? c - 32 * i : 32; }
        if (e == NE - 1) for (int i = gi + ng; i < gmax; i++) grp[3 * i + 2] = 0;
    }
    device int *out = perm + r + cnt[NE + 32 * e + s];
    for (int b = b0; b < b1; b++) {
        device const int *pk = AT_I(device const int *, g->pick, b);
        for (int a = 0; a < U; a++) if (pk[a] == e) out[n++] = b * U + a;
    }
}

/* Gate and up of the picked experts, a threadgroup per (group, 32 of the F rows): g[pick][r] =
   silu(gate row . x) * (up row . x), the values mv_row writes for the pair, both from one fold (the codes
   staged once). jobs: the ffn_exp stage's table in slot 0 (job a = pick a, all of one x). */
template<int JM>
static inline void ffx_t_body(device const df_job *jobs, device const df_dev *g, device const int *perm, device const int *grp,
                              int gmax, u64 slab, int tg, int t, threadgroup tt_share<JM, 2> &sh, threadgroup u64 *wrow, threadgroup u64 *xcol) {
    const int U = g->n_used, F = g->F, nrt = (F + TT_ROWS - 1) / TT_ROWS, gi = tg / nrt, rt = tg - gi * nrt;
    if (gi >= gmax) return;
    const int ncol = grp[3 * gi + 2];
    if (!ncol) return;
    const int ex = grp[3 * gi];
    device const int *pr = perm + grp[3 * gi + 1];
    device const df_job *b = jobs;
    const int ty = b->type, n = b->n_in, ncf = (ncol + 7) >> 3;
    const u64 row0 = (u64)ex * (u64)b->pick_rows + (u64)(TT_ROWS * rt);
    const tt_place q = tt_at(t & 31);
    const int r = TT_ROWS * rt + 8 * (t >> 5) + q.fm;
    float gu[16];
    if (t < 32) wrow[t] = TT_ROWS * rt + t < F ? b->w + (row0 + (u64)t) * (u64)b->rb : 0;
    else if (t < 64) wrow[t] = TT_ROWS * rt + t - 32 < F ? b->w2 + (row0 + (u64)(t - 32)) * (u64)b->rb : 0;
    else if (t < 96) xcol[t - 64] = t - 64 < ncol ? b->xq + (u64)(pr[t - 64] / U) * slab : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tt_fold<JM, 2>(sh, wrow, xcol, ty, n, (int)b->pl, ncf, t, gu);
    if (r >= F) return;
    UNROLL_ALL for (int cf = 0; cf < 4; cf++) UNROLL_ALL for (int i = 0; i < 2; i++) {
        const int col = 8 * cf + q.fn + i;
        if (col < ncol) {
            const int p = pr[col];
            AT_I(device float *, g->g, p / U)[(u64)(p % U) * (u64)F + (u64)r] = silu1(gu[2 * cf + i]) * gu[8 + 2 * cf + i];
        }
    }
}
/* Down of the picked experts, a threadgroup per (group, 32 of the E rows): dn[pick][r] = down row . h,
   the pair's input h = g[pick] (its codes in the pick's job). jobs: the ffn_down stage's table in slot 0. */
template<int JM>
static inline void ffd_t_body(device const df_job *jobs, device const df_dev *g, device const int *perm, device const int *grp,
                              int gmax, u64 slab, int tg, int t, threadgroup tt_share<JM> &sh, threadgroup u64 *wrow, threadgroup u64 *xcol) {
    const int U = g->n_used, E = g->E, nrt = (E + TT_ROWS - 1) / TT_ROWS, gi = tg / nrt, rt = tg - gi * nrt;
    if (gi >= gmax) return;
    const int ncol = grp[3 * gi + 2];
    if (!ncol) return;
    const int ex = grp[3 * gi];
    device const int *pr = perm + grp[3 * gi + 1];
    device const df_job *b = jobs;
    const int ty = b->type, n = b->n_in, ncf = (ncol + 7) >> 3;
    const u64 row0 = (u64)ex * (u64)b->pick_rows + (u64)(TT_ROWS * rt);
    const tt_place q = tt_at(t & 31);
    const int r = TT_ROWS * rt + 8 * (t >> 5) + q.fm;
    float v[8];
    if (t < 32) wrow[t] = TT_ROWS * rt + t < E ? b->w + (row0 + (u64)t) * (u64)b->rb : 0;
    else if (t < 64) {
        const int c = t - 32;
        u64 xp = 0;
        if (c < ncol) { const int p = pr[c]; xp = jobs[p % U].xq + (u64)(p / U) * slab; }
        xcol[c] = xp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tt_fold<JM>(sh, wrow, xcol, ty, n, (int)b->pl, ncf, t, v);
    if (r >= E) return;
    UNROLL_ALL for (int cf = 0; cf < 4; cf++) UNROLL_ALL for (int i = 0; i < 2; i++) {
        const int col = 8 * cf + q.fn + i;
        if (col < ncol) {
            const int p = pr[col];
            AT_I(device float *, g->dn, p / U)[(u64)(p % U) * (u64)E + (u64)r] = v[2 * cf + i];
        }
    }
}
#define DEF_K_FFT(name, body, JM, NM) \
kernel void name(constant u64 &jobs [[buffer(0)]], constant u64 &g [[buffer(1)]], constant u64 &perm [[buffer(2)]], \
                 constant u64 &grp [[buffer(3)]], constant int &gmax [[buffer(4)]], constant u64 &slab [[buffer(5)]], \
                 uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) { \
    threadgroup tt_share<JM, NM> sh; threadgroup u64 wrow[NM * TT_ROWS], xcol[TT_COLS]; \
    body<JM>(reinterpret_cast<device const df_job *>(jobs), reinterpret_cast<device const df_dev *>(g), CI(perm), CI(grp), \
             gmax, slab, (int)tg, (int)t, sh, wrow, xcol); \
}
DEF_K_FFT(k_ffx_t2, ffx_t_body, 2, 2)
DEF_K_FFT(k_ffd_t1, ffd_t_body, 1, 1)

/* The FFN's sum for a pass, a thread per (slot, row i): the picks' down rows from dn in pick order,
   weighted as ffn_out_body, then the shared expert's (dn row U) times its gate, into the streams. */
kernel void k_ffn_mix_t(constant u64 &g_p [[buffer(0)]], constant int &nslot [[buffer(1)]], constant u64 &slab [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    device const df_dev *g0 = reinterpret_cast<device const df_dev *>(g_p);
    const int E = g0->E, U = g0->n_used, sb = (int)gid / E, i = (int)gid - sb * E;
    if (sb >= nslot) return;
    const u64 so = (u64)sb * slab;
    device const df_dev *g = AT(device const df_dev *, g_p);
    device const float *pw = CF(g->pw), *dn = CF(g->dn);
    float ws = PW2(0) + PW2(1), acc = 0.0f;
    if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
    for (int a = 0; a < U; a++) {
        const float y = dn[(u64)a * (u64)E + (u64)i];
        float w = precise::divide(pw[a], ws);
        if (g->expert_scale != 0.0f && g->expert_scale != 1.0f) w = w * g->expert_scale;
        acc = a == 0 ? y * w : acc + y * w;
    }
    acc = acc + dn[(u64)U * (u64)E + (u64)i] * CF(g->sg)[0];
    res_add(g, i, acc);
}

/* A stage's products in a pass: a threadgroup per (rows of one job, 32 slots). Jobs with picks,
   binary32 rows or no codes are left to other launches. y as mv_put writes it (post, step). NM == 2:
   one fold takes a SWIGLU job's gate and up rows (32 of each) or 64 rows of any other job, the codes
   staged once for both (k_mvt2, k_mvt4); NM == 1 (k_mvt1, k_mvt8, where 64 rows measured slower): 32 rows, a SWIGLU job's up rows in a second fold. */
template<int JM, int NM>
static inline void mvt_body(device const df_job *jobs, int njobs, device const int *pp, int nslot, u64 slab, int tg, int t,
                            threadgroup tt_share<JM, NM> &sh, threadgroup u64 *wrow, threadgroup u64 *xcol) {
    const int nct = (nslot + TT_COLS - 1) / TT_COLS, ct = tg % nct;
    int w = tg / nct, j = 0, sw = 0;
    while (j < njobs) {
        sw = jobs[j].post == DF_POST_SWIGLU;
        const int rows = NM == 2 && !sw ? 2 * TT_ROWS : TT_ROWS, nrt = (jobs[j].n_out + rows - 1) / rows;
        if (w < nrt) break;
        w -= nrt; j++;
    }
    if (j == njobs) return;
    device const df_job *b = jobs + j;
    if (!CODED(b->type) || b->pick || !b->xq) return;
    const int slot0 = TT_COLS * ct, ncol = nslot - slot0 < TT_COLS ? nslot - slot0 : TT_COLS, ncf = (ncol + 7) >> 3;
    const tt_place q = tt_at(t & 31);
    const int both = NM == 2 && sw, r0 = (both || NM == 1 ? TT_ROWS : 2 * TT_ROWS) * w, n_out = b->n_out;
    float v[2 * 8];
    if (t < 32) wrow[t] = r0 + t < n_out ? b->w + (u64)(r0 + t) * (u64)b->rb : 0;
    else if (NM == 2 && t < 64) {
        const int rr = both ? r0 + t - 32 : r0 + t;
        wrow[t] = rr < n_out ? (both ? b->w2 : b->w) + (u64)rr * (u64)b->rb : 0;
    }
    else if (t >= 64 && t < 96) xcol[t - 64] = t - 64 < ncol ? b->xq + (u64)(slot0 + t - 64) * slab : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tt_fold<JM, NM>(sh, wrow, xcol, b->type, b->n_in, (int)b->pl, ncf, t, v);
    if (NM == 1 && sw) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 32) wrow[t] = r0 + t < n_out ? b->w2 + (u64)(r0 + t) * (u64)b->rb : 0;
        tt_fold<JM, NM>(sh, wrow, xcol, b->type, b->n_in, (int)b->pl, ncf, t, v + 8);
    }
    const int nm = NM == 2 && !sw ? 2 : 1;
    for (int m = 0; m < nm; m++) {
        const int r = r0 + TT_ROWS * m + 8 * (t >> 5) + q.fm;
        if (r >= n_out) break;
        UNROLL_ALL for (int cf = 0; cf < 4; cf++) UNROLL_ALL for (int i = 0; i < 2; i++) {
            const int col = 8 * cf + q.fn + i;
            if (col < ncol) {
                const int slot = slot0 + col, e = 2 * cf + i;
                mv_put(AT_I(device const df_job *, (u64)b, slot), r, *AT_I(device const int *, (u64)pp, slot),
                       sw ? silu1(v[e]) * v[8 + e] : v[8 * m + e]);
            }
        }
    }
}
#define DEF_K_MVT(name, JM, NM) \
kernel void name(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]], constant u64 &pp [[buffer(2)]], \
                 constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]], \
                 uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) { \
    threadgroup tt_share<JM, NM> sh; threadgroup u64 wrow[NM * TT_ROWS], xcol[TT_COLS]; \
    mvt_body<JM, NM>(reinterpret_cast<device const df_job *>(jobs), njobs, CI(pp), nslot, slab, (int)tg, (int)t, sh, wrow, xcol); \
}
DEF_K_MVT(k_mvt1, 1, 1)
DEF_K_MVT(k_mvt2, 2, 2)
DEF_K_MVT(k_mvt4, 4, 2)
DEF_K_MVT(k_mvt8, 8, 1)

/* A pass of at most 4 positions (an MTP verify): a simdgroup per row of the stage reads the row once
   for every slot, in place of 32-column tiles that are nearly empty. Each output folds as mv_row does
   (lane k mod 32's chain, wsum), so it equals the tile's and the step's. Same jobs as mvt_body. */
template<int NC>
static inline void mvc_body(device const df_job *jobs, int njobs, device const int *pp, int nslot, u64 slab, int t) {
    const int w = t >> 5, s = t & 31;
    int j = 0;
    while (j < njobs && w >= jobs[j].row0 + jobs[j].n_out) j++;
    if (j == njobs) return;
    device const df_job *b = jobs + j;
    if (!CODED(b->type) || b->pick || !b->xq) return;
    const int ra = w - b->row0, ty = b->type, sw = b->post == DF_POST_SWIGLU, nt = b->n_in / 32, jl = s & 7;
    device const u8 *wa = CU8(b->w) + (u64)ra * (u64)b->rb, *va = sw ? CU8(b->w2) + (u64)ra * (u64)b->rb : wa;
    if (nt <= 16) {   /* a short row: L lanes a slot, G slots at once, each lane one stripe (grp_sum = wsum over zeros) */
        const int L = GRP_L(nt), G = 32 / L, q = s / L, ls = s & (L - 1);
        for (int c0 = 0; c0 < nslot; c0 += G) {
            const int c = c0 + q;
            float y = 0.0f, u = 0.0f;
            if (c < nslot) {
                device const u8 *xq = CU8(b->xq + (u64)c * slab);
                y = lane_int(ty, wa, (int)b->pl, xq, b->n_in, ls);
                if (sw) u = lane_int(ty, va, (int)b->pl, xq, b->n_in, ls);
            }
            y = grp_sum(y, L, s);
            if (sw) { u = grp_sum(u, L, s); y = silu1(y) * u; }
            if (ls == 0 && c < nslot) (void)mv_put(AT_I(device const df_job *, (u64)b, c), ra, *AT_I(device const int *, (u64)pp, c), y);
        }
        return;
    }
    float acc[2][NC];
    UNROLL_ALL for (int c = 0; c < NC; c++) acc[0][c] = acc[1][c] = 0.0f;
    if (pair_type(ty)) for (int k = s; k < nt; k += 32) {   /* GT1, GT2, Q6_K: pair words slot by slot, as lane_rows */
        UNROLL_ALL for (int c = 0; c < NC; c++) if (c < nslot) {
            const xs_t X = x_load(ty, CU8(b->xq + (u64)c * slab), b->n_in, k);
            const xp_t P = x_pairs(ty, X);
            acc[0][c] = pair_term(ty, wa, k, jl, X, P, acc[0][c]);
            if (sw) acc[1][c] = pair_term(ty, va, k, jl, X, P, acc[1][c]);
        }
    }
    else for (int k = s; k < nt; k += 32) {
        run_t Q, Q2;
        run_load(ty, wa, (int)b->pl, k, jl, &Q);
        if (sw) run_load(ty, va, (int)b->pl, k, jl, &Q2);
        UNROLL_ALL for (int c = 0; c < NC; c++) if (c < nslot) {
            const xs_t X = x_load(ty, CU8(b->xq + (u64)c * slab), b->n_in, k);
            acc[0][c] = x_term(ty, &Q, X, acc[0][c]);
            if (sw) acc[1][c] = x_term(ty, &Q2, X, acc[1][c]);
        }
    }
    UNROLL_ALL for (int c = 0; c < NC; c++) if (c < nslot) {
        float v = wsum(acc[0][c], s);
        if (sw) { const float u = wsum(acc[1][c], s); v = silu1(v) * u; }
        if (s == 0) (void)mv_put(AT_I(device const df_job *, (u64)b, c), ra, *AT_I(device const int *, (u64)pp, c), v);
    }
}
#define DEF_K_MVC(name, NC) \
kernel void name(constant u64 &jobs [[buffer(0)]], constant int &njobs [[buffer(1)]], constant u64 &pp [[buffer(2)]], \
                 constant int &nslot [[buffer(3)]], constant u64 &slab [[buffer(4)]], uint gid [[thread_position_in_grid]]) { \
    mvc_body<NC>(reinterpret_cast<device const df_job *>(jobs), njobs, CI(pp), nslot, slab, (int)gid); \
}
DEF_K_MVC(k_mvc2, 2)
DEF_K_MVC(k_mvc4, 4)

/* Picked experts in a pass of at most 4 positions: a simdgroup per (group, row) reads the expert's row
   once for the group's pairs (at most one a slot, so at most 4), in place of a 32x32 tile holding 1 to 4
   columns. Folds as mv_row, so each value equals ffx_t_body's and ffd_t_body's. DOWN 0: gate and up
   (g[pick][r] = silu(gate) * up); DOWN 1: down (dn[pick][r], x from the pick's job). */
template<int DOWN>
static inline void ffc_body(device const df_job *jobs, device const df_dev *g, device const int *perm, device const int *grp,
                            int gmax, u64 slab, int t) {
    const int U = g->n_used, R = DOWN ? g->E : g->F, w = t >> 5, s = t & 31, gi = w / R, r = w - gi * R;
    if (gi >= gmax) return;
    const int ncol = grp[3 * gi + 2];
    if (!ncol) return;
    device const int *pr = perm + grp[3 * gi + 1];
    device const df_job *b = jobs;
    const int ty = b->type, nt = b->n_in / 32, jl = s & 7;
    const u64 row = (u64)grp[3 * gi] * (u64)b->pick_rows + (u64)r;
    device const u8 *wa = CU8(b->w) + row * (u64)b->rb, *va = DOWN ? wa : CU8(b->w2) + row * (u64)b->rb;
    if (nt <= 16) {   /* down rows of F <= 512: L lanes a pair, G pairs at once, as ffn_out_body's grouped path */
        const int L = GRP_L(nt), G = 32 / L, q = s / L, ls = s & (L - 1);
        for (int c0 = 0; c0 < ncol; c0 += G) {
            const int c = c0 + q, p = c < ncol ? pr[c] : 0;
            float y = 0.0f, u = 0.0f;
            if (c < ncol) {
                device const u8 *xq = CU8((DOWN ? jobs[p % U].xq : b->xq) + (u64)(p / U) * slab);
                y = lane_int(ty, wa, (int)b->pl, xq, b->n_in, ls);
                if (!DOWN) u = lane_int(ty, va, (int)b->pl, xq, b->n_in, ls);
            }
            y = grp_sum(y, L, s);
            if (!DOWN) { u = grp_sum(u, L, s); y = silu1(y) * u; }
            if (ls == 0 && c < ncol) {
                if (DOWN) AT_I(device float *, g->dn, p / U)[(u64)(p % U) * (u64)R + (u64)r] = y;
                else AT_I(device float *, g->g, p / U)[(u64)(p % U) * (u64)R + (u64)r] = y;
            }
        }
        return;
    }
    u64 xp[4];
    float acc[2][4];
    UNROLL_ALL for (int c = 0; c < 4; c++) {
        acc[0][c] = acc[1][c] = 0.0f; xp[c] = 0;
        if (c < ncol) { const int p = pr[c]; xp[c] = (DOWN ? jobs[p % U].xq : b->xq) + (u64)(p / U) * slab; }
    }
    if (pair_type(ty)) for (int k = s; k < nt; k += 32) {   /* GT1, GT2, Q6_K: pair words pair by pair, as lane_rows */
        UNROLL_ALL for (int c = 0; c < 4; c++) if (c < ncol) {
            const xs_t X = x_load(ty, CU8(xp[c]), b->n_in, k);
            const xp_t P = x_pairs(ty, X);
            acc[0][c] = pair_term(ty, wa, k, jl, X, P, acc[0][c]);
            if (!DOWN) acc[1][c] = pair_term(ty, va, k, jl, X, P, acc[1][c]);
        }
    }
    else for (int k = s; k < nt; k += 32) {
        run_t Q, Q2;
        run_load(ty, wa, (int)b->pl, k, jl, &Q);
        if (!DOWN) run_load(ty, va, (int)b->pl, k, jl, &Q2);
        UNROLL_ALL for (int c = 0; c < 4; c++) if (c < ncol) {
            const xs_t X = x_load(ty, CU8(xp[c]), b->n_in, k);
            acc[0][c] = x_term(ty, &Q, X, acc[0][c]);
            if (!DOWN) acc[1][c] = x_term(ty, &Q2, X, acc[1][c]);
        }
    }
    UNROLL_ALL for (int c = 0; c < 4; c++) if (c < ncol) {
        float v = wsum(acc[0][c], s);
        if (!DOWN) { const float u = wsum(acc[1][c], s); v = silu1(v) * u; }
        if (s == 0) {
            const int p = pr[c];
            if (DOWN) AT_I(device float *, g->dn, p / U)[(u64)(p % U) * (u64)R + (u64)r] = v;
            else AT_I(device float *, g->g, p / U)[(u64)(p % U) * (u64)R + (u64)r] = v;
        }
    }
}
#define DEF_K_FFC(name, DOWN) \
kernel void name(constant u64 &jobs [[buffer(0)]], constant u64 &g [[buffer(1)]], constant u64 &perm [[buffer(2)]], \
                 constant u64 &grp [[buffer(3)]], constant int &gmax [[buffer(4)]], constant u64 &slab [[buffer(5)]], \
                 uint gid [[thread_position_in_grid]]) { \
    ffc_body<DOWN>(reinterpret_cast<device const df_job *>(jobs), reinterpret_cast<device const df_dev *>(g), CI(perm), CI(grp), \
                   gmax, slab, (int)gid); \
}
DEF_K_FFC(k_ffx_c, 0)
DEF_K_FFC(k_ffd_c, 1)

/* A pass's hyper-connection mix after the tiled up product: pr[st E + i] holds aux * sigmoid(row . lo)
   (mv_put's DF_POST_GATE, the tv of up_mix_body); a thread per (slot, i) sums the streams in order. */
kernel void k_up_mix_t(constant u64 &g_p [[buffer(0)]], constant int &nslot [[buffer(1)]], constant u64 &slab [[buffer(2)]],
                       constant u64 &pr_p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    device const df_dev *g0 = reinterpret_cast<device const df_dev *>(g_p);
    const int E = g0->E, sb = (int)gid / E, i = (int)gid - sb * E;
    if (sb >= nslot) return;
    const u64 so = (u64)sb * slab;
    device const df_dev *g = AT(device const df_dev *, g_p);
    device const float *pr = AT(device const float *, pr_p);
    float acc = pr[i];
    for (int st = 1; st < g->hc; st++) acc = acc + pr[(u64)st * (u64)E + (u64)i];
    MF(g->cur)[i] = acc * g->inv_hc;
    if (i < g->hc) MF(g->injw)[i] = sigmoid1(CF(g->inj)[i]) * 2.0f;
}
/* A pass's residual add after a tiled output product (pr[i], out_res_body's v). */
kernel void k_res_t(constant u64 &g_p [[buffer(0)]], constant int &nslot [[buffer(1)]], constant u64 &slab [[buffer(2)]],
                    constant u64 &pr_p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    device const df_dev *g0 = reinterpret_cast<device const df_dev *>(g_p);
    const int E = g0->E, sb = (int)gid / E, i = (int)gid - sb * E;
    if (sb >= nslot) return;
    const u64 so = (u64)sb * slab;
    device const df_dev *g = AT(device const df_dev *, g_p);
    res_add(g, i, AT(device const float *, pr_p)[i]);
}
