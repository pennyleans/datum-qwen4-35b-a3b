/* The vision tower on Apple's GPU (VISION.md), loaded by src/df_vis_metal.m: the kernels of src/df_vis.cu
 * in Metal, the same operations in the same order, so the rows equal the CPU's byte for byte. Apple's GPU
 * flushes subnormals (measured: with flush-to-zero the CPU gives this GPU's bytes), and the tower makes
 * them: GELU of a large negative value, attention weights near zero, products of those. So each add,
 * multiply and fma here is guarded: operands that cannot make a subnormal take the hardware, any other goes
 * to xf_fma, an integer fma that keeps subnormals (the same bits as an IEEE fma). The softmax takes the
 * exact forms of src/df_metal.metal (exp1_bits, div_exp_bits_rne); LayerNorm's division and square root
 * see sums of many values, never a subnormal. */
#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;

typedef uchar u8;
typedef ushort u16;
typedef uint u32;
typedef ulong u64;

#define FMA(a, b, c) precise::fma((a), (b), (c))
#define UNROLL_ALL _Pragma("clang loop unroll(full)")

/* ---- the helpers of src/df_metal.metal, the same text ---- */
static inline float bits_f32(u32 u) { return as_type<float>(u); }
static inline u32 f32_bits(float f) { return as_type<u32>(f); }
static inline float rne(float v) {
    float t = v + 12582912.0f;
    return t - 12582912.0f;
}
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
static inline float inv_sqrt_rne(float x) { return precise::divide(1.0f, sqrt_rne(x)); }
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
static inline float exp1_norm(float x) {
    u32 b = exp1_bits(x);
    return (b & 0x7F800000u) ? bits_f32(b) : 0.0f;
}
#define SHFL(v, h) simd_shuffle_xor((v), ushort(h))
static inline float wmax(float v) {
    for (int h = 16; h >= 1; h >>= 1) { float o = SHFL(v, h); v = o > v ? o : v; }
    return v;
}

/* ---- exact arithmetic with subnormals kept, in integers ---- */

static inline int clz64(u64 v) { u32 h = (u32)(v >> 32); return h ? (int)clz(h) : 32 + (int)clz((u32)v); }
/* bits of RNE(N * 2^K), N >= 0 */
static inline u32 xf_round(u64 N, int K) {
    if (N == 0) return 0u;
    int msb = 63 - clz64(N), E = msb + K;
    if (E >= 128) return 0x7F800000u;
    int sh = E >= -126 ? msb - 23 : -149 - K;
    u64 q;
    if (sh <= 0) q = N << (u64)(-sh);
    else if (sh >= 64) q = (sh == 64 && N > (1ul << 63)) ? 1ul : 0ul;
    else {
        q = N >> (u64)sh;
        u64 rem = N & ((1ul << (u64)sh) - 1ul), hlf = 1ul << (u64)(sh - 1);
        if (rem > hlf || (rem == hlf && (q & 1ul))) q++;
    }
    if (E >= -126) {
        if (q >> 24) { q >>= 1; E++; }
        if (E >= 128) return 0x7F800000u;
        return ((u32)(E + 127) << 23) | ((u32)q & 0x7FFFFFu);
    }
    return (u32)q;
}
static inline u64 xf_mant(u32 a) { u32 ex = (a >> 23) & 255u, m = a & 0x7FFFFFu; return ex ? (u64)(m | 0x800000u) : (u64)m; }
static inline int xf_exp(u32 a) { u32 ex = (a >> 23) & 255u; return ex ? (int)ex - 150 : -149; }
static inline u64 xf_shift(u64 m, int s) {     /* m * 2^s, the bits shifted out kept as a sticky bit */
    if (s >= 0) return m << (u64)s;
    if (-s >= 64) return 1ul;
    return (m >> (u64)(-s)) | (u64)((m & ((1ul << (u64)(-s)) - 1ul)) != 0ul);
}
/* bits of RNE(a * b + c) for finite a, b, c, subnormals kept (195 million cases equal an IEEE fma) */
static inline u32 xf_fma(u32 A, u32 B, u32 C) {
    const u64 ma = xf_mant(A), mb = xf_mant(B), mc = xf_mant(C);
    const u32 sp = (A ^ B) & 0x80000000u, sc = C & 0x80000000u;
    const u64 P = ma * mb;
    const int ep = xf_exp(A) + xf_exp(B), ec = xf_exp(C);
    if (P == 0) return mc ? C : (sp & sc);
    if (mc == 0) return sp | xf_round(P, ep);
    const int tp = 63 - clz64(P) + ep, tc = 63 - clz64(mc) + ec, K = (tp > tc ? tp : tc) - 61;
    const u64 X = xf_shift(P, ep - K), Y = xf_shift(mc, ec - K);
    if (sp == sc) return sp | xf_round(X + Y, K);
    if (X == Y) return 0u;
    return X > Y ? sp | xf_round(X - Y, K) : sc | xf_round(Y - X, K);
}
static inline bool xf_finite(float v) { return (f32_bits(v) & 0x7F800000u) != 0x7F800000u; }
/* tidy: zero or at least 2^-103, so a multiple of 2^-126: sums of tidy values are never subnormal */
static inline bool tidy(float v) { u32 a = f32_bits(v) & 0x7FFFFFFFu; return a == 0u || a >= (24u << 23); }
/* big: zero or at least 2^-40: products of big values are multiples of 2^-126, at least 2^-80 */
static inline bool big(float v) { u32 a = f32_bits(v) & 0x7FFFFFFFu; return a == 0u || a >= (87u << 23); }
static inline float addx(float a, float b) {
    if ((tidy(a) && tidy(b)) || !xf_finite(a) || !xf_finite(b)) return a + b;
    return bits_f32(xf_fma(f32_bits(a), 0x3F800000u, f32_bits(b)));
}
static inline float mulx(float a, float b) {
    if ((big(a) && big(b)) || !xf_finite(a) || !xf_finite(b)) return a * b;
    return bits_f32(xf_fma(f32_bits(a), f32_bits(b), 0x80000000u));
}
static inline float xf_fma3(float a, float b, float c) {
    if ((big(a) && big(b) && tidy(c)) || !xf_finite(a) || !xf_finite(b) || !xf_finite(c)) return FMA(a, b, c);
    return bits_f32(xf_fma(f32_bits(a), f32_bits(b), f32_bits(c)));
}
/* the hardware fma, checked: with no subnormal operand, a result of at least 2^-125 is the IEEE result
 * (an exact result below 2^-126 cannot round or flush to that); else the integer fma */
static inline bool nosub(u32 b) { return (b & 0x7F800000u) != 0u || (b & 0x7FFFFFFFu) == 0u; }
static inline float xf_fmav(float a, float b, float c) {
    const float r = FMA(a, b, c);
    const u32 A = f32_bits(a), B = f32_bits(b), C = f32_bits(c), R = f32_bits(r);
    if (nosub(A) && nosub(B) && nosub(C) && ((R & 0x7F800000u) >= 0x01000000u || ((R & 0x7FFFFFFFu) == 0u && ((A & 0x7FFFFFFFu) == 0u || (B & 0x7FFFFFFFu) == 0u))))
        return r;
    return bits_f32(xf_fma(A, B, C));
}
static inline float tree32x(thread const float *p) {
    float q[32];
    UNROLL_ALL for (int j = 0; j < 32; j++) q[j] = p[j];
    UNROLL_ALL for (int h = 16; h >= 1; h >>= 1) UNROLL_ALL for (int j = 0; j < h; j++) q[j] = addx(q[j], q[j + h]);
    return q[0];
}
/* the butterfly of wsum, moved as bits and added exactly */
static inline float wsumx(float v) {
    for (int h = 16; h >= 1; h >>= 1) v = addx(v, bits_f32(simd_shuffle_xor(f32_bits(v), ushort(h))));
    return v;
}
static inline float trees32x(thread const float *v, int s, threadgroup float *sm) {
    float p[32];
    UNROLL_ALL for (int d = 0; d < 32; d++) sm[32 * s + ((d + s) & 31)] = v[d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL_ALL for (int st = 0; st < 32; st++) p[st] = sm[32 * st + ((s + st) & 31)];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return tree32x(p);
}

/* ---- the tower ---- */

struct vis_mm_args { int wtype, ldw, rows, ldx, nv, n, ldy, op; float scale; };

static inline float vis_w(device const u8 *w, int type, long i) {
    return type ? bits_f32((u32)((device const u16 *)w)[i] << 16) : ((device const float *)w)[i];
}

/* Y[t * ldy + r] = dot(row r of W, X[t]), then + b[r] (op 1) or * scale (op 2): a simdgroup per 8 rows by
 * 8 vectors, lane s holding stripe s of the 64 sums, trees32 per 32. Threads: 32 per tile, groups of 128.
 * Two kernels. k_vis_mm is the hardware path: while every operand is big the partials stay multiples of
 * 2^-126, so no step can make a subnormal; a tile that meets any other operand writes F[tile] = 1 and
 * stops. k_vis_mmx then redoes only those tiles with the guarded steps. */
static inline float trees32(thread const float *v, int s, threadgroup float *sm) {
    float p[32];
    UNROLL_ALL for (int d = 0; d < 32; d++) sm[32 * s + ((d + s) & 31)] = v[d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL_ALL for (int st = 0; st < 32; st++) p[st] = sm[32 * st + ((s + st) & 31)];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL_ALL for (int h = 16; h >= 1; h >>= 1) UNROLL_ALL for (int j = 0; j < h; j++) p[j] = p[j] + p[j + h];
    return p[0];
}
kernel void k_vis_mm(device const u8 *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]],
                     device const float *b [[buffer(3)]], constant vis_mm_args &a [[buffer(4)]], device uint *F [[buffer(5)]],
                     uint gid [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     threadgroup float *smem [[threadgroup(0)]]) {
    const int g = (int)gid, s = g & 31, w = g >> 5, tr = (a.rows + 7) / 8, tv = (a.nv + 7) / 8;
    if (w >= tr * tv) return;
    threadgroup float *sm = smem + 1024 * sg;
    const int r0 = w % tr * 8, t0 = w / tr * 8;
    float p[64];
    UNROLL_ALL for (int d = 0; d < 64; d++) p[d] = 0.0f;
    bool ok = true;
    for (int k0 = 0; k0 < a.n; k0 += 32) {
        const int k = k0 + s;
        float xv[8], wv[8];
        UNROLL_ALL for (int t = 0; t < 8; t++) xv[t] = k < a.n && t0 + t < a.nv ? X[(long)(t0 + t) * a.ldx + k] : 0.0f;
        UNROLL_ALL for (int r = 0; r < 8; r++) wv[r] = k < a.n && r0 + r < a.rows ? vis_w(W, a.wtype, (long)(r0 + r) * a.ldw + k) : 0.0f;
        bool fast = true;
        UNROLL_ALL for (int t = 0; t < 8; t++) fast = fast && big(xv[t]) && big(wv[t]);
        if (simd_any(!fast)) { ok = false; break; }
        UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int t = 0; t < 8; t++) p[8 * r + t] = FMA(wv[r], xv[t], p[8 * r + t]);
    }
    float y[2] = {0.0f, 0.0f};
    if (ok) {
        bool good = true;
        UNROLL_ALL for (int h = 0; h < 2; h++) {
            y[h] = trees32(p + 32 * h, s, sm);
            const int r = r0 + 4 * h + s / 8;
            if (a.op == 1 && r < a.rows) { good = good && tidy(b[r]); y[h] = y[h] + b[r]; }
            else if (a.op == 2) { good = good && big(y[h]); y[h] = y[h] * a.scale; }
        }
        ok = !simd_any(!good);
    }
    if (s == 0) F[w] = ok ? 0u : 1u;
    if (!ok) return;
    UNROLL_ALL for (int h = 0; h < 2; h++) {
        const int r = r0 + 4 * h + s / 8, t = t0 + s % 8;
        if (r < a.rows && t < a.nv) Y[(long)t * a.ldy + r] = y[h];
    }
}
kernel void k_vis_mmx(device const u8 *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]],
                      device const float *b [[buffer(3)]], constant vis_mm_args &a [[buffer(4)]], device const uint *F [[buffer(5)]],
                      uint gid [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      threadgroup float *smem [[threadgroup(0)]]) {
    const int g = (int)gid, s = g & 31, w = g >> 5, tr = (a.rows + 7) / 8, tv = (a.nv + 7) / 8;
    if (w >= tr * tv || F[w] == 0u) return;
    threadgroup float *sm = smem + 1024 * sg;
    const int r0 = w % tr * 8, t0 = w / tr * 8;
    float p[64];
    UNROLL_ALL for (int d = 0; d < 64; d++) p[d] = 0.0f;
    bool clean = true;     /* every partial tidy: then big operands keep them so (fast path) */
    for (int k = s; k < a.n; k += 32) {
        float xv[8], wv[8];
        UNROLL_ALL for (int t = 0; t < 8; t++) xv[t] = t0 + t < a.nv ? X[(long)(t0 + t) * a.ldx + k] : 0.0f;
        UNROLL_ALL for (int r = 0; r < 8; r++) wv[r] = r0 + r < a.rows ? vis_w(W, a.wtype, (long)(r0 + r) * a.ldw + k) : 0.0f;
        bool fast = clean;
        UNROLL_ALL for (int t = 0; t < 8; t++) fast = fast && big(xv[t]) && big(wv[t]);
        if (fast) {
            UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int t = 0; t < 8; t++) p[8 * r + t] = FMA(wv[r], xv[t], p[8 * r + t]);
        } else {
            UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int t = 0; t < 8; t++) p[8 * r + t] = xf_fmav(wv[r], xv[t], p[8 * r + t]);
            clean = true;
            UNROLL_ALL for (int d = 0; d < 64; d++) clean = clean && tidy(p[d]);
        }
    }
    UNROLL_ALL for (int h = 0; h < 2; h++) {
        float y = trees32x(p + 32 * h, s, sm);
        const int r = r0 + 4 * h + s / 8, t = t0 + s % 8;
        if (a.op == 1 && r < a.rows) y = addx(y, b[r]);
        else if (a.op == 2) y = mulx(y, a.scale);
        if (r < a.rows && t < a.nv) Y[(long)t * a.ldy + r] = y;
    }
}

struct vis_ln_args { int n, nv; float eps; };
/* LayerNorm of nv vectors of n: a simdgroup per vector. Threads: 32 nv. */
kernel void k_vis_ln(device const float *X [[buffer(0)]], device const float *wt [[buffer(1)]], device const float *bs [[buffer(2)]],
                     device float *Y [[buffer(3)]], constant vis_ln_args &a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const int g = (int)gid, s = g & 31, v = g >> 5;
    if (v >= a.nv) return;
    device const float *x = X + (long)v * a.n;
    device float *y = Y + (long)v * a.n;
    float p = 0.0f;
    for (int k = s; k < a.n; k += 32) p = addx(p, x[k]);
    const float mean = precise::divide(wsumx(p), (float)a.n);
    p = 0.0f;
    for (int k = s; k < a.n; k += 32) { float d = addx(x[k], -mean); y[k] = d; p = xf_fma3(d, d, p); }
    const float r = inv_sqrt_rne(addx(precise::divide(wsumx(p), (float)a.n), a.eps));
    for (int k = s; k < a.n; k += 32) y[k] = addx(mulx(mulx(y[k], r), wt[k]), bs[k]);
}

struct vis_rope_args { int n, nh, E; };
/* Rotation of each patch's queries and keys per head, and the values laid out by head and element. */
kernel void k_vis_rope(device float *U [[buffer(0)]], device float *VT [[buffer(1)]], device const float *cs [[buffer(2)]],
                       device const int *py [[buffer(3)]], device const int *px [[buffer(4)]], constant vis_rope_args &a [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
    const int g = (int)gid;
    if (g >= a.n * a.nh) return;
    const int i = g / a.nh, h = g % a.nh, D = 72, E = a.E;
    device float *r = U + (long)i * 3 * E;
    device const float *cy = cs + py[i] * 36, *cx = cs + px[i] * 36;
    for (int part = 0; part < 2; part++) {
        device float *q = r + part * E + h * D;
        for (int k = 0; k < 36; k++) {
            device const float *t = k < 18 ? cy + 2 * k : cx + 2 * (k - 18);
            float x0 = q[k], x1 = q[k + 36];
            q[k] = addx(mulx(x0, t[0]), -mulx(x1, t[1]));
            q[k + 36] = addx(mulx(x0, t[1]), mulx(x1, t[0]));
        }
    }
    for (int d = 0; d < D; d++) VT[((long)h * D + d) * a.n + i] = r[2 * E + h * D + d];
}

struct vis_sm_args { int n, nv; };
/* Softmax of nv rows of n in place: a simdgroup per row; exp1 and the division in their exact forms. */
kernel void k_vis_softmax(device float *S [[buffer(0)]], constant vis_sm_args &a [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    const int g = (int)gid, s = g & 31, v = g >> 5;
    if (v >= a.nv) return;
    device float *x = S + (long)v * a.n;
    float m = x[0];
    for (int k = s; k < a.n; k += 32) m = x[k] > m ? x[k] : m;
    m = wmax(m);
    float p = 0.0f;
    for (int k = s; k < a.n; k += 32) { u32 e = exp1_bits(addx(x[k], -m)); ((device u32 *)x)[k] = e; p = addx(p, bits_f32(e)); }
    const float t = wsumx(p);
    for (int k = s; k < a.n; k += 32) ((device u32 *)x)[k] = div_exp_bits_rne(((device u32 *)x)[k], t);
}

/* u = gelu1(u) = x * sigmoid(u'). Threads: n. The sigmoid of a large negative value is subnormal (from
 * u' < -87.3): the quotient in integers (div_exp_bits_rne), the product guarded. Flushing the small terms
 * inside u' and the exp cannot move the result: 1 + (a value below 2^-24) is 1 either way. */
kernel void k_vis_gelu(device float *U [[buffer(0)]], constant long &n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if ((long)gid >= n) return;
    const float x = U[gid], u = (0x1.988454p+0f * x) * (1.0f + (0x1.6e4e26p-5f * x) * x);
    U[gid] = mulx(x, bits_f32(div_exp_bits_rne(0x3F800000u, 1.0f + exp1_norm(-u))));
}

/* x = x + t. Threads: n. */
kernel void k_vis_add(device float *X [[buffer(0)]], device const float *T [[buffer(1)]], constant long &n [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    if ((long)gid < n) X[gid] = addx(X[gid], T[gid]);
}

/* The patch embedding: x = ((t + a) + pb[e]) + pos. Threads: n E. */
kernel void k_vis_embed(device float *X [[buffer(0)]], device const float *T [[buffer(1)]], device const float *A [[buffer(2)]],
                        device const float *pb [[buffer(3)]], device const float *pos [[buffer(4)]], constant long &n [[buffer(5)]],
                        constant int &E [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    if ((long)gid < n) X[gid] = addx(addx(addx(T[gid], A[gid]), pb[(long)gid % E]), pos[gid]);
}
