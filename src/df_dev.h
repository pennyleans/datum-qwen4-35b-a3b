/* Datum device helpers shared by the kernel files (df_kern.cu, df_fwd.cu). Same operations in
   the same order as df_ref.c and df_math.c. With DF_EMU the same source builds for the host. */
#ifndef DF_DEV_H
#define DF_DEV_H
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned int u32;
/* 16 bytes read at once by one lane (PTX ld.v4): four words, or four binary32 */
typedef u32 v4u __attribute__((vector_size(16), may_alias));
typedef float v4f __attribute__((vector_size(16), may_alias));

#define FMA __builtin_fmaf
/* KERNEL_M: a kernel of the tensor-core module (df_fwd.cu built with -DDF_SM80 for sm_80 gives
   those kernels alone; DF_M says they are in the build). */
#ifdef DF_EMU   /* host build of the same source, for df_emu.cpp: one call per thread index */
#define KERNEL static void
#define KERNEL_M static void
#define DF_M
#define DEV static inline
static int df_emu_tid;
DEV int tid() { return df_emu_tid; }
#else
#ifdef DF_SM80
#define KERNEL static __attribute__((device, unused)) void
#define KERNEL_M extern "C" __attribute__((global)) void
#define DF_M
#else
#define KERNEL extern "C" __attribute__((global)) void
#endif
#define DEV static inline __attribute__((device, always_inline))
DEV int tid() {
    return (int)(__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x());
}
#endif
DEV float bits_f32(u32 u) { return __builtin_bit_cast(float, u); }
DEV u32 rd16(const u8 *p) { return (u32)p[0] | ((u32)p[1] << 8); }

DEV float half_to_f32(u32 h) {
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

/* binary32 to binary16, round to nearest even, subnormals kept, in integer code (the cache formats, DF_KV 16). */
DEV u32 f32_half(float f) {
    const u32 x = __builtin_bit_cast(u32, f), sg = (x >> 16) & 0x8000u, a = x & 0x7FFFFFFFu;
    if (a >= 0x7F800000u) return sg | 0x7C00u | (a > 0x7F800000u ? 0x200u | ((a >> 13) & 0x3FFu) : 0u);
    if (a >= 0x477FF000u) return sg | 0x7C00u;
    u32 h, rem, half;
    if (a < 0x38800000u) {
        if (a < 0x33000000u) return sg;
        const u32 sh = 126u - (a >> 23), m = (a & 0x7FFFFFu) | 0x800000u;
        h = m >> sh; rem = m & ((1u << sh) - 1u); half = 1u << (sh - 1u);
    } else {
        h = (a - 0x38000000u) >> 13; rem = a & 0x1FFFu; half = 0x1000u;
    }
    if (rem > half || (rem == half && (h & 1u))) h++;
    return sg | h;
}

DEV float rne(float v) {
    float t = v + 12582912.0f;
    return t - 12582912.0f;
}

DEV int kv(u32 code) {
    /* kvalues_iq4nl, 16 signed bytes packed low byte first */
    const unsigned long long lo = 0xF6EADDCFBFAD9881ull, hi = 0x7159453526190D01ull;
    return (int)(i8)(u8)((code < 8 ? lo >> (8 * code) : hi >> (8 * (code - 8))) & 255);
}

DEV int iq4xs_ls(const u8 *blk, int ib) {
    u32 sh = rd16(blk + 2);
    const u8 *sl = blk + 4;
    return (int)(((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
}

/* Scale j (0..7) and min j of a Q4_K or Q5_K block from its 12 packed bytes held as three
   little-endian words: the values q4k_scales gives, without memory. */
DEV u32 rd32(const u8 *p) { return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24); }
DEV int q4k_sc(u32 a, u32 c, int j) {
    return j < 4 ? (int)((a >> (8 * j)) & 63) : (int)(((c >> (8 * (j - 4))) & 15) | (((a >> (8 * (j - 4) + 6)) & 3) << 4));
}
DEV int q4k_mn(u32 b, u32 c, int j) {
    return j < 4 ? (int)((b >> (8 * j)) & 63) : (int)(((c >> (8 * (j - 4) + 4)) & 15) | (((b >> (8 * (j - 4) + 6)) & 3) << 4));
}

DEV void q4k_scales(const u8 *q, int *sc, int *m) {
    for (int j = 0; j < 4; j++) { sc[j] = q[j] & 63; m[j] = q[j + 4] & 63; }
    for (int j = 4; j < 8; j++) {
        sc[j] = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/* L-4 tree over 32 partial sums held in memory: j with j + 16, then + 8, + 4, + 2, + 1. */
DEV float tree32a(const float *p) {
    float s[32];
    for (int j = 0; j < 32; j++) s[j] = p[j];
    for (int h = 16; h >= 1; h >>= 1) for (int j = 0; j < h; j++) s[j] = s[j] + s[j + h];
    return s[0];
}

DEV float exp1(float x) {
    if (!(x > -104.0f)) return x != x ? x : 0.0f;
    if (x >= 89.0f) return bits_f32(0x7F800000u);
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
    int k = (int)kf;
    int k1 = ((k + 256) >> 1) - 128, k2 = k - k1;
    return (p * bits_f32((u32)(k1 + 127) << 23)) * bits_f32((u32)(k2 + 127) << 23);
}

#endif
