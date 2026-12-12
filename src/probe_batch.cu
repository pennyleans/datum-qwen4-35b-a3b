/* Batch probe kernels: what a product costs per position when one launch serves P positions and a
   lane reads (and decodes) each weight once for all of them. Not part of the law artifact.
   Every warp folds 256 terms per lane and position, as lane_dot does for an 8192-wide row: lane s
   takes the terms k = s mod 32 in ascending order, fma from +0, one accumulator per position, so a
   position's bytes are those of the single-position fold. The inputs are 64 vectors (positions),
   xs elements apart (8192 floats or 2048 words when packed; more to test a skewed spacing);
   warp w serves the P positions of group w mod (64 / P).
   pb_codes_pP  weights as 4-bit codes, one word of 8 codes per lane and 8 terms (the card layouts)
   pb_f32_pP    weights as binary32, already decoded (a stage's weights decoded once into scratch)
   pb_dp4a_pP   weights and inputs as signed bytes, four to a word: 64 four-way integer dot steps
                per lane and position (the exact-block form of L-5; integer sums, any order)
   At least 8 input reads are in flight before a fold step: T = 8 / P terms at a time (1 from P = 8).
   Compiled for sm_61 (dp4a). */
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64p;
#define FMA __builtin_fmaf
#define KERNEL extern "C" __attribute__((global)) void
#define DEV static inline __attribute__((device, always_inline))
#define P_ALL _Pragma("clang loop unroll(full)")
#define P_OFF _Pragma("clang loop unroll(disable)")
DEV int tid() { return (int)(__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x()); }
DEV int dp4a(int a, int b, int c) { int d; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
#define PF_W(i) ((float)(int)((cw >> (4 * (i))) & 15) - 7.5f)

KERNEL pb_nop(u32 *out) { (void)out; }

#define PB_CODES(P, T) \
KERNEL pb_codes_p##P(const float *x, const u8 *wbuf, u32 *out, int nwarps, int xs) { \
    int t = tid(), w = t >> 5, s = t & 31; \
    if (w >= nwarps) return; \
    const u32 *cwp = (const u32 *)(wbuf + (u64p)w * 4096) + s; \
    const float *xg = x + (u64p)((w % (64 / P)) * P) * (u64p)xs + s; \
    float acc[P]; \
    P_ALL for (int p = 0; p < P; p++) acc[p] = 0.0f; \
    P_OFF for (int k = 0; k < 256; k += 8) { \
        u32 cw = cwp[4 * k]; \
        P_ALL for (int i = 0; i < 8; i += T) { \
            float v[T][P]; \
            P_ALL for (int j = 0; j < T; j++) P_ALL for (int p = 0; p < P; p++) v[j][p] = xg[(u64p)p * (u64p)xs + 32 * (k + i + j)]; \
            P_ALL for (int j = 0; j < T; j++) { float wv = PF_W(i + j); P_ALL for (int p = 0; p < P; p++) acc[p] = FMA(wv, v[j][p], acc[p]); } \
        } \
    } \
    u32 o = 0; \
    P_ALL for (int p = 0; p < P; p++) o ^= __builtin_bit_cast(u32, acc[p]) * (u32)(2 * p + 1); \
    out[t] = o; \
}
PB_CODES(1, 8) PB_CODES(2, 4) PB_CODES(4, 2) PB_CODES(8, 1) PB_CODES(16, 1) PB_CODES(32, 1)

#define PB_F32(P, T) \
KERNEL pb_f32_p##P(const float *x, const u8 *wbuf, u32 *out, int nwarps, int xs) { \
    int t = tid(), w = t >> 5, s = t & 31; \
    if (w >= nwarps) return; \
    const float *wp = (const float *)(wbuf + (u64p)w * 32768) + s; \
    const float *xg = x + (u64p)((w % (64 / P)) * P) * (u64p)xs + s; \
    float acc[P]; \
    P_ALL for (int p = 0; p < P; p++) acc[p] = 0.0f; \
    P_OFF for (int k = 0; k < 256; k += T) { \
        float v[T][P], wv[T]; \
        P_ALL for (int j = 0; j < T; j++) { wv[j] = wp[32 * (k + j)]; P_ALL for (int p = 0; p < P; p++) v[j][p] = xg[(u64p)p * (u64p)xs + 32 * (k + j)]; } \
        P_ALL for (int j = 0; j < T; j++) P_ALL for (int p = 0; p < P; p++) acc[p] = FMA(wv[j], v[j][p], acc[p]); \
    } \
    u32 o = 0; \
    P_ALL for (int p = 0; p < P; p++) o ^= __builtin_bit_cast(u32, acc[p]) * (u32)(2 * p + 1); \
    out[t] = o; \
}
PB_F32(1, 8) PB_F32(2, 4) PB_F32(4, 2) PB_F32(8, 1) PB_F32(16, 1) PB_F32(32, 1)

/* xi: 64 positions of 2048 words (8192 signed bytes), xs words apart. A lane's word i is word 32 i + s. */
#define PB_DP4A(P, T) \
KERNEL pb_dp4a_p##P(const int *xi, const u8 *wbuf, u32 *out, int nwarps, int xs) { \
    int t = tid(), w = t >> 5, s = t & 31; \
    if (w >= nwarps) return; \
    const int *wp = (const int *)(wbuf + (u64p)w * 8192) + s; \
    const int *xg = xi + (u64p)((w % (64 / P)) * P) * (u64p)xs + s; \
    int acc[P]; \
    P_ALL for (int p = 0; p < P; p++) acc[p] = 0; \
    P_OFF for (int k = 0; k < 64; k += T) { \
        int v[T][P], wv[T]; \
        P_ALL for (int j = 0; j < T; j++) { wv[j] = wp[32 * (k + j)]; P_ALL for (int p = 0; p < P; p++) v[j][p] = xg[(u64p)p * (u64p)xs + 32 * (k + j)]; } \
        P_ALL for (int j = 0; j < T; j++) P_ALL for (int p = 0; p < P; p++) acc[p] = dp4a(wv[j], v[j][p], acc[p]); \
    } \
    u32 o = 0; \
    P_ALL for (int p = 0; p < P; p++) o ^= (u32)acc[p] * (u32)(2 * p + 1); \
    out[t] = o; \
}
PB_DP4A(1, 8) PB_DP4A(2, 4) PB_DP4A(4, 2) PB_DP4A(8, 1) PB_DP4A(16, 1) PB_DP4A(32, 1)
