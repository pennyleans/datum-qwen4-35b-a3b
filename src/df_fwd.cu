/* Datum card forward pass: the device kernels of one Qwen4 (qwen4exp) step. clang compiles this
   file to PTX (build_ptx.sh); ptx/df_fwd.ptx is the artifact a card runs. Each kernel does the same
   operations in the same order as the CPU pass (df_model.c), so the bytes are the same.
   All state stays on the card: the host queues the launches of a step and waits once.

   Reductions (L-4): one warp per output, lane s holds stripe s, the tree is five warp shuffles.
   A lane writes only elements of its own stripe, and reads nothing another lane of its warp
   writes in the same launch. The host emulation (df_fwd_emu.cpp) runs the lanes of a warp side
   by side between warp operations and the warps one after another. */
#include "df_dev.h"
#include "df_fwd.h"

typedef unsigned long long u64;
#ifdef DF_EXPERT_TIER
#ifdef DF_SM80
#ifdef DF_TIER_PIPE
#include "df_tier.h"
#else
KERNEL_M k_tier_v1_m(void) {}
#endif
#else
#include "df_tier.cuh"
#endif
#define EXPERT_POS(b, e) ((b)->aux ? ((const int *)(b)->aux)[e] : (e))
#else
#define EXPERT_POS(b, e) (e)
#endif
#define CF(p) ((const float *)(p))
#define MF(p) ((float *)(p))
#define MI(p) ((int *)(p))
#define SQRT __builtin_sqrtf

/* Prefill launches (kernels named _b) hold nslot positions in order, `per` threads each. The
   buffers, job tables and step integers of position b of a launch are those of its first position
   moved by b * slab bytes (df_card.c lays them out so); weights and caches are shared. Each runs
   the body of its decode kernel, so a position's bytes do not depend on how many share a launch. */
#define SLOT_ARGS int per, int nslot, u64 slab
#define SLOT_OPEN int t = tid(), sb = t / per; if (sb >= nslot) return; t -= sb * per; const u64 so = (u64)sb * slab; (void)so
#define AT(T, p) ((T)((u64)(p) + so))
/* The same, warp-interleaved: warp w of the launch serves slot w mod nslot, as that slot's warp
   w / nslot, so the slots' warps on one row of shared weights run side by side and the rows are
   read from memory once (L1, L2) for all slots. Only for bodies with no block-wide work. */
#define SLOT_OPEN_W int t = tid(), sb = (t >> 5) % nslot; t = (t >> 5) / nslot * 32 + (t & 31); if (t >= per) return; const u64 so = (u64)sb * slab; (void)so
/* The same a block of 32 warps at a time: block k of the launch serves slot k mod nslot, as that slot's
   block k / nslot, for bodies with block-wide work (`per` a multiple of 1024). */
#define SLOT_OPEN_B int t = tid(), sb = (t >> 10) % nslot; t = (t >> 10) / nslot * 1024 + (t & 1023); if (t >= per) return; const u64 so = (u64)sb * slab; (void)so
/* Tensor-core launches (kernels named _m) serve the coded products of a prefill pass, a warp per
   (16 outputs, 32 positions): `per` threads for every 32 positions. AT_I is an address of the pass's
   first slot moved to slot i. */
#define PASS_ARGS int per, int nslot, u64 slab
#define AT_I(T, p, i) ((T)((u64)(p) + (u64)(i) * slab))
#define LOOP1 _Pragma("clang loop unroll(disable)")
#if defined(__clang__)
#define UNROLL_ALL _Pragma("clang loop unroll(full)")
#else
#define UNROLL_ALL
#endif

#ifdef DF_EMU
float df_emu_sync(float v, int s, int op);
float df_emu_get(float v, int s, int src);
DEV float wsum(float v, int s) { return df_emu_sync(v, s, 0); }
DEV float wmax(float v, int s) { return df_emu_sync(v, s, 1); }
DEV float wget(float v, int s, int src) { return df_emu_get(v, s, src); }
/* WALL names a value every lane holds; WAT(name, v, src) is that value in lane src. On a card each
   WAT is a shuffle of the whole warp, so every lane must reach it (never under a lane's own
   condition, `c ? WAT : 0` included); the emulation parks a lane once at WALL and hands it all 32
   values, and does not see a lane that skips one. */
void df_emu_all(float v, int s, float *all);
/* A warp's 4 KiB of shared memory and the point where every lane has written it (df_emu_wib: the
   running warp's place in its block; the lanes park). */
static float df_emu_sm[32][1024];
static int df_emu_wib;
#define SM_WARP() df_emu_sm[df_emu_wib]
#define WSYNC() ((void)df_emu_sync(0.0f, s, 5))
/* 32 words shared by a block of 32 warps and the point where all its threads have arrived or
   returned (the emulation parks a warp there until the block's other warps have come). */
static float df_emu_sb[32];
#define SM_BLOCK() df_emu_sb
#define BSYNC() ((void)df_emu_sync(0.0f, s, 6))
#define WALL(name, v) float name##_all[32]; df_emu_all(v, s, name##_all)
#define WAT(name, v, src) (name##_all[(src) & 31])
#else
#define WALL(name, v) do { } while (0)
#define WAT(name, v, src) wget(v, s, src)
/* 4 KiB of shared memory for each warp of a block of at most 256 threads. */
DEV float *sm_warp(void) { static __attribute__((shared)) float sm[8 * 1024]; return sm + 1024 * (__nvvm_read_ptx_sreg_tid_x() >> 5); }
#define SM_WARP() sm_warp()
#define WSYNC() __nvvm_bar_warp_sync(0xffffffffu)
DEV float *sm_block(void) { static __attribute__((shared)) float sb[32]; return sb; }
#define SM_BLOCK() sm_block()
#define BSYNC() __nvvm_barrier_sync(0)
/* The value v of lane src (a move between lanes, no arithmetic). */
DEV float wget(float v, int s, int src) { (void)s; return __nvvm_shfl_sync_idx_f32(0xffffffffu, v, src, 31); }
#define SHFL(v, h) __nvvm_shfl_sync_bfly_f32(0xffffffffu, v, h, 31)
/* Every lane returns the same sum: p[j] + p[j ^ h] is the same value in both lanes of a pair. */
DEV float wsum(float v, int s) {
    (void)s;
    v = v + SHFL(v, 16); v = v + SHFL(v, 8); v = v + SHFL(v, 4); v = v + SHFL(v, 2); v = v + SHFL(v, 1);
    return v;
}
/* Largest value of the warp. Two zeros of different sign may leave lanes with different signs;
   the only use is x - max under exp, where the sign of a zero does not reach a result. */
DEV float wmax(float v, int s) {
    (void)s;
    for (int h = 16; h >= 1; h >>= 1) { float o = SHFL(v, h); v = o > v ? o : v; }
    return v;
}
#endif

/* The L-4 tree over 32 partial sums a lane holds in registers (tree32a, unrolled). */
DEV float tree32r(const float *p) {
    float q[32];
    UNROLL_ALL for (int j = 0; j < 32; j++) q[j] = p[j];
    UNROLL_ALL for (int h = 16; h >= 1; h >>= 1) UNROLL_ALL for (int j = 0; j < h; j++) q[j] = q[j] + q[j + h];
    return q[0];
}
/* n L-4 trees of a warp at once (n <= 32), without shuffles: lane s holds partial s of n sums (v[d]
   for sum d); lane s < n leaves with the tree of sum s. Each lane writes its n partials to the warp's
   shared memory and reads the 32 of its own sum back; partial st of sum d sits at word
   32 st + (d + st) mod 32, so no two lanes meet in a bank either way. */
DEV float trees32(const float *v, int n, int s) {
    float *sm = SM_WARP(), p[32];
    UNROLL_ALL for (int d = 0; d < n; d++) sm[32 * s + ((d + s) & 31)] = v[d];
    WSYNC();
    UNROLL_ALL for (int st = 0; st < 32; st++) p[st] = sm[32 * st + ((s + st) & 31)];
    WSYNC();
    return tree32r(p);
}
/* a > b for b >= +0, by integer compare on the bits: the same truth table as the float compare
   (false for a NaN), and no max instruction for the PTX compiler to reach for. */
DEV int gt_nn(float a, float b) {
    int ia = (int)__builtin_bit_cast(u32, a);
    return ia > (int)__builtin_bit_cast(u32, b) && ia <= 0x7F800000;
}

/* ---- L-6 functions, as df_math.c ---- */
DEV float sigmoid1(float x) { return 1.0f / (1.0f + exp1(-x)); }
DEV float silu1(float x) { return x / (1.0f + exp1(-x)); }
DEV float log1p01(float t) {
    if (t < 0x1p-12f) return FMA(-0.5f * t, t, t);
    float u = 1.0f + t;
    float c = t - (u - 1.0f);
    float v = u;
    int k = 0;
    if (v > 0x1.6a09e6p+0f) { v = v * 0.5f; k = 1; }
    float f = v - 1.0f;
    float s = f / (2.0f + f);
    float z = s * s, w = z * z;
    float t1 = w * (0x1.999c26p-2f + w * 0x1.f13c4cp-3f);
    float t2 = z * (0x1.555554p-1f + w * 0x1.23d3dcp-2f);
    float r = t2 + t1;
    float hfsq = (0.5f * f) * f;
    float lo = (float)k * 0x1.2fefa2p-17f + c / u;
    float hi = (float)k * 0x1.62e3p-1f;
    return hi - ((hfsq - (s * (hfsq + r) + lo)) - f);
}
DEV float softplus1(float x) {
    float a = x < 0.0f ? -x : x;
    float l = log1p01(exp1(-a));
    return x > 0.0f ? x + l : l;
}
DEV float signed_sqrt1(float s, float floor_) {
    float a = s < 0.0f ? -s : s;
    float r = SQRT(gt_nn(a, floor_) ? a : floor_);
    return s < 0.0f ? -r : (s > 0.0f ? r : 0.0f);
}

/* ---- stripe s of the product of one stored row with x: the elements k = s mod 32, ascending ---- */
DEV u32 ld32(const u8 *p) { return *(const u32 *)p; }     /* blocks start at multiples of 4 bytes */
/* 16 bytes at a multiple of 16 that no thread writes during the launch, in one read (ld.global.nc.v4):
   the backend may split a plain vector read into four, each a pass over eight cache lines for a warp */
#ifdef DF_EMU
DEV v4u ld16(const u8 *p) { return *(const v4u *)p; }
#else
typedef unsigned int u4e __attribute__((ext_vector_type(4)));
DEV v4u ld16(const u8 *p) { const u4e v = __nvvm_ldg_ui4((const u4e *)p); const v4u r = {v.x, v.y, v.z, v.w}; return r; }
#endif
/* binary16 to binary32, the normal numbers in one branch: the same bits half_to_f32 gives. */
DEV float half_f(u32 h) {
    if (((h >> 10) & 31) - 1u < 30u) return bits_f32(((h & 0x8000u) << 16) | (((h & 0x7FFFu) << 13) + 0x38000000u));
    return half_to_f32(h);
}

/* A stripe's chain, eight terms at a time: the eight weights and inputs are read and decoded first,
   then folded into acc in ascending order. The operations and their order are those of the plain
   loop; only reads that no fold depends on come earlier, so the fold is the one dependent chain.
   W and X are expressions of the term index k. */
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
/* The same with 64 terms read ahead, for products of few long rows: with few warps on the card
   nothing else hides the time a read takes, so more reads are put in flight per fold. */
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
/* Stripe s of a row held as binary32, BF16 or binary16 against x: the float form (L-4). */
DEV float lane_dot(int type, const u8 *row, const float *x, int n, int s, int deep) {
    float acc = 0.0f;
    const float *xs = x + s;
    if (type == 0) {                                        /* F32 */
        const float *w = (const float *)row + s;
        FOLD(acc, (n - s + 31) / 32, w[32 * k], xs[32 * k]);
    } else if (type == 30) {                                /* BF16 */
        const unsigned short *w = (const unsigned short *)row + s;
        FOLD(acc, (n - s + 31) / 32, bits_f32((u32)w[32 * k] << 16), xs[32 * k]);
    } else if (type == 1) {                                 /* F16 */
        for (int k = s; k < n; k += 32) acc = FMA(half_to_f32(rd16(row + 2 * k)), x[k], acc);
    }
    return acc;
}

/* ---- L-5 (edition 2): stripe s of a coded row against the activation codes ----
   Term k of a row is its k-th run of 32 elements; lane s takes the terms k = s mod 32 in ascending
   order. A term is an integer sum (exact, any order: four-way byte dot steps), then one fused step,
   or two for the K types with an offset.
   The codes of an input vector of n elements (k_act32 writes them): n signed bytes, then n / 32
   scales as binary32, then n / 32 sums of the codes of each run as int.
   Card layouts, a run of 32 weights at a time (df_card.c relays the file's blocks when it uploads):
   4 low bits of each code in 16 bytes, byte i holding element i in its low half and element 16 + i
   in its high half (the file's own layout for IQ4_XS). So word c of a run pairs with words c and
   4 + c of the activation codes.
   IQ4_XS, 136 bytes per 256: the file's block. Code values come from a table of 256 entries: for a
   byte, the value of its low code in bits 0..7 and of its high code in bits 32..39.
   Q4_K, 144: the file's 16 header bytes, then 8 runs of 16 bytes.
   Q5_K, 176: header, 8 runs of 16 bytes, then a word per run with the fifth bit of element e at bit e.
   Q6_K, 224: 8 runs of 16 bytes, then 8 bytes per run with the two high bits of element e at bits
   2e and 2e + 1, the 16 scale bytes, d as binary32 (the value the half conversion gives), 12 unused.
   Q8_0: the 32 code bytes of a block together; block scales as binary32 in a table (ws). */
#ifdef DF_EMU
DEV int dp4(u32 a, u32 b, int acc) {
    for (int i = 0; i < 4; i++) acc += (int)(i8)(u8)(a >> (8 * i)) * (int)(i8)(u8)(b >> (8 * i));
    return acc;
}
#else
/* acc + the sum of the four products of signed bytes */
DEV int dp4(u32 a, u32 b, int acc) { int d; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(acc)); return d; }
#endif
/* bits 0..3 of x to bit 0 of bytes 0..3; the four 2-bit fields of a byte to the low bits of bytes 0..3 */
DEV u32 spread4(u32 x) { return (x * 0x00204081u) & 0x01010101u; }
DEV u32 spread2(u32 v) { return (v | (v << 6) | (v << 12) | (v << 18)) & 0x03030303u; }
/* each byte, a code 0..63, minus 32 as a signed byte */
DEV u32 minus32(u32 x) { return ((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u; }

#ifdef DF_PACKED
/* Each selector nibble copies a byte when below 8 and repeats its sign
   bit otherwise. Both halves of the IQ4 table fit in seven bits after
   removing the sign. A third permutation restores that bit. */
DEV u32 iq4_perm(u32 a, u32 b, u32 sel) {
#ifdef DF_EMU
    const u64 data = ((u64)b << 32) | a;
    u32 out = 0;
    for (int j = 0; j < 4; j++) {
        const u32 n = (sel >> (4 * j)) & 15u;
        const u32 v = (u32)(data >> (8 * (n & 7u))) & 255u;
        out |= (n < 8 ? v : (v & 128u ? 255u : 0u)) << (8 * j);
    }
    return out;
#else
    u32 out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
#endif
}
DEV u32 iq4_four(u32 n) {
    const u32 neg = iq4_perm(0x3F2D1801u, 0x766A5D4Fu, n);
    const u32 pos = iq4_perm(0x26190D01u, 0x71594535u, n ^ 0x8888u);
    const u32 sign = iq4_perm(0x01010101u, 0x01010101u, n) << 7;
    return neg | pos | sign;
}
DEV void iq4_word(u32 w, u32 *A, u32 *B) {
    const u32 x = iq4_four(w), y = iq4_four(w >> 16);
    *A = iq4_perm(x, y, 0x6420u);
    *B = iq4_perm(x, y, 0x7531u);
}
#else
/* The IQ4_XS code values of the four low codes (A) and the four high codes (B) of the bytes of w,
   as signed bytes in place: -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113, eight to a
   register. (A table of 256 entries gave the same a byte at a time, at the cost of a scattered load a byte:
   measured on the 3090 Ti: decode 122 to 124.6 tok/s.) */
DEV u32 iq4_val(u32 n) { const u64 v = n & 8 ? 0x7159453526190D01ull : 0xF6EADDCFBFAD9881ull; return (u32)(v >> (8 * (n & 7))) & 255u; }
DEV void iq4_word(u32 w, u32 *A, u32 *B) {
    u32 a = 0, b = 0;
    UNROLL_ALL for (int i = 0; i < 4; i++) { a |= iq4_val((w >> (8 * i)) & 15) << (8 * i); b |= iq4_val((w >> (8 * i + 4)) & 15) << (8 * i); }
    *A = a; *B = b;
}
#endif

/* Where block b's header and its run of place j lie in an IQ4_XS row (blocks of 136 bytes, the
   header 8). pl 0: block by block. pl = the row's count of blocks: place by place, the headers of
   all blocks, then the runs of place 0 of every block, of place 1, ... The tree of L-4 takes a row's
   runs place by place, so a pass's tile kernels then read next what lies next; the row's bytes and
   length are the same. Only the experts' gate and up rows are stored so (measured on the 3090 Ti:
   rows of 512 inputs gain nothing, and a kernel that carries the choice unused loses). */
DEV const u8 *iq4_hd(const u8 *row, int pl, int b) { return row + (pl ? 8 : 136) * b; }
DEV const u8 *iq4_run(const u8 *row, int pl, int b, int j) { return pl ? row + 8 * pl + 16 * (pl * j + b) : row + 136 * b + 8 + 16 * j; }
/* The weights of one run as eight words of signed bytes (A[c] holds elements 4c .. 4c + 3, B[c]
   elements 16 + 4c ..), the integer scales of its two halves, its offset code and its two binary32
   scales. j is the run's place in its 256 block. */
/* The base-4 forms of two values u in 0 .. 242 held at bits 0 and 16: digit i of u in base 3 at
   bits 2i of each half. With q_i = u / 3^i the form is u + q1 + 4 q2 + 16 q3 + 64 q4 (digit i is
   q_i - 3 q_(i+1)). Each quotient is a multiply and a shift, exact for u <= 242; a product is under
   2^16 in its half, and the masks drop what the high half's product leaves in bits 7..15. */
DEV u32 pt5_pair(u32 x) {
    const u32 q1 = (x * 171u >> 9) & 0x007F007Fu, q2 = (x * 57u >> 9) & 0x001F001Fu;
    const u32 q3 = (x * 19u >> 9) & 0x000F000Fu, q4 = (q2 * 57u >> 9) & 0x00030003u;
    return x + q1 + 4 * q2 + 16 * q3 + 64 * q4;
}
/* The base-4 forms of the four PT5 bytes of w: bytes 0 and 2 in *e, 1 and 3 in *o, 16 bits apart.
   A canonical byte (df_gt_check) is -121 .. +121, so byte ^ 0x80 is 7 .. 249 and taking 7 off it
   borrows from no other byte. */
DEV void pt5_four(u32 w, u32 *e, u32 *o) {
    const u32 u = (w ^ 0x80808080u) - 0x07070707u;
    *e = pt5_pair(u & 0x00FF00FFu); *o = pt5_pair(u >> 8 & 0x00FF00FFu);
}
/* Bytes p .. p + 3 of the words a, b at p mod 4 = s (bytes 0..3 of a, then of b). */
DEV u32 bytes_at(u32 a, u32 b, int s) { return (u32)(((u64)b << 32 | a) >> (8 * s)); }
/* Bits 2 o .. 2 o + 63 of the 96 bits top:mid:lo, o at most 4: two funnel shifts, no branch on o. */
DEV u64 gt_window(u32 lo, u32 mid, u32 top, int o) {
    return (u64)(u32)(((u64)top << 32 | mid) >> (2 * o)) << 32 | (u32)(((u64)mid << 32 | lo) >> (2 * o));
}
/* Edition 3 (L-2b): the 32 trits of run j of a PT5 plane q (52 bytes, five trits a byte, weight i
   in trit i mod 5 of byte i / 5) as base-4 digits t + 1, two bits each, element e at bits 2e. The
   run starts at trit o = 32 j mod 5 of byte 32 j / 5 and reaches at most 7 bytes on: byte 51 is the
   plane's last for j = 7. */
DEV u64 gt_run(const u8 *q, int j) {
    const int p0 = 32 * j / 5, o = 32 * j - 5 * p0, s = p0 & 3;
    const u32 *w = (const u32 *)(q + p0 - s);           /* planes start at multiples of 4 bytes */
    /* in the plane: j = 7 reads bytes 44..51 in two words; s != 0 (j 1, 3, 4, 6) reads three, at most to
       byte 47. Keep the guard on w[2]: for j = 7 it would be bytes 52..55, past a GT1_XS block or the tensor. */
    const u32 w0 = w[0], w1 = w[1], w2 = s ? w[2] : 0;
    u32 e0, o0, e1, o1;
    pt5_four(bytes_at(w0, w1, s), &e0, &o0);
    pt5_four(bytes_at(w1, w2, s), &e1, &o1);
    const u32 lo = (e0 & 1023) | (o0 & 1023) << 10 | (e0 >> 16) << 20 | (o0 >> 16) << 30;
    const u32 mid = (o0 >> 16) >> 2 | (e1 & 1023) << 8 | (o1 & 1023) << 18 | (e1 >> 16) << 28;
    const u32 top = (e1 >> 16) >> 4 | (o1 >> 16) << 6;
    return gt_window(lo, mid, top, o);
}
/* The base-4 form of every PT5 byte, by the byte as stored: digit i of u = (byte ^ 0x80) - 7 in base 3 at bits
   2i, u + q1 + 4 q2 + 16 q3 + 64 q4 with q_i = u / 3^i, what pt5_pair gives a canonical byte (-121 .. +121,
   df_gt_check); the bytes no canonical plane holds get 0. */
#define GT_F5(u) ((u) + (u) / 3 + 4 * ((u) / 9) + 16 * ((u) / 27) + 64 * ((u) / 81))
#define GT_FB(b) ((((b) ^ 0x80) - 7) < 0 || (((b) ^ 0x80) - 7) > 242 ? 0u : (u32)GT_F5(((b) ^ 0x80) - 7))
#define GT_F4(b) GT_FB(b), GT_FB((b) + 1), GT_FB((b) + 2), GT_FB((b) + 3)
#define GT_F16(b) GT_F4(b), GT_F4((b) + 4), GT_F4((b) + 8), GT_F4((b) + 12)
#define GT_F64(b) GT_F16(b), GT_F16((b) + 16), GT_F16((b) + 32), GT_F16((b) + 48)
#ifdef DF_EMU
static const u32 gt_f5[256] = {GT_F64(0), GT_F64(64), GT_F64(128), GT_F64(192)};
/* the emulation reads the table where it lies */
DEV const u32 *gt_tab(void) { return gt_f5; }
DEV void gt_tab_fill(void) { }
#else
static __attribute__((device)) const u32 gt_f5[256] __attribute__((aligned(16))) = {GT_F64(0), GT_F64(64), GT_F64(128), GT_F64(192)};
/* A block's copy in shared memory: a warp's 32 reads of it take a few passes, against some 70 integer
   operations a run of pt5_four's multiplies. */
DEV u32 *gt_tab(void) { static __attribute__((shared)) u32 t[256] __attribute__((aligned(16))); return t; }
/* Every thread of the block comes here before any thread reads gt_tab. */
DEV void gt_tab_fill(void) {
    const int n = (int)__nvvm_read_ptx_sreg_ntid_x();
    for (int i = (int)__nvvm_read_ptx_sreg_tid_x(); i < 64; i += n) ((v4u *)gt_tab())[i] = ld16((const u8 *)gt_f5 + 16 * i);
    __nvvm_barrier_sync(0);
}
#endif
/* gt_run with the base-4 forms from the table: the same 64 bits for a canonical plane. */
DEV u64 gt_run_t(const u8 *q, int j) {
    const u32 *tab = gt_tab();
    const int p0 = 32 * j / 5, o = 32 * j - 5 * p0, s = p0 & 3;
    const u32 *w = (const u32 *)(q + p0 - s);
    const u32 w0 = w[0], w1 = w[1], w2 = s ? w[2] : 0;      /* gt_run's guard */
    const u32 b0 = bytes_at(w0, w1, s), b1 = bytes_at(w1, w2, s);
    u32 f[8];
    UNROLL_ALL for (int m = 0; m < 4; m++) { f[m] = tab[b0 >> (8 * m) & 255]; f[m + 4] = tab[b1 >> (8 * m) & 255]; }
    const u32 lo = f[0] | f[1] << 10 | f[2] << 20 | f[3] << 30, mid = f[3] >> 2 | f[4] << 8 | f[5] << 18 | f[6] << 28;
    return gt_window(lo, mid, f[6] >> 4 | f[7] << 6, o);
}
/* Signed bytes v - k from bytes v >= 0 of at most 8, k = 1 or 4: no borrow crosses a byte. */
DEV u32 minus_k(u32 x, u32 k) { return ((x | 0x80808080u) - k * 0x01010101u) ^ 0x80808080u; }
/* Bytes of a (0..3) and b (4..7) picked by the nibbles of sel, each below 8 (PTX prmt.b32, default mode). */
DEV u32 prmt(u32 a, u32 b, u32 sel) {
#ifdef DF_EMU
    const u64 data = ((u64)b << 32) | a;
    u32 out = 0;
    for (int j = 0; j < 4; j++) out |= (u32)(data >> (8 * ((sel >> (4 * j)) & 7u)) & 255u) << (8 * j);
    return out;
#else
    u32 out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
#endif
}
/* Sixteen 2-bit digits (digit 4c + i at bits 8c + 2i of h) as four words of bytes, word c digits 4c .. 4c + 3:
   what spread2 gives a byte at a time, here as four masks and a transpose of 4 by 4 bytes. */
DEV void digits16(u32 h, u32 *w) {
    const u32 d0 = h & 0x03030303u, d1 = h >> 2 & 0x03030303u, d2 = h >> 4 & 0x03030303u, d3 = h >> 6 & 0x03030303u;
    const u32 a = prmt(d0, d1, 0x5140u), b = prmt(d0, d1, 0x7362u), c = prmt(d2, d3, 0x5140u), d = prmt(d2, d3, 0x7362u);
    w[0] = prmt(a, c, 0x5410u); w[1] = prmt(a, c, 0x7632u); w[2] = prmt(b, d, 0x5410u); w[3] = prmt(b, d, 0x7632u);
}
#if defined(DF_TIER_NIBBLE) && !defined(DF_SM80)
/* Each canonical PT5 byte expands to five nibbles. Merge a pair of
   planes while the digits are still packed. No digit exceeds 2+3*2. */
#define GT_N5(x) (((x)&3) | (((x)&12)<<2) | (((x)&48)<<4) | (((x)&192)<<6) | (((x)&768)<<8))
#define GT_N4(b) GT_N5(GT_FB(b)),GT_N5(GT_FB((b)+1)),GT_N5(GT_FB((b)+2)),GT_N5(GT_FB((b)+3))
#define GT_N16(b) GT_N4(b),GT_N4((b)+4),GT_N4((b)+8),GT_N4((b)+12)
#define GT_N64(b) GT_N16(b),GT_N16((b)+16),GT_N16((b)+32),GT_N16((b)+48)
#ifdef DF_EMU
static const u32 gt_n5[256] = {GT_N64(0),GT_N64(64),GT_N64(128),GT_N64(192)};
#else
static __attribute__((device)) const u32 gt_n5[256] __attribute__((aligned(16))) = {GT_N64(0),GT_N64(64),GT_N64(128),GT_N64(192)};
DEV void gt_tab_fill4(void) {
    const int n = (int)__nvvm_read_ptx_sreg_ntid_x();
    for (int i = (int)__nvvm_read_ptx_sreg_tid_x(); i < 64; i += n) ((v4u *)gt_tab())[i] = ld16((const u8 *)gt_n5 + 16 * i);
    __nvvm_barrier_sync(0);
}
#endif
DEV void gt_plane_bytes(const u8 *q, int p, u32 *b) {
    const int s = p & 3;
    const u32 *w = (const u32 *)(q + p - s);
    const u32 w0 = w[0], w1 = w[1], w2 = s ? w[2] : 0;
    b[0] = bytes_at(w0, w1, s); b[1] = bytes_at(w1, w2, s);
}
DEV void gt_pair32(const u8 *blk, int j, u32 *A, u32 *B) {
#ifdef DF_EMU
    const u32 *tab = gt_n5;
#else
    const u32 *tab = gt_tab();
#endif
    const int p = 32 * j / 5, o = 32 * j - 5 * p;
    u32 lo[2], hi[2], f[8];
    gt_plane_bytes(blk + 12, p, lo); gt_plane_bytes(blk + 64, p, hi);
    UNROLL_ALL for (int k = 0; k < 8; ++k) {
        const int s = (k & 3) * 8;
        f[k] = tab[lo[k/4] >> s & 255] + 3 * tab[hi[k/4] >> s & 255];
    }
    const u32 words[5] = {f[0] | f[1] << 20, f[1] >> 12 | f[2] << 8 | f[3] << 28,
                          f[3] >> 4 | f[4] << 16, f[4] >> 16 | f[5] << 4 | f[6] << 24,
                          f[6] >> 8 | f[7] << 12};
    UNROLL_ALL for (int i = 0; i < 4; ++i) {
        const u32 w = (u32)(((u64)words[i+1] << 32 | words[i]) >> (4 * o));
        const u32 a = w & 0x0f0f0f0fu, b = (w >> 4) & 0x0f0f0f0fu;
        u32 *out = i < 2 ? A : B;
        out[2 * (i&1)] = prmt(a, b, 0x5140u);
        out[2 * (i&1) + 1] = prmt(a, b, 0x7362u);
    }
}
#endif
/* The words of run j of a GT1_XS or GT2_XS block as digits: t + 1 (GT1_XS, 0..2) or 3 t_hi + t_lo + 4
   (GT2_XS, 0..8), the weights plus 1 or 4; run_term takes 1 or 4 times the run's sum of codes (L-5) off
   the integer. */
DEV void gt_digits(int type, const u8 *blk, int j, u32 *A, u32 *B, int tab) {
#if defined(DF_TIER_NIBBLE) && !defined(DF_SM80)
    if (type == 1002 && tab == 2) { gt_pair32(blk, j, A, B); return; }
#endif
    const u64 lo = tab ? gt_run_t(blk + 12, j) : gt_run(blk + 12, j);
    digits16((u32)lo, A); digits16((u32)(lo >> 32), B);
    if (type == 1002) {
        const u64 hi = tab ? gt_run_t(blk + 64, j) : gt_run(blk + 64, j);
        u32 ha[4], hb[4];
        digits16((u32)hi, ha); digits16((u32)(hi >> 32), hb);
        UNROLL_ALL for (int c = 0; c < 4; c++) { A[c] += 3 * ha[c]; B[c] += 3 * hb[c]; }
    }
}
/* For the tensor-core words: plane bytes p and p + 1 (A) and q and q + 1 (B) of a PT5 plane, a byte each.
   A word's four trits start at trit o of its first byte and end in that byte or the next; the next
   byte is still in the plane (the last word's trits 252..255 start in byte 50 of 52). */
DEV u32 gt_bytes(const u8 *pl, int p, int q) { return (u32)pl[p] | (u32)pl[p + 1] << 8 | (u32)pl[q] << 16 | (u32)pl[q + 1] << 24; }
/* The base-4 digits t + 1 of the word's trits, oa .. oa + 3 of bytes p, p + 1 (*a) and ob .. ob + 3
   of q, q + 1 (*b), as bytes 0..3: the same digits gt_run lays out, four at a time. */
DEV void gt_four(u32 w, int oa, int ob, u32 *a, u32 *b) {
    u32 e, o;
    pt5_four(w, &e, &o);
    *a = spread2(((e & 1023) | (o & 1023) << 10) >> (2 * oa) & 255);
    *b = spread2(((e >> 16) | (o >> 16) << 10) >> (2 * ob) & 255);
}
typedef float w_t;
#define W_HALF(h) half_f(h)
typedef struct { u32 A[4], B[4]; int sa, sb, mn; w_t dw, dmin; } run_t;
DEV void run_load(int type, const u8 *row, const float *ws, int pl, int k, int j, run_t *R, int tab = 0) {
    const int b = k >> 3;
    R->mn = 0; R->dmin = 0;
    if (type == 8) {
        const v4u wa = ld16(row + 32 * k), wb = ld16(row + 32 * k + 16);
        UNROLL_ALL for (int c = 0; c < 4; c++) { R->A[c] = wa[c]; R->B[c] = wb[c]; }
        R->sa = R->sb = 1; R->dw = ((const w_t *)ws)[k];
    } else if (type == 23) {
        const u64 hd = *(const u64 *)iq4_hd(row, pl, b);        /* headers and runs start at multiples of 8 bytes */
        const u32 h = (u32)hd, sl = (u32)(hd >> 32), sh = h >> 16;
        const u64 *cp = (const u64 *)iq4_run(row, pl, b, j);
        const u64 c0 = cp[0], c1 = cp[1];
        UNROLL_ALL for (int c = 0; c < 4; c++) {
            const u32 w = c < 2 ? (u32)(c0 >> (32 * c)) : (u32)(c1 >> (32 * (c - 2)));
            iq4_word(w, &R->A[c], &R->B[c]);
        }
        R->sa = R->sb = (int)(((sl >> (4 * j)) & 15) | (((sh >> (2 * j)) & 3) << 4)) - 32;
        R->dw = W_HALF(h & 65535);
    } else if (type == 12 || type == 13) {
        const u8 *blk = row + (type == 13 ? 176 : 144) * b;
        const v4u hd = ld16(blk);               /* blocks start at multiples of 16 bytes */
        const u32 h = hd[0], pa = hd[1], pb = hd[2], pc = hd[3];
        const v4u cw = ld16(blk + 16 + 16 * j);
        const u32 hb = type == 13 ? ld32(blk + 144 + 4 * j) : 0;
        UNROLL_ALL for (int c = 0; c < 4; c++) {
            const u32 w = cw[c];
            u32 A = w & 0x0F0F0F0Fu, B = (w >> 4) & 0x0F0F0F0Fu;
            if (type == 13) { A |= spread4((hb >> (4 * c)) & 15) << 4; B |= spread4((hb >> (16 + 4 * c)) & 15) << 4; }
            R->A[c] = A; R->B[c] = B;
        }
        R->sa = R->sb = q4k_sc(pa, pc, j); R->mn = q4k_mn(pb, pc, j);
        R->dw = W_HALF(h & 65535); R->dmin = W_HALF(h >> 16);
    } else if (type == 1001 || type == 1002) {          /* edition 3: s = ls * sum(w * q), the same integer as df_int_block */
        const u8 *blk = row + (type == 1002 ? 116 : 64) * b;
        gt_digits(type, blk, j, R->A, R->B, tab);
        R->sa = R->sb = (int)(i8)blk[4 + j];
        R->dw = W_HALF(ld32(blk) & 65535);
    } else {                                            /* 14 */
        const u8 *blk = row + 224 * b;                  /* blocks start at multiples of 16 bytes */
        const v4u cw = ld16(blk + 16 * j);
        const u64 hw = *(const u64 *)(blk + 128 + 8 * j);
        const u32 scw = ld32(blk + 192 + 4 * (j >> 1)) >> (16 * (j & 1));
        UNROLL_ALL for (int c = 0; c < 4; c++) {
            const u32 w = cw[c];
            R->A[c] = minus32((w & 0x0F0F0F0Fu) | (spread2((u32)(hw >> (8 * c)) & 255) << 4));
            R->B[c] = minus32(((w >> 4) & 0x0F0F0F0Fu) | (spread2((u32)(hw >> (32 + 8 * c)) & 255) << 4));
        }
        R->sa = (int)(i8)(u8)scw; R->sb = (int)(i8)(u8)(scw >> 8);
        R->dw = *(const w_t *)(blk + 208);
    }
}
/* Term k of the row against the codes xq of one input vector, folded into acc. */
DEV float run_term(int type, const run_t *R, const u8 *xq, int n, int k, float acc) {
    const v4u qa = ld16(xq + 32 * k), qb = ld16(xq + 32 * k + 16);
    const float fx = ((const float *)(xq + n))[k];
    int ta = 0, tb = 0;
    UNROLL_ALL for (int c = 0; c < 4; c++) { ta = dp4(R->A[c], qa[c], ta); tb = dp4(R->B[c], qb[c], tb); }
    /* GT digits (gt_digits): sa = sb, so sa ta + sb tb is sa (ta + tb), and the weights' sum is the digits'
       less 1 or 4 times the sum of the codes */
    if (type == 1001 || type == 1002) { ta += tb - (type == 1002 ? 4 : 1) * ((const int *)(xq + n + 4 * (n / 32)))[k]; tb = 0; }
    acc = FMA((float)(R->sa * ta + R->sb * tb), R->dw * fx, acc);
    if (type == 12 || type == 13) acc = FMA(-(float)(R->mn * ((const int *)(xq + n + 4 * (n / 32)))[k]), R->dmin * fx, acc);
    return acc;
}
/* Stripe s of a coded row against the codes xq of one input vector. */
DEV float lane_runs(int type, const u8 *row, const float *ws, int pl, const u8 *xq, int n, int s, int tab) {
    const int nt = n / 32, j = s & 7;                      /* a lane's runs all have the same place j in their 256 block */
    float acc = 0.0f;
    for (int k = s; k < nt; k += 32) {
        run_t R;
        run_load(type, row, ws, pl, k, j, &R, tab);
        acc = run_term(type, &R, xq, n, k, acc);
    }
    return acc;
}
/* GT1_XS and GT2_XS each get a loop of their own: a kernel of the family 1001 takes both (TYPE_OF), and
   one loop for both tests the type in every run. */
DEV float lane_int(int type, const u8 *row, const float *ws, int pl, const u8 *xq, int n, int s, int tab = 0) {
    if (type == 1001) return lane_runs(1001, row, ws, pl, xq, n, s, tab);
    if (type == 1002) return lane_runs(1002, row, ws, pl, xq, n, s, tab);
    return lane_runs(type, row, ws, pl, xq, n, s, 0);
}

/* The codes of the inputs of a stage (L-5), warp per run of 32 elements, lane e its element e. A job
   with q0 >= 0 is the first of its launch group that reads its input; its runs are warps q0 .. q0 + n_in / 32. */
/* Run k of a vector of n elements, lane s holding its element v: the element's code, the run's
   scale and the sum of its codes, written to the vector's codes q (L-5). */
typedef struct { int qi; float dv, tot; } code_t;
DEV code_t act32_run(float v, u8 *q, int n, int k, int s) {
    code_t c = {0, 0.0f, 0.0f};
#if defined(DF_SM80) && defined(DF_PACKED)
    /* The unsigned magnitudes of binary32 values have the same order as
       their absolute values. Inf and NaN both sort above all finite inputs. */
    const u32 mag = __builtin_bit_cast(u32, v) & 0x7FFFFFFFu;
    u32 peak;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(peak) : "r"(mag));
    const float amax = bits_f32(peak);
    if (peak >= 0x7F800000u) c.dv = bits_f32(0x7FC00000u);
#else
    const float a = bits_f32(__builtin_bit_cast(u32, v) & 0x7FFFFFFFu);
    const float nbad = wsum(a - a == 0.0f ? 0.0f : 1.0f, s);    /* a count of small integers: exact in any order */
    const float amax = wmax(a, s);                               /* with a NaN in the run the lanes may differ; nbad decides then */
    if (nbad > 0.0f) c.dv = bits_f32(0x7FC00000u);
#endif
    else if (!(amax < 0x1p-100f)) {
        const float inv = 127.0f / amax;
        float r = rne(v * inv);
        c.dv = amax / 127.0f;
        if (r > 127.0f) r = 127.0f;
        if (r < -127.0f) r = -127.0f;
        c.qi = (int)r;
    }
    q[32 * k + s] = (u8)(i8)c.qi;
#if defined(DF_SM80) && defined(DF_PACKED)
    int sum;
    asm volatile("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(sum) : "r"(c.qi));
    c.tot = (float)sum;
#else
    c.tot = wsum((float)c.qi, s);                                /* at most 32 * 127: exact */
#endif
    if (s == 0) { ((float *)(q + n))[k] = c.dv; ((int *)(q + n + 4 * (n / 32)))[k] = (int)c.tot; }
    return c;
}
/* A launch in blocks of 32 warps whose warp i holds element i of a vector of n elements (v, in lane
   0): the block of a run writes the run's codes, so a step has no launch of k_act32 for the vector.
   Each warp leaves its element in the block's shared memory; behind the barrier the block's first
   warp holds the run, lane s its element s. Every thread of a block comes here, or none does. */
DEV void block_code(float v, u8 *xq, int n, int i, int s) {
    float *sb = SM_BLOCK();
    if (s == 0) sb[i & 31] = v;
    BSYNC();
    if ((i & 31) == 0 && i < n) act32_run(sb[s], xq, n, i >> 5, s);
}
#ifdef DF_EMU
DEV int count_up(int *c) { return (*c)++; }         /* the emulation runs one warp at a time */
DEV void fence_gpu(void) { }
DEV float ld_l2(const float *p) { return *p; }
#else
DEV int count_up(int *c) { return __nvvm_atom_add_gen_i(c, 1); }
DEV void fence_gpu(void) { __nvvm_membar_gl(); }
/* from L2, past the SM's own cache, which another SM's store does not reach (a move of bits, no arithmetic) */
DEV float ld_l2(const float *p) { u32 v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p)); return bits_f32(v); }
#endif
/* The same codes from a launch in blocks of any size, warp i of the launch on element i (stored in y, the
   vector's first job's outputs): each warp counts itself into cnt[i / 32] once its element is stored, and
   the warp that counts a run's 32nd reads the run's elements back and writes its codes, then sets the count
   to 0 for the next launch. The elements are the stored values, so the codes are block_code's. */
DEV void last_code(const float *y, u8 *xq, int n, int *cnt, int i, int s) {
    if (i >= n) return;
    int last = 0;
    if (s == 0) { fence_gpu(); last = count_up(cnt + (i >> 5)) == 31; }
    if (wget(last ? 1.0f : 0.0f, s, 0) == 0.0f) return;
    fence_gpu();
    act32_run(ld_l2(y + 32 * (i >> 5) + s), xq, n, i >> 5, s);
    if (s == 0) cnt[i >> 5] = 0;
}
DEV void act32_body(int t, const df_job *jobs, int njobs, const u8 *qa, u8 *pz, int sl, u64 offset = 0) {
    int w = t >> 5, s = t & 31, j = 0;
    while (j < njobs && (jobs[j].q0 < 0 || w >= jobs[j].q0 + jobs[j].n_in / 32)) j++;
    if (j == njobs) return;
    const df_job *b = jobs + j;
    const int k = w - b->q0, n = b->n_in;
    if (k < 0) return;
    u8 *q = (u8 *)(b->xq + offset);
    const code_t cd = act32_run(CF(b->x + offset)[32 * k + s], q, n, k, s);
    const int qi = cd.qi;
    const float dv = cd.dv, tot = cd.tot;
    if (!pz) return;
    /* the same codes side by side for the 32 positions of a pass group (tile_m reads them): the record
       at 32 times its place in the slot's arena; run k of position sl at 32 (32 k + sl), then the
       scales and the sums in that order of (k, sl) */
    u8 *z = pz + 32 * (u64)(q - qa);
    const int e = 32 * k + sl;
    z[32 * e + s] = (u8)(i8)qi;
    if (s == 0) { ((float *)(z + 32 * (u64)n))[e] = dv; ((int *)(z + 36 * (u64)n))[e] = (int)tot; }
}
KERNEL k_act32(const df_job *jobs, int njobs) { act32_body(tid(), jobs, njobs, 0, 0, 0); }
KERNEL k_act32_b(const df_job *jobs, int njobs, SLOT_ARGS) { SLOT_OPEN; act32_body(t, AT(const df_job *, jobs), njobs, 0, 0, 0); }

/* Edition 3, L-5b: y = (1/8) H_64 x on each 64 elements of n, warp per 64, lane s holding elements s
   and s + 32; the stages of df_fwht64_f32 in its order (pairs 1, 2, 4, 8, 16 apart through the warp,
   then 32 apart in the lane), each a + b and a - b with a the lower element. y may be x: a lane
   writes its two elements after every read of the warp. */
DEV void fwht64_pair(float *p0, float *p1, int s) {
    float v0 = *p0, v1 = *p1;
    UNROLL_ALL for (int h = 1; h < 32; h <<= 1) {
        WALL(a0, v0); WALL(a1, v1);
        const float o0 = WAT(a0, v0, s ^ h), o1 = WAT(a1, v1, s ^ h);
        v0 = s & h ? o0 - v0 : v0 + o0;
        v1 = s & h ? o1 - v1 : v1 + o1;
    }
    *p0 = (v0 + v1) * 0.125f;
    *p1 = (v0 - v1) * 0.125f;
}
/* q (0: none): the codes of y as well, runs 2w and 2w + 1 from the values the lanes hold,
   which are the values k_act32 would read back, so the next stage needs no launch for them. */
DEV void fwht64_body(int t, const float *x, float *y, int n, u8 *q) {
    const int w = t >> 5, s = t & 31;
    if (64 * w >= n) return;
    const float *xb = x + 64 * w;
    float v0 = xb[s], v1 = xb[s + 32];
    fwht64_pair(&v0, &v1, s);
    float *yb = y + 64 * w;
    yb[s] = v0;
    yb[s + 32] = v1;
    if (q) { act32_run(v0, q, n, 2 * w, s); act32_run(v1, q, n, 2 * w + 1, s); }
}
KERNEL k_fwht64(const float *x, float *y, int n, u8 *q) { fwht64_body(tid(), x, y, n, q); }
KERNEL k_fwht64_b(const float *x, float *y, int n, u8 *q, SLOT_ARGS) { SLOT_OPEN; fwht64_body(t, AT(const float *, x), AT(float *, y), n, q ? AT(u8 *, q) : 0); }
/* A step's codes of a stage's inputs (as k_act32), a warp per 64 elements, the inputs of jobs below
   nrot first turned in place as k_fwht64 turns them: the down products' codes and L-5b's turn of
   the picked experts' gated vectors in one launch. Every input that has codes here holds a multiple
   of 64 elements and starts at an even run (df_card.c checks). */
DEV void act64_body(int t, const df_job *jobs, int njobs, int nrot) {
    int w = 2 * (t >> 5), s = t & 31, j = 0;
    while (j < njobs && (jobs[j].q0 < 0 || w >= jobs[j].q0 + jobs[j].n_in / 32)) j++;
    if (j == njobs) return;
    const df_job *b = jobs + j;
    const int k = w - b->q0, n = b->n_in;
    if (k < 0) return;
    float *x = MF(b->x) + 32 * k;
    float v0 = x[s], v1 = x[s + 32];
    if (j < nrot) { fwht64_pair(&v0, &v1, s); x[s] = v0; x[s + 32] = v1; }
    u8 *q = (u8 *)b->xq;
    act32_run(v0, q, n, k, s);
    act32_run(v1, q, n, k + 1, s);
}
KERNEL k_act64r(const df_job *jobs, int njobs, int nrot) { act64_body(tid(), jobs, njobs, nrot); }
KERNEL k_act64r_b(const df_job *jobs, int njobs, int nrot, SLOT_ARGS) { SLOT_OPEN; act64_body(t, AT(const df_job *, jobs), njobs, nrot); }

/* The decoded Q8_0 scales of a row: one binary32 per 32 weights. */
DEV const float *scale_row(const df_job *b, dptr ws, u64 row) {
    if (!ws) return (const float *)0;
    return CF(ws) + row * (u64)(b->n_in / 32);
}
/* T is the storage family a kernel is compiled for: -1 any (the type is read from the job), 12 the
   two K types of 4 and 5 bits, 1001 GT1_XS and GT2_XS, else the type itself. A kernel for one family
   holds that decoder alone, so it needs fewer registers per thread and a multiprocessor holds more of
   its warps. */
#define TYPE_OF(b, T) ((T) < 0 ? (b)->type : (T) == 12 ? ((b)->type == 13 ? 13 : 12) : (T) == 1001 ? ((b)->type == 1002 ? 1002 : 1001) : (T))
#define CODED(ty) ((ty) == 8 || (ty) == 12 || (ty) == 13 || (ty) == 14 || (ty) == 23 || (ty) == 1001 || (ty) == 1002)
#ifdef DF_PACKED
/* Pull a stripe's independent Q8 loads forward. The integer dots are
   independent. The eight binary32 folds stay in stripe order. */
DEV float q8_stripe(const u8 *row, const float *sc, const u8 *xq, int s) {
    const int N = 8;
    const v4u *w = (const v4u *)row, *x = (const v4u *)xq;
    const float *sx = (const float *)(xq + 1024 * N);
    v4u wa[N], wb[N], xa[N], xb[N];
    float scale[N];
    UNROLL_ALL for (int i = 0; i < N; i++) {
        const int k = s + 32 * i;
        wa[i] = w[2 * k]; wb[i] = w[2 * k + 1];
        xa[i] = x[2 * k]; xb[i] = x[2 * k + 1];
        scale[i] = sc[k] * sx[k];
    }
    float acc = 0.0f;
    UNROLL_ALL for (int i = 0; i < N; i++) {
        int a = 0, b = 0;
        UNROLL_ALL for (int j = 0; j < 4; j++) {
            a = dp4(wa[i][j], xa[i][j], a);
            b = dp4(wb[i][j], xb[i][j], b);
        }
        acc = FMA((float)(a + b), scale[i], acc);
    }
    return acc;
}
#endif
DEV float row_lane(const df_job *b, dptr w, dptr ws, u64 row, int deep, int ty, int s, int tab = 0) {
    const u8 *r = (const u8 *)w + row * (u64)b->rb;
#ifdef DF_PACKED
    if (ty == 8 && deep && b->n_in == 8192)
        return q8_stripe(r, scale_row(b, ws, row), (const u8 *)b->xq, s);
#endif
    if (CODED(ty)) return lane_int(ty, r, scale_row(b, ws, row), (int)b->pl, (const u8 *)b->xq, b->n_in, s, tab);
    return lane_dot(ty, r, CF(b->x), b->n_in, s, deep);
}
#define ROW_DOT(b, w, ws, row, deep, TY) wsum(row_lane(b, w, ws, row, deep, TY, s), s)
#define ROW_DOT_T(b, w, ws, row, deep, TY, tab) wsum(row_lane(b, w, ws, row, deep, TY, s, tab), s)
/* Coded rows of at most 16 runs leave lanes idle in ROW_DOT, so a warp takes 32 / L of them side by
   side (L = 8 lanes a row of at most 8 runs, else 16): lane s is on run s & (L - 1) of row s / L.
   grp_sum is the L-4 tree of every row at once: a level that reaches past the row's lanes adds the
   +0 of stripes the row does not have, as wsum does with idle lanes. Same bytes as ROW_DOT. */
#define GRP_L(nt) ((nt) <= 8 ? 8 : 16)
#ifdef DF_EMU
DEV float grp_sum(float v, int L, int s) {
    WALL(g, v);
    float p[16], q[16];
    for (int j = 0; j < L; j++) { p[j] = WAT(g, v, (s & -L) + j) + 0.0f; if (L == 8) p[j] = p[j] + 0.0f; }
    for (int h = L >> 1; h; h >>= 1) {
        for (int j = 0; j < L; j++) q[j] = p[j] + p[j ^ h];
        for (int j = 0; j < L; j++) p[j] = q[j];
    }
    return p[s & (L - 1)];
}
#else
DEV float grp_sum(float v, int L, int s) {
    (void)s;
    v = v + 0.0f;
    if (L == 8) v = v + 0.0f; else v = v + SHFL(v, 8);      /* L is the warp's, not a lane's */
    v = v + SHFL(v, 4); v = v + SHFL(v, 2); v = v + SHFL(v, 1);
    return v;
}
#endif
/* Run k of coded row `row` of job b, the whole of stripe k when the row has at most 32 runs: what
   row_lane gives (lane_runs folds the one run into +0), without the loop or a scale row for the
   types that keep their scales in the blocks. */
DEV float lane_one_t(int type, const df_job *b, u64 row, int k, int tab) {
    const int n = b->n_in;
    if (k >= n / 32) return 0.0f;
    run_t R;
    run_load(type, (const u8 *)b->w + row * (u64)b->rb, type == 8 ? scale_row(b, b->ws, row) : (const float *)0, (int)b->pl, k, k & 7, &R, tab);
    return run_term(type, &R, (const u8 *)b->xq, n, k, 0.0f);
}
DEV float lane_one(const df_job *b, u64 row, int ty, int k, int tab) {
    if (ty == 1001) return lane_one_t(1001, b, row, k, tab);
    if (ty == 1002) return lane_one_t(1002, b, row, k, tab);
    return lane_one_t(ty, b, row, k, 0);
}
/* Output r of a job at position p of the caches: the job's closing function, then the store. */
DEV float mv_put(const df_job *b, int r, int p, float v) {
    if (b->post == DF_POST_SCALE) v = v * b->c;
    else if (b->post == DF_POST_SCALE_SILU) v = silu1(v * b->c);
    else if (b->post == DF_POST_GATE) v = CF(b->aux)[r] * sigmoid1(v);
    else if (b->post == DF_POST_SIGMOID) v = sigmoid1(v);
    else if (b->post == DF_POST_DECAY) v = exp1(softplus1(v + CF(b->aux)[r]) * CF(b->aux2)[r]);
    MF(b->y)[(u64)p * (u64)b->y_step + r] = v;
    return v;
}
/* A set of products in one launch. Warp r belongs to the job whose rows hold r. */
/* The types whose rows a tensor-core launch takes. */
#define MCODED(ty) ((ty) == 8 || (ty) == 12 || (ty) == 13 || (ty) == 14 || (ty) == 23 || (ty) == 1001 || (ty) == 1002)
/* Warp t / 32 of the launch: its product, closed and stored (the stored value, in lane 0; +0 for a
   warp past the last row). */
DEV float mv_row(int t, const df_job *jobs, int njobs, const int *pp, int deep, int T) {
    int r = t >> 5, s = t & 31, j = 0, p = *pp;
    while (j < njobs && r >= jobs[j].row0 + jobs[j].n_out) j++;
    if (j == njobs) return 0.0f;
    const df_job *b = jobs + j;
    r -= b->row0;
    u64 row = (u64)r;
    if (b->pick) row += (u64)EXPERT_POS(b, ((const int *)b->pick)[b->pick_i]) * (u64)b->pick_rows;
    float v;
    /* tab: the GT kernels (family 1001) decode the planes' bytes from the block's table (gt_tab_fill) */
    const int tab = T == 1001;
#define MV_DOT(TY) do { v = ROW_DOT_T(b, b->w, b->ws, row, deep, TY, tab); \
                        if (b->post == DF_POST_SWIGLU) v = silu1(v) * ROW_DOT_T(b, b->w2, b->ws2, row, deep, TY, tab); } while (0)
    /* a kernel of one family also takes rows held as binary32 (type 0): the small products of a
       stage ride in the launch of its large one */
    if (!deep && T >= 0 && b->type == 0) MV_DOT(0); else MV_DOT(TYPE_OF(b, T));
    return s == 0 ? mv_put(b, r, p, v) : v;
}
/* xq (a few-row launch of a step or of a pass of at most DF_DW positions): the codes of the first job's
   n outputs, written here too by the last warp of each run (last_code, counts in cnt, a slot's after
   another's). */
DEV void mv_body(int t, const df_job *jobs, int njobs, const int *pp, int deep, int T, u8 *xq, int n, int *cnt = 0) {
    (void)mv_row(t, jobs, njobs, pp, deep, T);
    if (xq) last_code(CF(jobs[0].y), xq, n, cnt, t >> 5, t & 31);
}
#define K_MV(name, deep, T) \
    KERNEL name(const df_job *jobs, int njobs, const int *pp) { mv_body(tid(), jobs, njobs, pp, deep, T, 0, 0); } \
    KERNEL name##_b(const df_job *jobs, int njobs, const int *pp, SLOT_ARGS) { SLOT_OPEN_W; mv_body(t, AT(const df_job *, jobs), njobs, AT(const int *, pp), deep, T, 0, 0); }
K_MV(k_mv, 0, -1) K_MV(k_mv_q8, 0, 8) K_MV(k_mv_qk, 0, 12) K_MV(k_mv_q6, 0, 14) K_MV(k_mv_iq4, 0, 23)
/* GT1_XS and GT2_XS rows: the block fills its table first, before any thread can leave */
KERNEL k_mv_gt(const df_job *jobs, int njobs, const int *pp) { gt_tab_fill(); mv_body(tid(), jobs, njobs, pp, 0, 1001, 0, 0); }
KERNEL k_mv_gt_b(const df_job *jobs, int njobs, const int *pp, SLOT_ARGS) { gt_tab_fill(); SLOT_OPEN_W; mv_body(t, AT(const df_job *, jobs), njobs, AT(const int *, pp), 0, 1001, 0, 0); }
/* The same with 64 terms read ahead in the F32, BF16 and Q8_0 folds: for few long rows. */
#define K_MVD(name, T) \
    KERNEL name(const df_job *jobs, int njobs, const int *pp, u8 *xq, int n, int *cnt) { mv_body(tid(), jobs, njobs, pp, 1, T, xq, n, cnt); } \
    KERNEL name##_b(const df_job *jobs, int njobs, const int *pp, u8 *xq, int n, int *cnt, SLOT_ARGS) { \
        SLOT_OPEN_W; mv_body(t, AT(const df_job *, jobs), njobs, AT(const int *, pp), 1, T, xq ? AT(u8 *, xq) : 0, n, cnt + sb * ((n + 31) >> 5)); }
K_MVD(k_mv_deep, -1) K_MVD(k_mv_q8_deep, 8)
/* A short pass (at most DF_TS positions) over rows with no pick: warp r on row r for every position
   of the launch, `per` = 32 threads a row. A lane decodes each of its runs once and folds it into
   every position's sum, each in the order lane_int folds it, so a position's bytes are the step's.
   The jobs, codes, outputs and step integers of position i are those of the first moved by i * slab
   (AT_I); the weights are shared. Rows held as binary32 or BF16 take each position's ROW_DOT in turn. */
#define DF_TS 8
#ifdef DF_EMU
#define XSHFL(v, d) wget(v, s, s ^ (d))
#else
#define XSHFL(v, d) SHFL(v, d)
#endif
/* The L-4 sums of NS (4 or DF_TS) values each lane holds, value i of every lane making sum i, in one
   tree: at distance 16 each pair splits the values, the lower lane keeping the first half and adding
   its partner's of it, the upper lane the second half; the same at 8 (and 4 for 8 values) on what is
   left; then wsum's last distances. Each sum is wsum's: the same pairs meet at each distance, and an
   add gives the same bits whichever side a term is on. Lane s returns sum tpos(s). */
template <int NS> DEV int tpos(int s) { return NS == 8 ? (s >> 2) & 7 : (s >> 3) & 3; }
template <int NS> DEV float tsum(float *v, int s) {
    UNROLL_ALL for (int h = NS / 2, d = 16; h; h >>= 1, d >>= 1) {
        const int hi = s & d;
        UNROLL_ALL for (int j = 0; j < h; j++) {
            const float z = XSHFL(hi ? v[j] : v[j + h], d);
            v[j] = hi ? z + v[j + h] : v[j] + z;
        }
    }
    float x = v[0];
    UNROLL_ALL for (int d = 16 / NS; d; d >>= 1) x = x + XSHFL(x, d);
    return x;
}
template <int NS>
DEV void lane_int_t(int type, const u8 *row, const float *ws, int pl, const u8 *const *xq, int n, int s, int nslot, float *acc) {
    const int nt = n / 32, j = s & 7;
    UNROLL_ALL for (int i = 0; i < NS; i++) acc[i] = 0.0f;
    for (int k = s; k < nt; k += 32) {
        run_t R;
        run_load(type, row, ws, pl, k, j, &R);
        UNROLL_ALL for (int i = 0; i < NS; i++) if (i < nslot) acc[i] = run_term(type, &R, xq[i], n, k, acc[i]);
    }
}
/* Row `row` of job b (slot 0's table) at every position: lane s returns ROW_DOT of position tpos(s),
   with the SWIGLU product when the job has it. */
template <int NS>
DEV float row_dot_t(const df_job *b, u64 row, int ty, int s, int nslot, u64 slab) {
    if (CODED(ty)) {
        const u8 *xq[NS];
        float acc[NS];
        UNROLL_ALL for (int i = 0; i < NS; i++) xq[i] = i < nslot ? (const u8 *)AT_I(const df_job *, b, i)->xq : (const u8 *)0;
        lane_int_t<NS>(ty, (const u8 *)b->w + row * (u64)b->rb, scale_row(b, b->ws, row), (int)b->pl, xq, b->n_in, s, nslot, acc);
        float v = tsum<NS>(acc, s);
        if (b->post == DF_POST_SWIGLU) {
            lane_int_t<NS>(ty, (const u8 *)b->w2 + row * (u64)b->rb, scale_row(b, b->ws2, row), (int)b->pl, xq, b->n_in, s, nslot, acc);
            v = silu1(v) * tsum<NS>(acc, s);
        }
        return v;
    }
    const int p = tpos<NS>(s);
    float v = 0.0f;
    UNROLL_ALL for (int i = 0; i < NS; i++) if (i < nslot) {
        const df_job *bi = AT_I(const df_job *, b, i);
        float x = ROW_DOT(bi, bi->w, bi->ws, row, 0, ty);
        if (bi->post == DF_POST_SWIGLU) x = silu1(x) * ROW_DOT(bi, bi->w2, bi->ws2, row, 0, ty);
        if (i == p) v = x;
    }
    return v;
}
/* The first lane of position p's group stores it. */
template <int NS> DEV int tput(int s, int nslot) { return !(s & (32 / NS - 1)) && tpos<NS>(s) < nslot; }
template <int NS>
DEV void mv_t_body(int t, const df_job *jobs, int njobs, const int *pp, int T, int nslot, u64 slab) {
    int r = t >> 5, s = t & 31, j = 0;
    while (j < njobs && r >= jobs[j].row0 + jobs[j].n_out) j++;
    if (j == njobs) return;
    const df_job *b = jobs + j;
    r -= b->row0;
    const float v = row_dot_t<NS>(b, (u64)r, T >= 0 && b->type == 0 ? 0 : TYPE_OF(b, T), s, nslot, slab);
    const int p = tpos<NS>(s);
    if (tput<NS>(s, nslot)) mv_put(AT_I(const df_job *, b, p), r, *AT_I(const int *, pp, p), v);
}
/* name_t takes passes of up to DF_TS positions, name_t4 of up to 4 (fewer registers) */
#define K_MVT(name, T) \
    KERNEL name##_t(const df_job *jobs, int njobs, const int *pp, int nslot, u64 slab) { mv_t_body<DF_TS>(tid(), jobs, njobs, pp, T, nslot, slab); } \
    KERNEL name##_t4(const df_job *jobs, int njobs, const int *pp, int nslot, u64 slab) { mv_t_body<4>(tid(), jobs, njobs, pp, T, nslot, slab); }
K_MVT(k_mv, -1) K_MVT(k_mv_q8, 8) K_MVT(k_mv_qk, 12) K_MVT(k_mv_q6, 14) K_MVT(k_mv_iq4, 23)

/* The jobs of a pass whose rows are held as binary32 or BF16 (no pick): warp per (DF_FR rows, DF_FP
   positions), lane = stripe. A term costs the warp DF_FR + DF_FP reads for its 32 products; sum
   DF_FP r + p is row r at position p and each lane receives one sum. `per`: 32 threads
   per tile of DF_FR rows (a job's last tile may be short), one warp per group of DF_FP positions.
   jobs and pp are those of the pass's first slot. */
#if defined(DF_PACKED) && DF_FR == 4 && DF_FP == 8
/* A warp processes four complete rows for eight positions.
   All 32 products use one weight format and the same fold. */
template<bool BF>
DEV void mv_float_tile(const df_job *b, const int *pp, int slot0, int row0, int s, u64 slab) {
    const int n = b->n_in;
    const float *x = AT_I(const float *, b->x, slot0) + s;
    const u8 *w = (const u8 *)b->w + (u64)row0 * b->rb + s * (BF ? 2 : 4);
    float acc[32] = {};
    LOOP1 for (int k = 0; k < n; k += 64) {
        UNROLL_ALL for (int i = 0; i < 64; i += 32) {
            float a[8], v[4];
            UNROLL_ALL for (int p = 0; p < 8; p++) a[p] = AT_I(const float *, x, p)[k + i];
            UNROLL_ALL for (int r = 0; r < 4; r++) {
                const u8 *wr = w + (u64)r * b->rb;
                v[r] = BF ? bits_f32((u32)((const unsigned short *)wr)[k + i] << 16) : CF(wr)[k + i];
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
    mv_put(AT_I(const df_job *, b, slot), row0 + (s >> 3), *AT_I(const int *, pp, slot), acc[0]);
}
#endif
KERNEL k_mvf_b(const df_job *jobs, int njobs, const int *pp, PASS_ARGS) {
#ifdef DF_PACKED
    /* Neighboring warps read the same group of positions across row tiles. */
    const int t = tid(), s = t & 31, warp = t >> 5;
    const int ng = (nslot + DF_FP - 1) / DF_FP, nt = per >> 5;
    if (warp >= nt * ng) return;
#if defined(DF_PACKED) && DF_FR == 4 && DF_FP == 8
    /* A short matrix can reuse all eight input vectors across its rows. */
    const int span = nt <= 192 ? nt : 32;
    const int base = (warp / (span * ng)) * span;
    const int rows = nt - base >= span ? span : nt - base;
#else
    const int base = (warp / (32 * ng)) * 32;
    const int rows = nt - base >= 32 ? 32 : nt - base;
#endif
    const int local_warp = warp - base * ng;
    const int pg = local_warp / rows, tw = base + local_warp % rows;
    const int slot0 = DF_FP * pg;
#else
    const int t = tid(), s = t & 31, ng = (nslot + DF_FP - 1) / DF_FP, pg = (t >> 5) % ng, slot0 = DF_FP * pg, tw = (t >> 5) / ng;
    if (tw >= per >> 5) return;
#endif
    int w = tw, j_ = 0;
    while (j_ < njobs) { const int ntl = (jobs[j_].n_out + DF_FR - 1) / DF_FR; if (w < ntl) break; w -= ntl; j_++; }
    if (j_ == njobs) return;
    const df_job *b = jobs + j_;
    if ((b->type != 0 && b->type != 30) || b->pick) return;
    const int bf = b->type == 30, n = b->n_in, nrow = b->n_out - DF_FR * w < DF_FR ? b->n_out - DF_FR * w : DF_FR, npos = nslot - slot0 < DF_FP ? nslot - slot0 : DF_FP;
    const int nh = b->post == DF_POST_SWIGLU ? 2 : 1;
#if defined(DF_PACKED) && DF_FR == 4 && DF_FP == 8
    if (nh == 1 && npos == 8 && !(n & 63) && nrow == 4) {
        if (bf) mv_float_tile<true>(b, pp, slot0, 4 * w, s, slab);
        else mv_float_tile<false>(b, pp, slot0, 4 * w, s, slab);
        return;
    }
#endif
    const float *x[DF_FP];
    UNROLL_ALL for (int p = 0; p < DF_FP; p++) x[p] = AT_I(const float *, b->x, slot0 + (p < npos ? p : npos - 1)) + s;
    float v[2];
    LOOP1 for (int h = 0; h < nh; h++) {
        const u8 *wr[DF_FR];
        float acc[32];
        UNROLL_ALL for (int r = 0; r < DF_FR; r++) wr[r] = (const u8 *)(h ? b->w2 : b->w) + (u64)(DF_FR * w + (r < nrow ? r : nrow - 1)) * (u64)b->rb + (bf ? 2 : 4) * s;
        UNROLL_ALL for (int i = 0; i < 32; i++) acc[i] = 0.0f;
#if defined(DF_PACKED) && defined(__clang__)
#pragma unroll 2
#else
        LOOP1
#endif
        for (int k = 0; k + s < n; k += 32) {
            float wv[DF_FR], xv[DF_FP];
            UNROLL_ALL for (int r = 0; r < DF_FR; r++) wv[r] = bf ? bits_f32((u32)((const unsigned short *)wr[r])[k] << 16) : ((const float *)wr[r])[k];
            UNROLL_ALL for (int p = 0; p < DF_FP; p++) xv[p] = x[p][k];
            UNROLL_ALL for (int r = 0; r < DF_FR; r++) UNROLL_ALL for (int p = 0; p < DF_FP; p++) acc[DF_FP * r + p] = FMA(wv[r], xv[p], acc[DF_FP * r + p]);
        }
#ifdef DF_PACKED
        /* Each partner keeps half the outputs. The lower stripe is always
           the left operand of the L-4 sum. */
        UNROLL_ALL for (int gap = 16; gap; gap >>= 1) {
            const int upper = s & gap;
            UNROLL_ALL for (int j = 0; j < gap; j++) {
                const float x = acc[j], y = acc[j + gap];
                const float z = wget(upper ? x : y, s, s ^ gap);
                acc[j] = upper ? z + y : x + z;
            }
        }
        v[h] = acc[0];
#else
        v[h] = trees32(acc, 32, s);
#endif
    }
    const int r = s / DF_FP, p = s % DF_FP;
    if (r < nrow && p < npos) mv_put(AT_I(const df_job *, b, slot0 + p), DF_FR * w + r, *AT_I(const int *, pp, slot0 + p), nh == 2 ? silu1(v[0]) * v[1] : v[0]);
}

/* ---- hyper-connection ---- */

/* xn = rms_norm(residual) * wn. W warps per stream: each computes the stream's sum of
   squares (lane s holds stripe s) and writes one in W of the outputs, so no lane has a
   long run of writes behind the reduction. A warp's lanes hold a run of 32 outputs at a time, so
   with xq (the codes of xn as a vector of n elements; E a multiple of 32) it writes the run's codes
   as well and the step or pass has no launch of k_act32 for them (W = E / 32 then: a run a
   warp, since a run's coding is three reductions one after the other). */
DEV void rms_body(int t, const df_dev *g, const float *wn, u8 *xq, int n, int W) {
    int w = t >> 5, s = t & 31, E = g->E, st = w / W, part = w % W;
    if (st >= g->hc) return;
    const float *r = CF(g->res) + st * E + s;
    float acc = 0.0f;
    int m = (E - s + 31) / 32;
    FOLD64(acc, m, r[32 * k], r[32 * k]);       /* few warps: a stream's 64 reads a lane in flight at once (E = 2048) */
    float rr = 1.0f / SQRT(wsum(acc, s) / (float)E + g->eps);
    float *xn = MF(g->xn) + st * E + s;
    wn += st * E + s;
    for (int k = part; k < m; k += W) {
        const float v = (r[32 * k] * rr) * wn[32 * k];
        xn[32 * k] = v;
        if (xq) act32_run(v, xq, n, st * (E / 32) + k, s);
    }
}
KERNEL k_rms(const df_dev *g, const float *wn, u8 *xq, int n, int W) { rms_body(tid(), g, wn, xq, n, W); }
KERNEL k_rms_b(const df_dev *g, const float *wn, u8 *xq, int n, int W, SLOT_ARGS) { SLOT_OPEN; rms_body(t, AT(const df_dev *, g), wn, xq ? AT(u8 *, xq) : 0, n, W); }

/* A block's output element v joins the residual streams: residual[st][i] += v * 2 sigmoid(inject[st]).
   The weights are in injw (k_up_mix writes them). Lane 0 of the element's warp does it. */
DEV void res_add(const df_dev *g, int i, float v) {
    float *r = MF(g->res) + i;
    const float *wgt = CF(g->injw);
    for (int st = 0; st < g->hc; st++) r[st * g->E] = r[st * g->E] + v * wgt[st];
}

/* The mixer's tail, warp per element i: for each stream the up product of its row, gated
   (t = xn * sigmoid(up row . lo)); then mixed = (sum over streams, left to right) / hc. */
DEV void up_mix_body(int t, const df_dev *g, const df_job *b, int T, u8 *xq) {
    int i = t >> 5, s = t & 31, E = g->E;
    if (i >= E) return;
    float acc = 0.0f;
    const int ty = TYPE_OF(b, T), nt = b->n_in / 32, hc = g->hc;
    if (T >= 0 || (CODED(ty) && nt <= 16)) {    /* the streams' rows side by side; a kernel of one type is launched for such rows only */
        const int L = GRP_L(nt), G = 32 / L;
        for (int st0 = 0; st0 < hc; st0 += G) {
            const int st = st0 + (s >> (L == 8 ? 3 : 4));
            const u64 row = (u64)(st < hc ? st : 0) * (u64)E + (u64)i;
            float tv = 0.0f;
            if (st < hc) tv = row_lane(b, b->w, b->ws, row, 0, ty, s & (L - 1));
            tv = CF(b->aux)[row] * sigmoid1(grp_sum(tv, L, s));
            WALL(tt, tv);
            for (int q = 0; q < G && st0 + q < hc; q++) { const float x = WAT(tt, tv, q * L); acc = st0 + q == 0 ? x : acc + x; }
        }
    } else for (int st = 0; st < hc; st++) {
        u64 row = (u64)st * (u64)E + (u64)i;
        float v = ROW_DOT(b, b->w, b->ws, row, 0, ty);
        float tv = CF(b->aux)[row] * sigmoid1(v);
        acc = st == 0 ? tv : acc + tv;
    }
    const float v = acc * g->inv_hc;
    if (s == 0) {
        MF(g->cur)[i] = v;
        if (i < g->hc) MF(g->injw)[i] = sigmoid1(CF(g->inj)[i]) * 2.0f;     /* the weights res_add uses after this block */
    }
    if (xq) block_code(v, xq, E, i, s);     /* in blocks of 32 warps, E a multiple of 32: the codes of the mixed vector too */
}
#define K_GJ(name, body, ...) \
    KERNEL name(const df_dev *g, const df_job *b) { body(tid(), g, b, __VA_ARGS__); } \
    KERNEL name##_b(const df_dev *g, const df_job *b, SLOT_ARGS) { SLOT_OPEN_W; body(t, AT(const df_dev *, g), AT(const df_job *, b), __VA_ARGS__); }
#define K_UP(name, T) \
    KERNEL name(const df_dev *g, const df_job *b, u8 *xq) { up_mix_body(tid(), g, b, T, xq); } \
    KERNEL name##_b(const df_dev *g, const df_job *b, u8 *xq, SLOT_ARGS) { \
        if (xq) { SLOT_OPEN_B; up_mix_body(t, AT(const df_dev *, g), AT(const df_job *, b), T, AT(u8 *, xq)); } \
        else { SLOT_OPEN_W; up_mix_body(t, AT(const df_dev *, g), AT(const df_job *, b), T, 0); } \
    }
K_UP(k_up_mix, -1) K_UP(k_up_mix_q6, 14)

/* An attention block's output product, warp per element i, straight into the residual streams. */
DEV void out_res_body(int t, const df_dev *g, const df_job *b, int T) {
    int i = t >> 5, s = t & 31;
    if (i >= g->E) return;
    float v = ROW_DOT(b, b->w, b->ws, (u64)i, 0, TYPE_OF(b, T));
    if (s == 0) res_add(g, i, v);
}
K_GJ(k_out_res, out_res_body, -1) K_GJ(k_out_res_q8, out_res_body, 8)
/* The same for a short pass (mv_t_body): element e at every position, each into its own streams. */
template <int NS>
DEV void out_res_t_body(int t, const df_dev *g, const df_job *b, int T, int nslot, u64 slab) {
    int e = t >> 5, s = t & 31;
    if (e >= g->E) return;
    const float v = row_dot_t<NS>(b, (u64)e, TYPE_OF(b, T), s, nslot, slab);
    if (tput<NS>(s, nslot)) res_add(AT_I(const df_dev *, g, tpos<NS>(s)), e, v);
}
KERNEL k_out_res_t(const df_dev *g, const df_job *b, int nslot, u64 slab) { out_res_t_body<DF_TS>(tid(), g, b, -1, nslot, slab); }
KERNEL k_out_res_q8_t(const df_dev *g, const df_job *b, int nslot, u64 slab) { out_res_t_body<DF_TS>(tid(), g, b, 8, nslot, slab); }
KERNEL k_out_res_t4(const df_dev *g, const df_job *b, int nslot, u64 slab) { out_res_t_body<4>(tid(), g, b, -1, nslot, slab); }
KERNEL k_out_res_q8_t4(const df_dev *g, const df_job *b, int nslot, u64 slab) { out_res_t_body<4>(tid(), g, b, 8, nslot, slab); }

DEV void finite_body(int i, const df_dev *g) {
    if (i >= g->hc * g->E) return;
    float v = CF(g->res)[i];
    if (!(v - v == 0.0f)) MI(g->flag)[0] = 1;
}
#define K_G(name, body) \
    KERNEL name(const df_dev *g) { body(tid(), g); } \
    KERNEL name##_b(const df_dev *g, SLOT_ARGS) { SLOT_OPEN; body(t, AT(const df_dev *, g)); }
K_G(k_finite, finite_body)

/* ---- linear layer (Gated DeltaNet) ---- */

/* Warp per vector of S channels: causal conv and silu, L2 norm for the q and k vectors, then the
   history moves one column. A lane holds at most 8 channels (S <= 256) of at most 4 taps: it reads
   all of them first, computes each conv once, then writes.
   In a prefill launch (sb >= 0, position sb of the launch) a column `back` positions before this
   one is the input of position sb - back of the launch when there is one, else a history column;
   the history is left as it is and moves after the launch (k_gdn_hist_b). */
DEV void gdn_conv_body(int t, const df_dev *g, const df_dlayer *l, int sb, u64 slab) {
    int v = t >> 5, s = t & 31, S = g->S, dc = g->dc;
    if (v >= 2 * g->nk + g->nvh) return;
    int cd = (2 * g->nk + g->nvh) * S, isqk = v < 2 * g->nk;
    const float *x = CF(g->a), *wc = CF(l->ssm_conv);
    float *hist = MF(l->cs), *out = MF(g->c), rr = 0.0f, sq = 0.0f;
    float hv[8][3], wv[8][3], wl[8], xv[8], cv[8];
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < S) {
        int ch = v * S + s + 32 * q;
        UNROLL_ALL for (int i = 0; i < 3; i++) if (i < dc - 1) {
            int back = dc - 1 - i;
            hv[q][i] = sb < back ? hist[(u64)(sb < 0 ? i : i + sb) * cd + ch] : ((const float *)((u64)x - (u64)back * slab))[ch];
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
    if (isqk) rr = 1.0f / SQRT(wsum(sq, s) / (float)S + g->epsn);
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < S) {
        int ch = v * S + s + 32 * q;
        out[ch] = isqk ? (cv[q] * rr) * g->isn : cv[q];
        if (sb < 0) {
            UNROLL_ALL for (int i = 0; i < 2; i++) if (i + 2 < dc) hist[(u64)i * cd + ch] = hv[q][i + 1];
            if (dc > 1) hist[(u64)(dc - 2) * cd + ch] = xv[q];
        }
    }
}
#define K_GL(name, body) \
    KERNEL name(const df_dev *g, const df_dlayer *l) { body(tid(), g, l); } \
    KERNEL name##_b(const df_dev *g, const df_dlayer *l, SLOT_ARGS) { SLOT_OPEN; body(t, AT(const df_dev *, g), l); }
KERNEL k_gdn_conv(const df_dev *g, const df_dlayer *l) { gdn_conv_body(tid(), g, l, -1, 0); }
KERNEL k_gdn_conv_b(const df_dev *g, const df_dlayer *l, SLOT_ARGS) {
    SLOT_OPEN;
#if defined(DF_PACKED)
    /* Four aligned taps for one channel fit in one vector. The
       lane takes its four channels in the original stripe order. */
    const df_dev *d = AT(const df_dev *, g);
    if (d->S == 128 && d->dc == 4 && !(l->ssm_conv & 15)) {
        const int v = t >> 5, s = t & 31, n = 2 * d->nk + d->nvh;
        if (v >= n) return;
        const int ch = v * 128 + s;
        const float *x[4];
        UNROLL_ALL for (int i = 0; i < 4; i++) {
            const int p = sb + i - 3;
            x[i] = (p < 0 ? CF(l->cs) + (p + 3) * 128 * n : CF(g->a + (u64)p * slab)) + ch;
        }
        const v4f *wc = (const v4f *)l->ssm_conv + ch;
        float z[4], sq = 0.0f;
        UNROLL_ALL for (int q = 0; q < 4; q++) {
            const v4f w = wc[32 * q];
            float a = 0.0f;
            UNROLL_ALL for (int i = 0; i < 4; i++) a = FMA(x[i][32 * q], w[i], a);
            z[q] = silu1(a);
            sq = FMA(z[q], z[q], sq);
        }
        const int qk = v < 2 * d->nk;
        const float rr = qk ? 1.0f / SQRT(wsum(sq, s) / 128.0f + d->epsn) : 0.0f;
        UNROLL_ALL for (int q = 0; q < 4; q++)
            MF(d->c)[ch + 32 * q] = qk ? (z[q] * rr) * d->isn : z[q];
        return;
    }
    /* The uncommon width or tap count takes one channel at a time.
       No state history changes inside this pass. */
    const int v = t >> 5, s = t & 31, S = d->S, dc = d->dc;
    const int n = 2 * d->nk + d->nvh;
    if (v >= n) return;
    const float *wc = CF(l->ssm_conv);
    float sq = 0.0f;
    LOOP1 for (int i = s; i < S; i += 32) {
        const int ch = v * S + i;
        float a = 0.0f;
        LOOP1 for (int j = 0; j < dc; j++) {
            const int p = sb + j - (dc - 1);
            const float *x = p < 0 ? CF(l->cs) + (p + dc - 1) * S * n : CF(g->a + (u64)p * slab);
            a = FMA(x[ch], wc[j + dc * ch], a);
        }
        const float z = silu1(a);
        MF(d->c)[ch] = z;
        sq = FMA(z, z, sq);
    }
    if (v < 2 * d->nk) {
        const float rr = 1.0f / SQRT(wsum(sq, s) / (float)S + d->epsn);
        LOOP1 for (int i = s; i < S; i += 32) {
            const int ch = v * S + i;
            MF(d->c)[ch] = (MF(d->c)[ch] * rr) * d->isn;
        }
    }
#else
    gdn_conv_body(t, AT(const df_dev *, g), l, sb, slab);
#endif
}

/* Snapshots of the recurrent state (MTP verify passes, df_card.c): with sd not 0, the state after
   position b of a pass, b < nslot - 1, also goes to its live address + sd + b * ss bytes. */
#define SNAP(T, p, b) ((T)((u64)(p) + sd + (u64)(b) * ss))

/* Thread per channel, after k_gdn_conv_b: the history takes the inputs of the launch's last
   positions (g is its first). A thread reads its channel's columns, then writes them; the
   snapshots first, since they read history columns the last write replaces. */
KERNEL k_gdn_hist_b(const df_dev *g, const df_dlayer *l, int nslot, u64 slab, u64 sd, u64 ss) {
    int ch = tid(), dc = g->dc, cd = (2 * g->nk + g->nvh) * g->S;
    if (ch >= cd) return;
    float *hist = MF(l->cs), v[3];
    if (sd) LOOP1 for (int b = 0; b + 1 < nslot; b++)
        UNROLL_ALL for (int i = 0; i < 3; i++) if (i < dc - 1) {
            int q = b + 1 - (dc - 1) + i;
            SNAP(float *, hist, b)[(u64)i * cd + ch] = q < 0 ? hist[(u64)(i + b + 1) * cd + ch] : CF(g->a + (u64)q * slab)[ch];
        }
    UNROLL_ALL for (int i = 0; i < 3; i++) if (i < dc - 1) {
        int q = nslot - (dc - 1) + i;
        v[i] = q < 0 ? hist[(u64)(i + nslot) * cd + ch] : CF(g->a + (u64)q * slab)[ch];
    }
    UNROLL_ALL for (int i = 0; i < 3; i++) if (i < dc - 1) hist[(u64)i * cd + ch] = v[i];
}

/* Warp per state row (h, j): delta = (v - (decayed row . k)) * beta; row = decayed row + k * delta;
   out = (row . q) / sqrt(S). The row is written after the second reduction. */
KERNEL k_gdn_ab(const df_dev *g, const df_dlayer *l) {
    int t = tid(), w = t >> 5, s = t & 31, S = g->S, h = w / S, j = w % S;
    if (h >= g->nvh) return;
    int kd = S * g->nk;
    const float *conv = CF(g->c), *qh = conv + (h % g->nk) * S, *kh = conv + kd + (h % g->nk) * S, *vh = conv + 2 * kd + h * S;
    float *row = MF(l->st) + ((u64)h * S + j) * S;
    float eg = CF(g->eg)[h], acc = 0.0f;
    for (int i = s; i < S; i += 32) acc = FMA(row[i] * eg, kh[i], acc);
    float dj = (vh[j] - wsum(acc, s)) * CF(g->beta)[h];
    acc = 0.0f;
    for (int i = s; i < S; i += 32) acc = FMA(FMA(kh[i], dj, row[i] * eg), qh[i], acc);
    float o = wsum(acc, s);
    for (int i = s; i < S; i += 32) row[i] = FMA(kh[i], dj, row[i] * eg);
    if (s == 0) MF(g->b)[h * S + j] = o * g->isn;
}
/* The same for the positions of a prefill launch, in order, in one launch (g is its first): a row
   depends on the row before it, so a warp keeps DF_GR rows of a head in registers from one position
   to the next (a lane holds its stripe of each: at most DF_GQ elements, S <= 32 DF_GQ) and writes
   them after the last. In the general case the two trees use shared memory. Lane r leaves with row r's
   sum, and hands its delta to the other lanes the same way. A position's inputs are read while the
   position before it is computed: the warp is alone with its chain, and nothing else hides a read. */
#define GDN_IN(K, Q, V, EG, BE, b_) do { \
    const u64 so_ = (u64)(b_) * slab; \
    const float *conv_ = CF(g->c + so_); \
    UNROLL_ALL for (int q = 0; q < DF_GQ; q++) if (s + 32 * q < S) { K[q] = conv_[kd + ko + s + 32 * q]; Q[q] = conv_[ko + s + 32 * q]; } \
    V = conv_[2 * kd + h * S + js]; EG = CF(g->eg + so_)[h]; BE = CF(g->beta + so_)[h]; \
} while (0)
#if defined(DF_PACKED) && DF_GR == 8 && DF_GQ == 4
/* Lane s keeps stripe s of row (s >> 2) ^ r in register r. At distance
   4 * d, the neighbor has the matching row in register r + d. No row
   selection is needed before the shuffle. The last two distances put
   the same row sum in all four adjacent lanes. */
DEV float gdn_row_sum(float *v, int s) {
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
DEV gdn_input gdn_read(const df_dev *g, int h, int j, int s, int b, u64 slab) {
    const int kd = 128 * g->nk, ko = 128 * (h % g->nk);
    const u64 so = (u64)b * slab;
    const float *c = CF(g->c + so);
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
#endif
KERNEL k_gdn_ab_b(const df_dev *g, const df_dlayer *l, int nslot, u64 slab, u64 sd, u64 ss) {
    const int t = tid(), w = t >> 5, s = t & 31, S = g->S, nw = (S + DF_GR - 1) / DF_GR, h = w / nw, j0 = DF_GR * (w % nw);
    if (h >= g->nvh) return;
#if defined(DF_PACKED) && DF_GR == 8 && DF_GQ == 4
    if (S == 128 && nslot > 0) {
        const int row = s >> 2, j = j0 + row;
        float *st = MF(l->st) + ((u64)h * 128 + j0) * 128 + s;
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
            if (sd && b + 1 < nslot)
                UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int q = 0; q < 4; q++)
                    SNAP(float *, st, b)[128 * (row ^ r) + 32 * q] = a[r][q];
        }
        UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int q = 0; q < 4; q++)
            st[128 * (row ^ r) + 32 * q] = a[r][q];
        return;
    }
#endif
    const int kd = S * g->nk, ko = (h % g->nk) * S, js = j0 + s < S ? j0 + s : S - 1;
    float *st = MF(l->st) + (u64)h * S * S, *sm = SM_WARP(), rv[DF_GR][DF_GQ];
    float kn[DF_GQ], qn[DF_GQ], vn, en, bn;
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
        sm[s] = (vj - trees32(acc, DF_GR, s)) * be;
        WSYNC();
        UNROLL_ALL for (int r = 0; r < DF_GR; r++) dj[r] = sm[r];
        WSYNC();
        UNROLL_ALL for (int i = 0; i < DF_GR; i++) acc[i] = 0.0f;
        UNROLL_ALL for (int q = 0; q < DF_GQ; q++) if (s + 32 * q < S)
            UNROLL_ALL for (int r = 0; r < DF_GR; r++) { rv[r][q] = FMA(kq[q], dj[r], d[r][q]); acc[r] = FMA(rv[r][q], qv[q], acc[r]); }
        const float o = trees32(acc, DF_GR, s);
        if (s < DF_GR && j0 + s < S) MF(g->b + (u64)b * slab)[h * S + j0 + s] = o * g->isn;
        if (sd && b + 1 < nslot)
            UNROLL_ALL for (int r = 0; r < DF_GR; r++) UNROLL_ALL for (int q = 0; q < DF_GQ; q++)
                if (j0 + r < S && s + 32 * q < S) SNAP(float *, st, b)[(u64)(j0 + r) * S + s + 32 * q] = rv[r][q];
    }
    UNROLL_ALL for (int r = 0; r < DF_GR; r++) UNROLL_ALL for (int q = 0; q < DF_GQ; q++)
        if (j0 + r < S && s + 32 * q < S) st[(u64)(j0 + r) * S + s + 32 * q] = rv[r][q];
}

/* The same for the positions of a short pass (at most DF_GW; an MTP verify pass), in order, in one
   launch (g is its first): k_gdn_ab's warp per state row and its arithmetic for each position, the
   row held in registers from one position to the next and the next position's inputs read ahead;
   with sd, the snapshots after every position but the last. In a short pass k_gdn_ab_b's fewer warps
   each wait on DF_GR rows times the positions. */
KERNEL k_gdn_ab_w(const df_dev *g, const df_dlayer *l, int nslot, u64 slab, u64 sd, u64 ss) {
    const int t = tid(), w = t >> 5, s = t & 31, S = g->S, h = w / S, js = w % S;
    if (h >= g->nvh) return;
    const int kd = S * g->nk, ko = (h % g->nk) * S;
    float *row = MF(l->st) + ((u64)h * S + js) * S, r[DF_GQ], kn[DF_GQ], qn[DF_GQ], vn, en, bn;
    UNROLL_ALL for (int q = 0; q < DF_GQ; q++) { kn[q] = qn[q] = 0.0f; r[q] = s + 32 * q < S ? row[s + 32 * q] : 0.0f; }
    GDN_IN(kn, qn, vn, en, bn, 0);
    LOOP1 for (int b = 0; b < nslot; b++) {
        float kq[DF_GQ], qv[DF_GQ], d[DF_GQ], acc = 0.0f;
        const float vj = vn, eg = en, be = bn;
        UNROLL_ALL for (int q = 0; q < DF_GQ; q++) { kq[q] = kn[q]; qv[q] = qn[q]; }
        if (b + 1 < nslot) GDN_IN(kn, qn, vn, en, bn, b + 1);
        UNROLL_ALL for (int q = 0; q < DF_GQ; q++) if (s + 32 * q < S) { d[q] = r[q] * eg; acc = FMA(d[q], kq[q], acc); }
        const float dj = (vj - wsum(acc, s)) * be;
        acc = 0.0f;
        UNROLL_ALL for (int q = 0; q < DF_GQ; q++) if (s + 32 * q < S) { r[q] = FMA(kq[q], dj, d[q]); acc = FMA(r[q], qv[q], acc); }
        const float o = wsum(acc, s);
        if (s == 0) MF(g->b + (u64)b * slab)[h * S + js] = o * g->isn;
        if (sd && b + 1 < nslot) UNROLL_ALL for (int q = 0; q < DF_GQ; q++) if (s + 32 * q < S) SNAP(float *, row, b)[s + 32 * q] = r[q];
    }
    UNROLL_ALL for (int q = 0; q < DF_GQ; q++) if (s + 32 * q < S) row[s + 32 * q] = r[q];
}

#ifdef DF_PACKED
/* A coded step or pass uses one warp per run. Each of those warps computes
   the same norm of the head. Without codes, one warp per head. */
DEV void gdn_norm_body(int t, const df_dev *g, const df_dlayer *l, u8 *xq) {
    const int w = t >> 5, s = t & 31, S = g->S, h = xq ? 32 * w / S : w;
    if (h >= g->nvh) return;
    float *o = MF(g->b) + h * S;
    const float *z = CF(g->a) + (2 * g->nk + g->nvh) * S + h * S, *nw = CF(l->ssm_norm);
    float acc = 0.0f;
    for (int i = s; i < S; i += 32) acc = FMA(o[i], o[i], acc);
    float rr = 1.0f / SQRT(wsum(acc, s) / (float)S + g->eps);
    /* The coded product reads xq alone. Keep o unchanged so all
       warps computing this head's norm see the same input. */
    if (xq) {
        const int i = 32 * w - h * S + s;
        const float v = ((o[i] * rr) * nw[i]) * sigmoid1(z[i]);
        act32_run(v, xq, g->nvh * S, w, s);
    } else {
        for (int i = s; i < S; i += 32) o[i] = ((o[i] * rr) * nw[i]) * sigmoid1(z[i]);
    }
}
KERNEL k_gdn_norm_code(const df_dev *g, const df_dlayer *l, u8 *xq) { gdn_norm_body(tid(), g, l, xq); }
KERNEL k_gdn_norm_code_b(const df_dev *g, const df_dlayer *l, u8 *xq, SLOT_ARGS) {
    SLOT_OPEN;
    gdn_norm_body(t, AT(const df_dev *, g), l, xq ? AT(u8 *, xq) : 0);
}
#else
/* Warp per value head: out = rms_norm(out) * ssm_norm * sigmoid(z). */
DEV void gdn_norm_body(int t, const df_dev *g, const df_dlayer *l) {
    int h = t >> 5, s = t & 31, S = g->S;
    if (h >= g->nvh) return;
    float *o = MF(g->b) + h * S;
    const float *z = CF(g->a) + (2 * g->nk + g->nvh) * S + h * S, *nw = CF(l->ssm_norm);
    float acc = 0.0f;
    for (int i = s; i < S; i += 32) acc = FMA(o[i], o[i], acc);
    float rr = 1.0f / SQRT(wsum(acc, s) / (float)S + g->eps);
    for (int i = s; i < S; i += 32) o[i] = ((o[i] * rr) * nw[i]) * sigmoid1(z[i]);
}
K_GL(k_gdn_norm, gdn_norm_body)
#endif

/* ---- softmax, warp per vector: max, pinned exp, L-4 sum, divide ---- */
/* Vector w of nvec, a block of DF_SMW warps (t: the thread's place among the launch's vectors). The
   softmax of one warp: lane s adds exp1(x[k] - m) for k = s, s + 32, .. in order, then the L-4 tree,
   and y[k] = exp1(x[k] - m) / sum, m the largest value (its share of each thread, then the warps').
   The exponentials are taken side by side by every warp into the block's shared memory (into y
   past its 32 KiB), then warp 0 adds them in that order and every warp divides its share. Same
   bytes as one warp: max is exact, and the sign of a zero m does not reach exp1. */
DEV void softmax_body(int t, const float *x, float *y, const int *np, int nvec, int stride) {
    const int w = t / (32 * DF_SMW), q = (t >> 5) % DF_SMW, s = t & 31, n = *np;
    if (w >= nvec) return;      /* whole blocks: a block is one vector */
    x += (u64)w * stride; y += (u64)w * stride;
    float *sb = SM_BLOCK(), *e = n <= 1024 * DF_SMW ? SM_WARP() - 1024 * q : y;
    float m = bits_f32(0xFF800000u);
    for (int k = 32 * q + s; k < n; k += 32 * DF_SMW) if (x[k] > m) m = x[k];
    m = wmax(m, s);
    if (s == 0) sb[q] = m;
    BSYNC();
    m = sb[0];
    for (int i = 1; i < DF_SMW; i++) if (sb[i] > m) m = sb[i];
    for (int k = 32 * q + s; k < n; k += 32 * DF_SMW) e[k] = exp1(x[k] - m);
    BSYNC();
    if (q == 0) {
        float acc = 0.0f;
        for (int k = s; k < n; k += 32) acc = acc + e[k];
        const float sum = wsum(acc, s);
        if (s == 0) sb[DF_SMW] = sum;
    }
    BSYNC();
    const float sum = sb[DF_SMW];
    for (int k = 32 * q + s; k < n; k += 32 * DF_SMW) y[k] = e[k] / sum;
}
KERNEL k_softmax(const float *x, float *y, const int *np, int nvec, int stride) { softmax_body(tid(), x, y, np, nvec, stride); }
/* The one-warp form a vector (--attn 0). */
KERNEL k_softmax1(const float *x, float *y, const int *np, int nvec, int stride) {
    int w = tid() >> 5, s = tid() & 31, n = *np;
    if (w >= nvec) return;
    x += (u64)w * stride; y += (u64)w * stride;
    float m = bits_f32(0xFF800000u), acc = 0.0f;
    for (int k = s; k < n; k += 32) if (x[k] > m) m = x[k];
    m = wmax(m, s);
    for (int k = s; k < n; k += 32) acc = acc + exp1(x[k] - m);
    float sum = wsum(acc, s);
    for (int k = s; k < n; k += 32) y[k] = exp1(x[k] - m) / sum;
}
KERNEL k_softmax_b(const float *x, float *y, const int *np, int nvec, int stride, SLOT_ARGS) {
    SLOT_OPEN; softmax_body(t, AT(const float *, x), AT(float *, y), AT(const int *, np), nvec, stride);
}

/* ---- FFN ---- */

#ifdef DF_PACKED
/* Each warp ranks a consecutive group within a stripe of 32 experts.
   Compare the rounded probabilities, with lower index first on ties. */
DEV void route_body(int t, const df_dev *g, const float *x, const int *np, int group) {
    const int first = (t >> 5) * group, s = t & 31, n = *np;
    if (first >= n) return;
    float m = bits_f32(0xFF800000u), acc = 0.0f, e[8], mine = 0.0f;
    UNROLL_ALL for (int q = 0; q < 8; q++) { int k = s + 32 * q; e[q] = k < n ? x[k] : m; }
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n && e[q] > m) m = e[q];
    m = wmax(m, s);
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n) { e[q] = exp1(e[q] - m); acc = acc + e[q]; }
    float sum = wsum(acc, s);
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n) { e[q] = e[q] / sum; if (q == first >> 5) mine = e[q]; }
    UNROLL_ALL for (int a = 0; a < group; a++) {
        const int i = first + a;
        if (i < n) {
            const float pi = wget(mine, s, i & 31);
            int cnt = 0;
            UNROLL_ALL for (int q = 0; q < 8; q++) {
                const int k = s + 32 * q;
                if (k < n) cnt += e[q] > pi || (e[q] == pi && k < i);
            }
            const int rank = (int)wsum((float)cnt, s);
            if (s == 0 && rank < g->n_used) { MI(g->pick)[rank] = i; MF(g->pw)[rank] = pi; }
        }
    }
}
#if defined(DF_TIER_ROUTE) && !defined(DF_SM80)
/* One block of sixteen warps, each ranking sixteen adjacent experts. No
   group crosses a stripe. The same rounded probabilities decide the ties. */
KERNEL k_tier_route(df_tier *m,const df_dev *g,const float *x,const int *np) {
    route_body(tid(),g,x,np,16);
    __nvvm_barrier_sync(0);
    tier_step_body(m,(const int *)g->pick);
}
#endif
KERNEL k_route_group(const df_dev *g, const float *x, const int *np) { route_body(tid(), g, x, np, 1); }
KERNEL k_route_group_b(const df_dev *g, const float *x, const int *np, SLOT_ARGS) {
    /* One warp computes the probabilities once for the position.
       Rank the rounded probabilities, including ties after rounding. */
    if (g->n_used == 8 && g->n_expert >= 8) {
        const int p = tid() >> 5, s = tid() & 31;
        if (p >= nslot) return;
        const int n = *AT_I(const int *, np, p);
        const df_dev *d = AT_I(const df_dev *, g, p);
        const float *logits = AT_I(const float *, x, p);
        float m = bits_f32(0xff800000u), acc = 0.0f, e[8];
        UNROLL_ALL for (int q = 0; q < 8; q++) {
            const int k = s + 32 * q;
            e[q] = k < n ? logits[k] : m;
            if (k < n && e[q] > m) m = e[q];
        }
        m = wmax(m, s);
        UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n) {
            e[q] = exp1(e[q] - m);
            acc = acc + e[q];
        }
        const float sum = wsum(acc, s);
        /* Preserve the general route for nonfinite inputs. */
        if (!(sum > 0.0f)) {
            for (int j = s; j < per; j += 32) route_body(j, d, logits, AT_I(const int *, np, p), 8);
            return;
        }
        /* Nonnegative binary32 probabilities have the same order as
           their integer bits. The sentinel -1 sorts below positive zero.
           The second reduction selects the lowest tied expert index. */
        int keys[8];
        UNROLL_ALL for (int q = 0; q < 8; q++) keys[q] = s + 32 * q < n ? __builtin_bit_cast(int, e[q] / sum) : -1;
        LOOP1 for (int i = 0; i < 8; i++) {
            int win = -1;
            UNROLL_ALL for (int q = 0; q < 8; q++) if (keys[q] > win) win = keys[q];
            UNROLL_ALL for (int h = 16; h; h >>= 1) {
                const int o = __builtin_bit_cast(int, wget(bits_f32((u32)win), s, s ^ h));
                if (o > win) win = o;
            }
            int k = 256;
            UNROLL_ALL for (int q = 7; q >= 0; q--) if (keys[q] == win) k = s + 32 * q;
            UNROLL_ALL for (int h = 16; h; h >>= 1) {
                const int o = __builtin_bit_cast(int, wget(bits_f32((u32)k), s, s ^ h));
                if (o < k) k = o;
            }
            if (!s) {
                MI(d->pick)[i] = k;
                MF(d->pw)[i] = bits_f32((u32)win);
            }
            UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q == k) keys[q] = -1;
        }
        return;
    }
    SLOT_OPEN;
    route_body(t, AT(const df_dev *, g), AT(const float *, x), AT(const int *, np), 8);
}
#else
/* The router's tail, warp per expert i: the softmax of the logits by the operations of k_softmax
   (every warp computes the same probabilities; lane s holds those of its stripe), then the rank of
   expert i under L-7 (larger probability first, then lower index). The n_used first write their
   index and probability. At most 256 experts. */
DEV void route_body(int t, const df_dev *g, const float *x, const int *np) {
    int i = t >> 5, s = t & 31, n = *np, cnt = 0;
    if (i >= n) return;
    float m = bits_f32(0xFF800000u), acc = 0.0f, e[8], mine = 0.0f;
    UNROLL_ALL for (int q = 0; q < 8; q++) { int k = s + 32 * q; e[q] = k < n ? x[k] : m; }
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n && e[q] > m) m = e[q];
    m = wmax(m, s);
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n) { e[q] = exp1(e[q] - m); acc = acc + e[q]; }
    float sum = wsum(acc, s);
    UNROLL_ALL for (int q = 0; q < 8; q++) if (s + 32 * q < n) { e[q] = e[q] / sum; if (q == i >> 5) mine = e[q]; }
    float pi = wget(mine, s, i & 31);
    UNROLL_ALL for (int q = 0; q < 8; q++) { int k = s + 32 * q; if (k < n) cnt += e[q] > pi || (e[q] == pi && k < i); }
    int rank = (int)wsum((float)cnt, s);                    /* a sum of small integers: exact in any order */
    if (s == 0 && rank < g->n_used) { MI(g->pick)[rank] = i; MF(g->pw)[rank] = pi; }
}
KERNEL k_route(const df_dev *g, const float *x, const int *np) { route_body(tid(), g, x, np); }
KERNEL k_route_b(const df_dev *g, const float *x, const int *np, SLOT_ARGS) { SLOT_OPEN; route_body(t, AT(const df_dev *, g), AT(const float *, x), AT(const int *, np)); }
#endif

/* The L-4 sum of the picked probabilities: n_used values in stripes 0 .., the rest +0, the fixed tree. */
#define PW(j) ((j) < U ? 0.0f + pw[j] : 0.0f)
#define PW16(j) (PW(j) + PW((j) + 16))
#define PW8(j) (PW16(j) + PW16((j) + 8))
#define PW4(j) (PW8(j) + PW8((j) + 4))
#define PW2(j) (PW4(j) + PW4((j) + 2))

/* The FFN's tail, warp per output element i: the down product of each picked expert and of the
   shared expert (jobs: n_used picked, then the shared one), the picked ones weighted and summed
   left to right, plus the shared one; the result joins the residual streams. */
DEV void ffn_out_body(int t, const df_dev *g, const df_job *jobs, int TE, int TS) {
    int i = t >> 5, s = t & 31, U = g->n_used;          /* U <= 32 (df_card_new) */
    if (i >= g->E) return;
    /* lane a < U holds picked expert a's probability, then its weight: the sum is PW2(0) + PW2(1) in
       every lane (wsum's tree is pw_sum's), and each weight is divided once instead of once a row */
    const float *pw = CF(g->pw), sg = CF(g->sg)[0];
    float wl = s < U ? 0.0f + pw[s] : 0.0f, ws = wsum(wl, s), acc = 0.0f;
    if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
    if (s < U) {
        wl = pw[s] / ws;
        if (g->expert_scale != 0.0f && g->expert_scale != 1.0f) wl = wl * g->expert_scale;
    }
    WALL(wv, wl);
#define FFN_ADD(a, y) do { \
        if ((a) == U) acc = acc + (y) * sg; \
        else { const float w = WAT(wv, wl, a); acc = (a) == 0 ? (y) * w : acc + (y) * w; } } while (0)
    const int nt = (jobs[0].n_in > jobs[U].n_in ? jobs[0].n_in : jobs[U].n_in) / 32;
    if (TE >= 0 || (CODED(TYPE_OF(jobs, TE)) && CODED(TYPE_OF(jobs + U, TS)) && nt <= 16)) {    /* the jobs' rows side by side; a kernel of fixed types is launched for such rows only */
        const int L = GRP_L(nt), G = 32 / L;
        for (int a0 = 0; a0 <= U; a0 += G) {
            const int a = a0 + (s >> (L == 8 ? 3 : 4));
            float y = 0.0f;
            if (a <= U) {
                const df_job *b = jobs + a;
                u64 row = (u64)i;
                if (b->pick) row += (u64)EXPERT_POS(b, ((const int *)b->pick)[b->pick_i]) * (u64)b->pick_rows;
                y = lane_one(b, row, a == U ? TYPE_OF(b, TS) : TYPE_OF(b, TE), s & (L - 1), TE == 1001);
            }
            y = grp_sum(y, L, s);
            WALL(yy, y);
            for (int q = 0; q < G && a0 + q <= U; q++) { const float x = WAT(yy, y, q * L); FFN_ADD(a0 + q, x); }
        }
    } else for (int a = 0; a <= U; a++) {
        const df_job *b = jobs + a;
        u64 row = (u64)i;
        if (b->pick) row += (u64)EXPERT_POS(b, ((const int *)b->pick)[b->pick_i]) * (u64)b->pick_rows;
        float y;
        if (TE == TS) y = ROW_DOT(b, b->w, b->ws, row, 0, TYPE_OF(b, TE));
        else y = a == U ? ROW_DOT(b, b->w, b->ws, row, 0, TYPE_OF(b, TS)) : ROW_DOT(b, b->w, b->ws, row, 0, TYPE_OF(b, TE));
        FFN_ADD(a, y);
    }
    if (s == 0) res_add(g, i, acc);
}
K_GJ(k_ffn_out, ffn_out_body, -1, -1)
/* the picked experts in a K type of 4 or 5 bits, the shared expert in Q8_0 */
K_GJ(k_ffn_out_qk8, ffn_out_body, 12, 8)
/* the picked experts in GT1_XS or GT2_XS (edition 3), the shared expert in Q8_0 */
KERNEL k_ffn_out_gt8(const df_dev *g, const df_job *b) { gt_tab_fill(); ffn_out_body(tid(), g, b, 1001, 8); }
KERNEL k_ffn_out_gt8_b(const df_dev *g, const df_job *b, SLOT_ARGS) { gt_tab_fill(); SLOT_OPEN_W; ffn_out_body(t, AT(const df_dev *, g), AT(const df_job *, b), 1001, 8); }

#if defined(DF_TIER_STEP) && !defined(DF_SM80)
/* GT1 down rows always have two 256-weight GT2 blocks. Calculate the four
   pairs before the ordered weighted fold. The Q8 shared projection is last. */
#ifdef DF_TIER_RESOLVE
/* Eight experts, 512 output rows apiece. Each lane folds its two 32-value
   runs in the original order. The packed GT layout is checked at load. */
#ifdef DF_TIER_DIRECT
#if defined(DF_TIER_NIBBLE) && !defined(DF_EMU)
enum { TIER_TAB = 2 };
#else
enum { TIER_TAB = 1 };
#endif
template<int Type>
DEV void tier_gate_direct(const df_tier *m,const u8 *w,const u8 *w2,const u8 *q,float *y) {
#if defined(DF_TIER_NIBBLE) && !defined(DF_EMU)
    if (Type == 1002) gt_tab_fill4(); else
#endif
    gt_tab_fill();
    int s=tid()&31,r=tid()>>5,a=r>>9,i=r&511;
    const u64 rb=8*(Type==1002?116:64);
    u64 offset=((u64)m->request[DF_GATE_IDS+a]*512+i)*rb;
    float gate=lane_runs(Type,w+offset,0,0,q,2048,s,TIER_TAB);
    float up=lane_runs(Type,w2+offset,0,0,q,2048,s,TIER_TAB);
    float v=silu1(wsum(gate,s))*wsum(up,s);
    if (!s) y[r]=v;
}
KERNEL k_tier_gate1(const df_tier *m,const u8 *w,const u8 *w2,const u8 *q,float *y) {
    tier_gate_direct<1001>(m,w,w2,q,y);
}
KERNEL k_tier_gate2(const df_tier *m,const u8 *w,const u8 *w2,const u8 *q,float *y) {
    tier_gate_direct<1002>(m,w,w2,q,y);
}
KERNEL k_tier_mix_direct(const df_dev *g,const df_job *jobs,const df_tier *m,const u8 *down,const u8 *q0) {
#else
template<int Type>
DEV void tier_gate(const df_job *jobs,const df_tier *m) {
    gt_tab_fill();
    int s=tid()&31,r=tid()>>5,a=r>>9,i=r&511;
    const df_job *b=jobs+a;
    const u64 rb=8*(Type==1002?116:64);
    u64 offset=((u64)m->request[DF_GATE_IDS+a]*512+i)*rb;
    const u8 *q=(const u8 *)b->xq;
    float gate=lane_runs(Type,(const u8 *)b->w+offset,0,0,q,2048,s,1);
    float up=lane_runs(Type,(const u8 *)b->w2+offset,0,0,q,2048,s,1);
    float v=silu1(wsum(gate,s))*wsum(up,s);
    if (!s) MF(b->y)[i]=v;
}
KERNEL k_tier_gate1(const df_job *b,const df_tier *m) { tier_gate<1001>(b,m); }
KERNEL k_tier_gate2(const df_job *b,const df_tier *m) { tier_gate<1002>(b,m); }
KERNEL k_tier_mix_picked(const df_dev *g,const df_job *jobs,const df_tier *m) {
#endif
#else
KERNEL k_tier_mix(const df_dev *g,const df_job *jobs) {
#endif
#if defined(DF_TIER_NIBBLE) && defined(DF_TIER_DIRECT) && !defined(DF_EMU)
    gt_tab_fill4();
#else
    gt_tab_fill();
#endif
    int s=tid()&31,i=tid()>>5;
    if (i>=2048) return;
    const float *pw=CF(g->pw);
    float wl=s<8?0.0f+pw[s]:0.0f,ws=wsum(wl,s);
    if (ws<6.103515625e-5f) ws=6.103515625e-5f;
    if (s<8) {
        wl=pw[s]/ws;
        if (g->expert_scale!=0.0f && g->expert_scale!=1.0f) wl=wl*g->expert_scale;
    }
#ifndef DF_TIER_RESOLVE
    const int *pick=(const int *)jobs->pick,*map=(const int *)jobs->aux;
#endif
    float v[4];
    UNROLL_ALL for (int q=0;q<4;q++) {
        int a=2*q+(s>>4);
#ifdef DF_TIER_RESOLVE
        u64 row=(u64)m->request[DF_DOWN_IDS+a]*2048+i;
#else
        u64 row=(u64)map[pick[a]]*2048+i;
#endif
#ifdef DF_TIER_DIRECT
        run_t reg;
        run_load(1002,down+row*232,0,0,s&15,s&7,&reg,TIER_TAB);
        v[q]=run_term(1002,&reg,q0+768*a,512,s&15,0.0f);
#else
        v[q]=lane_one_t(1002,jobs+a,row,s&15,1);
#endif
    }
    float shared=s<16?lane_one_t(8,jobs+8,i,s,0):0.0f;
    float acc=0.0f;
    UNROLL_ALL for (int q=0;q<4;q++) {
        float y=grp_sum(v[q],16,s);
        float a=wget(y,s,0)*wget(wl,s,2*q);
        float b=wget(y,s,16)*wget(wl,s,2*q+1);
        acc=q==0?a:acc+a;
        acc=acc+b;
    }
    float z=grp_sum(shared,16,s);
    if (!s) res_add(g,i,acc+z*CF(g->sg)[0]);
}
#endif

/* ---- the attention cache's cell format (an experiment, DF_KV; not in LAW.md) ----
   Integers only. A run of 32 values (one head's dimensions 32 j .. 32 j + 31 of one cell) is held as
   integer codes and one exponent byte e (ks, vs): a value is code * 2^e, an exact widening.
   DF_KV 16: int16 codes, e = E - 14; 8: int8 codes, e = E - 6, with E = floor(log2 max |x|), and
   code = rne(x * 2^-e) clamped to +-32767 / +-127. 3: ternary codes (bytes), E = floor(log2 m) of
   m = mean |x| (the L-4 tree, then 2^-5), e = E or E + 1 when m >= 1.5 * 2^E (at most 127), and
   t = sign(x) where |x| > 2^(e-1). A run with a non-finite value: codes 0, e = -128 (it reads back
   NaN, and the refusal of L-1 sees it). A run below 2^-100: codes 0, e = 0. The only rounding is
   the rne of a store. df_kv_round (df_common.c) gives the CPU pass the same values. 0: binary32, the
   law. A kv module has the entry k_kv<DF_KV>, so the host can tell it apart. */
#ifndef DF_KV
#define DF_KV 0
#endif
#if DF_KV == 0
typedef const float *kvp;
#define KVK(l) CF((l)->kc)
#define KVV(l) CF((l)->vc)
#define KVI(l) CF((l)->ir)
#define KV4(p) (*(const v4f *)(p))
#else
#if DF_KV != 16 && DF_KV != 8 && DF_KV != 3
#error "DF_KV is 0, 16, 8 or 3"
#endif
#ifdef DF_EMU
#define KVM inline
#else
#define KVM __attribute__((device, always_inline)) inline
#endif
/* 2^e for the exponent byte; -128 marks a run that held a non-finite value */
DEV float kv_pow(int e) { return bits_f32(e == -128 ? 0x7FC00000u : (u32)(127 + e) << 23); }
DEV float kv_w(const u8 *c, const i8 *ex, long long i) {
#if DF_KV == 16
    return (float)(int)((const short *)c)[i] * kv_pow(ex[i >> 5]);
#else
    return (float)(int)(i8)c[i] * kv_pow(ex[i >> 5]);
#endif
}
/* the cache from element e on (element = cell * n_head_kv * head_dim + head * head_dim + dimension) */
struct kvp {
    const u8 *c; const i8 *ex; long long e;
    KVM kvp operator+(long long n) const { kvp r = {c, ex, e + n}; return r; }
    KVM float operator[](long long i) const { return kv_w(c, ex, e + i); }
};
DEV kvp kv_at(dptr c, dptr ex) { kvp r = {(const u8 *)c, (const i8 *)ex, 0}; return r; }
#define KVK(l) kv_at((l)->kc, (l)->ks)
#define KVV(l) kv_at((l)->vc, (l)->vs)
#define KVI(l) kv_at((l)->ir, (l)->is)
/* four values from element e (a multiple of 4: one run, one aligned load) */
DEV v4f kv_w4(kvp p) {
    v4f r;
    const float d = kv_pow(p.ex[p.e >> 5]);
#if DF_KV == 16
    const unsigned long long u = *(const unsigned long long *)(p.c + 2 * p.e);
    for (int j = 0; j < 4; j++) r[j] = (float)(int)(short)(unsigned short)(u >> (16 * j)) * d;
#else
    const u32 u = *(const u32 *)(p.c + p.e);
    for (int j = 0; j < 4; j++) r[j] = (float)(int)(i8)(u8)(u >> (8 * j)) * d;
#endif
    return r;
}
#define KV4(p) kv_w4(p)
/* Store element e0 + s of the run from element e0 (a multiple of 32), lane s holding its value v.
   Every lane of the warp comes here. */
DEV void kv_put(dptr c, dptr ex, u64 e0, float v, int s) {
    const float a = bits_f32(__builtin_bit_cast(u32, v) & 0x7FFFFFFFu);
    const float nbad = wsum(a - a == 0.0f ? 0.0f : 1.0f, s);
#if DF_KV == 3
    const float m = wsum(a, s) * 0x1p-5f;
#else
    const float m = wmax(a, s);
#endif
    int e = 0, q = 0;
    if (nbad > 0.0f) e = -128;
    else if (!(m < 0x1p-100f)) {
        const u32 mb = __builtin_bit_cast(u32, m);
        const int E = (int)(mb >> 23) - 127;
#if DF_KV == 3
        e = E + ((mb & 0x7FFFFFu) >= 0x400000u);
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
    ((short *)c)[e0 + s] = (short)q;
#else
    ((u8 *)c)[e0 + s] = (u8)(i8)q;
#endif
    if (s == 0) ((i8 *)ex)[e0 >> 5] = (i8)e;
}
#define KV_NAME2(n) k_kv##n
#define KV_NAME(n) KV_NAME2(n)
KERNEL KV_NAME(DF_KV)(const df_dev *g) { (void)g; }
#endif

/* ---- sparse attention (QSA) ---- */

/* rms_norm * weight, then RoPE on the first 64 elements. Lane s owns the pair (s, s + 32). */
DEV void norm_rope(const float *x, const float *nw, float *y, int n, float eps, const float *cs, int s) {
    float acc = 0.0f;
    for (int k = s; k < n; k += 32) acc = FMA(x[k], x[k], acc);
    float rr = 1.0f / SQRT(wsum(acc, s) / (float)n + eps);
    float x0 = (x[s] * rr) * nw[s], x1 = (x[s + 32] * rr) * nw[s + 32];
    for (int k = s + 64; k < n; k += 32) y[k] = (x[k] * rr) * nw[k];
    float c = cs[s], sn = cs[32 + s];
    y[s] = x0 * c - x1 * sn;
    y[s + 32] = x0 * sn + x1 * c;
}

/* Warps: the KV heads (into the K cache at p), the query heads, the indexer query heads. */
DEV void qsa_norm_body(int t, const df_dev *g, const df_dlayer *l) {
    int w = t >> 5, s = t & 31, hd = g->head_dim, nkv = g->n_head_kv, id = g->idx_dim, p = DF_STEP(g)[DF_ST_POS];
    const float *cs = CF(g->in) + g->E;
    if (w < nkv) {
#if DF_KV
        /* K normed and turned in place, then K and V (the slot's kv after K) into the cache by runs */
        float *kx = MF(g->kv) + w * hd;
        const float *vx = CF(g->kv) + nkv * hd + w * hd;
        const u64 e0 = (u64)p * (u64)(nkv * hd) + w * hd;
        norm_rope(kx, CF(l->k_norm), kx, hd, g->eps, cs, s);
        for (int k = 0; k < hd; k += 32) { kv_put(l->kc, l->ks, e0 + k, kx[k + s], s); kv_put(l->vc, l->vs, e0 + k, vx[k + s], s); }
        if (w == 0) {   /* the indexer's raw key (the slot's kv after V) */
            const float *ix = CF(g->kv) + 2 * nkv * hd;
            for (int k = 0; k < id; k += 32) kv_put(l->ir, l->is, (u64)p * (u64)id + k, ix[k + s], s);
        }
#else
        norm_rope(CF(g->kv) + w * hd, CF(l->k_norm), MF(l->kc) + (u64)p * (u64)(nkv * hd) + w * hd, hd, g->eps, cs, s);
#endif
    } else if (w < nkv + g->n_head) {
        int h = w - nkv;
        norm_rope(CF(g->qf) + h * 2 * hd, CF(l->q_norm), MF(g->qh) + h * hd, hd, g->eps, cs, s);
    } else if (w < nkv + g->n_head + g->idx_heads) {
        float *q = MF(g->qi) + (w - nkv - g->n_head) * id;
        norm_rope(q, CF(l->idx_q_norm), q, id, g->eps, cs, s);
    }
}
#if defined(DF_PACKED) && !defined(DF_SM80)
/* The mixer is finished and the next RMS launch overwrites xn.
   Each spare 8192-float vector holds 32 complete cells of a KV head,
   in dimension tiles of 16. Short passes retain the cache layout. */
DEV int use_value_copy(const df_dev *g, int nslot) {
    if (DF_KV) return 0;    /* the copy moves binary32 cells */
    const u64 rows = (u64)DF_STEP(g)[DF_ST_POS] + nslot;
    return g->head_dim == 256 && g->n_head_kv == 2 && !(g->kpool & 1)
        && (u64)g->E * g->hc >= 8192 && ((rows + 31) >> 5) * 2 <= (u64)nslot;
}
DEV void copy_values(const df_dev *g, const df_dlayer *l, int per, int nslot, u64 slab) {
    if (!use_value_copy(g, nslot)) return;
    const int s = tid() & 31, n = DF_STEP(g)[DF_ST_POS] + nslot;
    for (int j = tid() >> 5; j < 2 * n; j += (per >> 5) * nslot) {
        const int cell = j >> 1, head = j & 1;
        const int plane = 2 * (cell >> 5) + head;
        const float *src = CF(l->vc) + (u64)j * 256 + 8 * s;
        if (g->n_head == 16) {
            /* One plane holds 32 tiles of eight dimensions. Separate the
               two halves so a warp can fetch 32 cells with two reads. */
            float *tile = AT_I(float *, g->xn, plane) + 256 * s + 4 * (cell & 31);
            *(v4u *)tile = *(const v4u *)src;
            *(v4u *)(tile + 128) = *(const v4u *)(src + 4);
            continue;
        }
        float *dst = AT_I(float *, g->xn, plane) + 512 * (s >> 1) + 256 * (cell & 1)
                   + 128 * (s & 1) + 8 * ((cell >> 1) & 15);
        *(v4u *)dst = *(const v4u *)src;
        *(v4u *)(dst+4) = *(const v4u *)(src+4);
    }
}

KERNEL k_qsa_norm(const df_dev *g, const df_dlayer *l) { qsa_norm_body(tid(), g, l); }
KERNEL k_qsa_norm_b(const df_dev *g0, const df_dlayer *l, SLOT_ARGS) {
    SLOT_OPEN;
    const df_dev *g = AT(const df_dev *, g0);
    copy_values(g0, l, per, nslot, slab);

    /* Store the lane's query stripe at the address its logit warp
       will read, preserving the original query cache for decode. */
    const int h = (t >> 5) - g->n_head_kv, s = t & 31;
    if (h >= 0 && h < g->n_head && g->n_head == 8 * g->n_head_kv) {
        const int hd = g->head_dim;
        norm_rope(CF(g->qf) + h * 2 * hd, CF(l->q_norm), MF(g->qh) + (h ^ (s >> 2)) * hd,
                  hd, g->eps, CF(g->in) + g->E, s);
        return;
    }
    qsa_norm_body(t, g, l);
}
#else
K_GL(k_qsa_norm, qsa_norm_body)
#endif

DEV float pool1(kvp r0, int d, int id, int kp, float ik) {
    float acc = r0[d];
    for (int i = 1; i < kp; i++) acc = acc + r0[(u64)i * id + d];
    return acc * ik;
}

/* One warp: the pooled indexer key of the block that position p closes, when it closes one. */
DEV void qsa_pool_body(int t, const df_dev *g, const df_dlayer *l) {
    int s = t & 31, id = g->idx_dim, kp = g->kpool, p = DF_STEP(g)[DF_ST_POS];
    if (t >= 32 || (p + 1) % kp) return;
    const kvp r0 = KVI(l) + (u64)(p - kp + 1) * id;
    const float *nw = CF(l->idx_k_norm), *cs = CF(g->in) + g->E + 64;
    float *y = MF(l->ip) + (u64)(p / kp) * id, acc = 0.0f;
    for (int d = s; d < id; d += 32) { float v = pool1(r0, d, id, kp, g->ik); acc = FMA(v, v, acc); }
    float rr = 1.0f / SQRT(wsum(acc, s) / (float)id + g->eps);
    float x0 = (pool1(r0, s, id, kp, g->ik) * rr) * nw[s], x1 = (pool1(r0, s + 32, id, kp, g->ik) * rr) * nw[s + 32];
    for (int d = s + 64; d < id; d += 32) y[d] = (pool1(r0, d, id, kp, g->ik) * rr) * nw[d];
    float c = cs[s], sn = cs[32 + s];
    y[s] = x0 * c - x1 * sn;
    y[s + 32] = x0 * sn + x1 * c;
}
K_GL(k_qsa_pool, qsa_pool_body)

#if defined(DF_PACKED) && !defined(DF_SM80)

/* At distance d, each pair keeps half of its outputs. When a row
   index is already permuted by a lane bit the partner holds the
   matching row at j+d. The lower stripe is the left summand. */
template<int N, int L, int Perm>
DEV float qsa_fold(float *v, int s) {
    UNROLL_ALL for (int d = N / 2; d; d >>= 1) {
        const int hi = s & (d * L);
        UNROLL_ALL for (int j = 0; j < d; j++) {
            const float x = v[j], y = v[j + d];
            const float send = d >= Perm ? y : (hi ? x : y);
#ifdef DF_EMU
            const float z = wget(send, s, s ^ (d * L));
#else
            const float z = SHFL(send, d * L);
#endif
            v[j] = hi ? z + (d >= Perm ? x : y) : x + z;
        }
    }
    return v[0];
}
#endif

/* Warp per (indexer head, visible pool): pooled key . query. A position that keeps every cell
   (no selection) does nothing: in a prefill launch some positions select and some do not. */
DEV void qsa_dot_body(int t, const df_dev *g, const df_dlayer *l) {
    int nv = DF_STEP(g)[DF_ST_NV];
    if (DF_STEP(g)[DF_ST_IDENT]) return;
    int w = t >> 5, s = t & 31, id = g->idx_dim, h = w / nv, j = w % nv;
    if (h >= g->idx_heads) return;
    const float *k = CF(l->ip) + (u64)j * id, *q = CF(g->qi) + h * id;
    float acc = 0.0f;
    for (int i = s; i < id; i += 32) acc = FMA(k[i], q[i], acc);
    float v = wsum(acc, s);
    if (s == 0) MF(g->sd)[(u64)h * g->n_pool + j] = v;
}
#if defined(DF_PACKED) && !defined(DF_SM80)
KERNEL k_qsa_dot(const df_dev *g, const df_dlayer *l) { qsa_dot_body(tid(), g, l); }
/* Eight visible pools against four indexer heads. Lane s has stripe
   s of every sum. The first two exchanges keep the subgroup's heads
   and the last three keep successively smaller sets of pools. */
#ifdef DF_QSA_JOINT
template<bool join>
DEV void qsa_dot_tile(const df_dev *g0, const df_dlayer *l, SLOT_ARGS) {
#else
KERNEL k_qsa_dot_b(const df_dev *g0, const df_dlayer *l, SLOT_ARGS) {
#endif
    /* Rounding the last block up can cross the signed thread limit. */
    if (tid() < 0) return;
    if (g0->idx_dim != 128 || g0->idx_heads != 4) {
        SLOT_OPEN;
        qsa_dot_body(t, AT(const df_dev *, g0), l);
        return;
    }
    const int t = tid(), s = t & 31, wave = t >> 5;
    const int count = ((per >> 7) + 7) >> 3;
    if (wave >= count * nslot) return;
    const int sb = wave / count, j0 = 8 * (wave % count);
    const df_dev *g = AT_I(const df_dev *, g0, sb);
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
#ifdef DF_QSA_JOINT
    if (join) {
        /* Lanes k, k+8, k+16 and k+24 hold the four head outputs.
           Every lane participates, including the final partial tile. */
        float score=0.0f;
        int bad=0;
        UNROLL_ALL for (int h=0;h<4;h++) {
            const float dq=wget(y,s,8*h+(s&7));
            bad|=!(dq-dq==0.0f);
            score=FMA(gt_nn(dq,0.0f)?dq:0.0f,g->idx_w,score);
        }
        if (s<8 && k<nv) {
            MF(g->score)[k]=score;
            if (bad || !(score-score==0.0f)) MI(g->flag)[0]=1;
        }
        return;
    }
#endif
    if (k < nv) MF(g->sd)[(u64)(s >> 3) * g->n_pool + k] = y;
}
#ifdef DF_QSA_JOINT
KERNEL k_qsa_dot_b(const df_dev *g0, const df_dlayer *l, SLOT_ARGS) {
    qsa_dot_tile<false>(g0,l,per,nslot,slab);
}
KERNEL k_qsa_joint_b(const df_dev *g0, const df_dlayer *l, SLOT_ARGS) {
    qsa_dot_tile<true>(g0,l,per,nslot,slab);
}
#endif
#else
K_GL(k_qsa_dot, qsa_dot_body)
#endif

/* Thread per pool: score = fold over indexer heads of relu(dot) * weight. */
DEV void qsa_score_body(int j, const df_dev *g) {
    if (DF_STEP(g)[DF_ST_IDENT] || j >= DF_STEP(g)[DF_ST_NV]) return;
    float sc = 0.0f;
    int bad = 0;                        /* L-1: the relu would turn a NaN into 0, and the pick sees only the scores */
    for (int h = 0; h < g->idx_heads; h++) {
        float dq = CF(g->sd)[(u64)h * g->n_pool + j];
        bad |= !(dq - dq == 0.0f);
        sc = FMA(gt_nn(dq, 0.0f) ? dq : 0.0f, g->idx_w, sc);
    }
    bad |= !(sc - sc == 0.0f);
    MF(g->score)[j] = sc;
    if (bad) MI(g->flag)[0] = 1;
}
K_G(k_qsa_score, qsa_score_body)

/* The L-7 pick (larger score first, then lower index), by comparisons alone. A score is a sum of
   non-negative terms, so none is a NaN and the order is total. Warp per visible pool j: its rank
   is the count of pools ahead of it (lane s counts those of stripe s; a sum of small integers is
   exact in any order); sel[j] says whether it is one of the n_top kept. */
DEV void qsa_rank_body(int t, const df_dev *g) {
    int nv = DF_STEP(g)[DF_ST_NV], j = t >> 5, s = t & 31, cnt = 0;
    if (DF_STEP(g)[DF_ST_IDENT] || j >= nv) return;
    const float *sc = CF(g->score);
    float mine = sc[j];
    for (int i = s; i < nv; i += 32) cnt += sc[i] > mine || (sc[i] == mine && i < j);
    int rank = (int)wsum((float)cnt, s);
    if (s == 0) MI(g->sel)[j] = rank < (g->max_sel - g->kpool) / g->kpool;
}
K_G(k_qsa_rank, qsa_rank_body)
/* The same pick for a long row: a block of 32 warps per position (k_qsa_rank has every pool count
   every pool, nv squared work a position). The block bisects the 32 bits of the n_top-th largest key,
   then keeps the pools above it and, of those equal to it, the lowest indices: sel[j] = rank(j) <
   n_top, as k_qsa_rank. Keys order as the scores (sums of non-negative terms; -0 counts as +0).
   Counts are sums of small integers: exact in any order. Each thread of a block comes to every
   barrier, or none does (DF_ST_IDENT is the position's, so the block's). */
DEV u32 qsa_key(float v) {
    u32 u = __builtin_bit_cast(u32, v);
    if (u == 0x80000000u) u = 0;
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
#if defined(DF_QSA_RADIX) && !defined(DF_EMU) && !defined(DF_SM80)
#include "df_qsa_radix.cuh"
K_G(k_qsa_top, qsa_radix_body<false>)
#ifdef DF_QSA_COMPACT
K_G(k_qsa_keep, qsa_radix_body<true>)
#endif
#else
DEV int block_count(int n, int s, int w) {
    float *sb = SM_BLOCK();
    const float v = wsum((float)n, s);
    if (s == 0) sb[w] = v;
    BSYNC();
    int tot = 0;
    for (int i = 0; i < 32; i++) tot += (int)sb[i];
    BSYNC();
    return tot;
}
DEV void qsa_top_body(int t, const df_dev *g) {
    const int s = t & 31, w = t >> 5, nv = DF_STEP(g)[DF_ST_NV], n_top = (g->max_sel - g->kpool) / g->kpool;
    if (DF_STEP(g)[DF_ST_IDENT]) return;
    const float *sc = CF(g->score);
    int *sel = MI(g->sel);
    u32 T = 0;          /* the largest key with n_top or more keys at or above it */
    for (int b = 31; b >= 0; b--) {
        const u32 cand = T | 1u << b;
        int n = 0;
        for (int i = t; i < nv; i += 1024) n += qsa_key(sc[i]) >= cand;
        if (block_count(n, s, w) >= n_top) T = cand;
    }
    int n = 0, e = 0;
    for (int i = t; i < nv; i += 1024) { const u32 k = qsa_key(sc[i]); n += k > T; e += k == T; }
    const int need = n_top - block_count(n, s, w);
    if (block_count(e, s, w) == need) {         /* every key equal to T is kept */
        for (int i = t; i < nv; i += 1024) sel[i] = qsa_key(sc[i]) >= T;
        return;
    }
    int before = 0;     /* keys equal to T at indices below this tile of 1024 */
    for (int i0 = 0; i0 < nv; i0 += 1024) {
        const int i = i0 + t;
        const u32 k = i < nv ? qsa_key(sc[i]) : 0;
        const int f = i < nv && k == T;
        float pre = (float)f;                   /* inclusive count within the warp */
        UNROLL_ALL for (int d = 1; d < 32; d *= 2) {
            const float earlier = wget(pre, s, (s - d) & 31);
            if (s >= d) pre = pre + earlier;
        }
        float *sb = SM_BLOCK();
        const float wt = wget(pre, s, 31);
        if (s == 0) sb[w] = wt;
        BSYNC();
        int below = 0, tile = 0;
        for (int q = 0; q < 32; q++) { const int x = (int)sb[q]; below += q < w ? x : 0; tile += x; }
        BSYNC();
        if (i < nv) sel[i] = k > T || (f && before + below + (int)pre - 1 < need);
        before += tile;
    }
}
K_G(k_qsa_top, qsa_top_body)
#endif
/* The kept cells in ascending order. Warp per visible pool j, after k_qsa_rank: a kept pool's place
   is the count of kept pools before it, and lane k writes its cell k there (kpool <= 32). Warp 0
   also writes the cells of the open pool: the positions after the last closed pool, up to p. */
DEV void qsa_cells_body(int t, const df_dev *g) {
    int nv = DF_STEP(g)[DF_ST_NV], j = t >> 5, s = t & 31, kp = g->kpool, p = DF_STEP(g)[DF_ST_POS], cnt = 0;
    if (DF_STEP(g)[DF_ST_IDENT] || j >= nv) return;
    const int *sel = MI(g->sel);
    int *cells = MI(g->cells), n_tail = (p + 1) % kp;
    if (j == 0 && s < n_tail) cells[(g->max_sel - kp) / kp * kp + s] = p - (n_tail - 1) + s;
    if (!sel[j]) return;
    for (int i = s; i < j; i += 32) cnt += sel[i];
    int place = (int)wsum((float)cnt, s);
    if (s < kp) cells[place * kp + s] = j * kp + s;
}
#if defined(DF_PACKED) && !defined(DF_SM80)
KERNEL k_qsa_cells(const df_dev *g) { qsa_cells_body(tid(), g); }
/* A warp counts the kept pools before its 32 once. An inclusive
   scan then gives every selected pool its own destination. */
KERNEL k_qsa_cells_b(const df_dev *g0, SLOT_ARGS) {
    const int t = tid(), s = t & 31, wave = (u32)t >> 5;
    const int count = ((per >> 5) + 31) >> 5;
    if (wave >= count * nslot) return;
    const int sb = wave / count, j0 = 32 * (wave % count);
    const df_dev *g = AT_I(const df_dev *, g0, sb);
    const int nv = DF_STEP(g)[DF_ST_NV], kp = g->kpool;
    if (DF_STEP(g)[DF_ST_IDENT] || j0 >= nv) return;
    const int *sel = MI(g->sel);
    int *cells = MI(g->cells);
    const int p = DF_STEP(g)[DF_ST_POS], tail = (p + 1) % kp;
    if (!j0 && s < tail) cells[(g->max_sel - kp) / kp * kp + s] = p + 1 - tail + s;
    int cnt = 0;
    for (int i = s; i < j0; i += 32) cnt += sel[i];
    UNROLL_ALL for (int d = 16; d; d >>= 1)
        cnt += __builtin_bit_cast(int, wget(bits_f32((u32)cnt), s, s ^ d));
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
#else
K_G(k_qsa_cells, qsa_cells_body)
#endif

/* In a prefill pass: warp per (KV head, 32 kept cells), DF_LC cells at a time against the query
   heads that share the KV head: each logit = (k . q) * scale. A lane holds its stripe of every
   query (at most 8 heads of at most 256 elements) and of DF_LC keys; sum 8 c + r is cell c with
   head r. Cells past the end repeat the last one and are not written. */
#define DF_LC 4
DEV void qsa_logit_body(int t, const df_dev *g, const df_dlayer *l) {
    const int n_keep = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int w = t >> 5, s = t & 31, hd = g->head_dim, R = g->n_head / g->n_head_kv, J = hd >> 5;
    const int nw = (n_keep + 31) >> 5;
    if (w >= nw * g->n_head_kv) return;
    const int gk = w / nw, a0 = 32 * (w % nw);
    const u64 cell_sz = (u64)(g->n_head_kv * hd);
    const kvp kc = KVK(l) + gk * hd + s;
    const float *qh = CF(g->qh) + gk * R * hd + s;
    const int *cells = MI(g->cells);
    float q[8][8];
    UNROLL_ALL for (int r = 0; r < 8; r++) UNROLL_ALL for (int j = 0; j < 8; j++) q[r][j] = r < R && j < J ? qh[r * hd + 32 * j] : 0.0f;
    LOOP1 for (int a = a0; a < a0 + 32 && a < n_keep; a += DF_LC) {
        float acc[32];
        UNROLL_ALL for (int d = 0; d < 32; d++) acc[d] = 0.0f;
        UNROLL_ALL for (int c = 0; c < DF_LC; c++) {
            const int ac = a + c < n_keep ? a + c : n_keep - 1;
            const kvp k = kc + (u64)(ident ? ac : cells[ac]) * cell_sz;
            UNROLL_ALL for (int j = 0; j < 8; j++) if (j < J) {
                const float kv_ = k[32 * j];
                UNROLL_ALL for (int r = 0; r < 8; r++) acc[8 * c + r] = FMA(kv_, q[r][j], acc[8 * c + r]);
            }
        }
        const float v = trees32(acc, 32, s);
        const int c = s >> 3, r = s & 7;
        if (r < R && a + c < n_keep) MF(g->lg)[(u64)(gk * R + r) * g->max_sel + a + c] = v * g->kq_scale;
    }
}
/* A step has few warps on the card, so there a warp per (head, kept cell) is the faster form. */
DEV void qsa_logit1_body(int t, const df_dev *g, const df_dlayer *l) {
    int n_keep = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    int w = t >> 5, s = t & 31, hd = g->head_dim, h = w / n_keep, a = w % n_keep;
    if (h >= g->n_head) return;
    int cell = ident ? a : MI(g->cells)[a], gk = h / (g->n_head / g->n_head_kv);
    const kvp k = KVK(l) + (u64)cell * (u64)(g->n_head_kv * hd) + gk * hd;
    const float *q = CF(g->qh) + h * hd;
    float acc = 0.0f;
    for (int i = s; i < hd; i += 32) acc = FMA(k[i], q[i], acc);
    float v = wsum(acc, s);
    if (s == 0) MF(g->lg)[(u64)h * g->max_sel + a] = v * g->kq_scale;
}
KERNEL k_qsa_logit(const df_dev *g, const df_dlayer *l) { qsa_logit1_body(tid(), g, l); }
#if defined(DF_PACKED) && !defined(DF_SM80)
/* swz: the query was stored with lane s's stripe of head h at row h ^ (s >> 2) (a pass's k_qsa_norm_b
   with R = 8), else at row h (k_qsa_norm), and the lane reads row r ^ (s >> 2): the same values. */
DEV void qsa_logits(const df_dev *g, const df_dlayer *l, int nk, int R, int hd, int gk,
                    int n, int ident, int a0, int s, int swz) {
    const u64 step = (u64)nk * hd;
    const kvp kc = KVK(l) + gk * hd + s;
    const float *qh = CF(g->qh) + gk * R * hd + s;
    const int *cells = MI(g->cells);
    float q[8][8];
    UNROLL_ALL for (int r = 0; r < 8; r++) {
        const int u = swz ? r : r ^ (s >> 2);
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
/* A warp keeps a query tile for 32 cells. Four adjacent lanes
   write consecutive cells for the same head. */
KERNEL k_qsa_logit_b(const df_dev *g0, const df_dlayer *l, SLOT_ARGS) {
    const int t = tid(), s = t & 31, wave = t >> 5, count = per >> 5;
    if (wave >= count * nslot) return;
    const int first = (wave / count) & ~(8 - 1);
    const int m = nslot - first < 8 ? nslot - first : 8;
    const int rel = wave - first * count;
    const int sb = first + rel % m, w = rel / m;
    const df_dev *g = AT_I(const df_dev *, g0, sb);
    const int n = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int nk = g->n_head_kv, R = g->n_head / nk, hd = g->head_dim;
    const int a0 = 32 * (w / nk), gk = w % nk;
    if (a0 >= n) return;
    if (R == 8 && hd == 256) qsa_logits(g, l, nk, 8, 256, gk, n, ident, a0, s, 1);
    else qsa_logits(g, l, nk, R, hd, gk, n, ident, a0, s, R == 8);
}
/* A step's logits in the same form (--attn 4), a warp per (KV head, 32 cells): the query as k_qsa_norm
   leaves it. Blocks of 256 threads. */
KERNEL k_qsa_logit_s(const df_dev *g, const df_dlayer *l) {
    const int t = tid(), s = t & 31, w = t >> 5;
    const int n = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int nk = g->n_head_kv, R = g->n_head / nk, hd = g->head_dim;
    const int a0 = 32 * (w / nk), gk = w % nk;
    if (a0 >= n) return;
    if (R == 8 && hd == 256) qsa_logits(g, l, nk, 8, 256, gk, n, ident, a0, s, 0);
    else qsa_logits(g, l, nk, R, hd, gk, n, ident, a0, s, 0);
}
#else
KERNEL k_qsa_logit_b(const df_dev *g, const df_dlayer *l, SLOT_ARGS) { SLOT_OPEN; qsa_logit_body(t, AT(const df_dev *, g), l); }
KERNEL k_qsa_logit_s(const df_dev *g, const df_dlayer *l) { qsa_logit_body(tid(), g, l); }
#endif

/* The value sums of a step (k_qsa_val4's, k_qsa_val's), laid out for the cache's rows: a block of 32 warps per (DF_VH query heads of
   one KV head, 32 elements). Warp q holds lane q's chains (cells a = q, q + 32, .., in order) and
   thread s one element, so a warp reads 128 consecutive bytes of a cell; then warp r < DF_VH adds head
   r's 32 chains of each element in the L-4 tree, the sum wsum gives. Same bytes. */
KERNEL k_qsa_valc(const df_dev *g, const df_dlayer *l) {
    const int t = tid(), q = (t >> 5) & 31, s = t & 31, hd = g->head_dim, ng = hd >> 5;
    const int h0 = DF_VH * ((t >> 10) / ng), e = 32 * ((t >> 10) % ng) + s;
    if (h0 >= g->n_head) return;
    const int n_keep = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int gk = h0 / (g->n_head / g->n_head_kv);
    const u64 cell_sz = (u64)g->n_head_kv * hd;
    const kvp vc = KVV(l) + gk * hd + e;
    const float *aw = CF(g->aw) + (u64)h0 * g->max_sel;
    const int *cells = MI(g->cells);
    float acc[DF_VH];
    UNROLL_ALL for (int r = 0; r < DF_VH; r++) acc[r] = 0.0f;
    for (int a = q; a < n_keep; a += 32) {
        const float v = vc[(u64)(ident ? a : cells[a]) * cell_sz];
        UNROLL_ALL for (int r = 0; r < DF_VH; r++) acc[r] = FMA(aw[(u64)r * g->max_sel + a], v, acc[r]);
    }
    float *sm = SM_WARP() - 1024 * q;       /* the block's [head][chain][element] */
    UNROLL_ALL for (int r = 0; r < DF_VH; r++) sm[(r * 32 + q) * 32 + s] = acc[r];
    BSYNC();
    if (q < DF_VH) {
        float p[32];
        UNROLL_ALL for (int j = 0; j < 32; j++) p[j] = sm[(q * 32 + j) * 32 + s];
        const int h = h0 + q;
        MF(g->att)[h * hd + e] = tree32r(p) * sigmoid1(CF(g->qf)[h * 2 * hd + hd + e]);
    }
}

#ifdef DF_PACKED_QSA
static_assert(DF_VR == 4, "the packed value grid counts groups of four heads");

/* In a step each warp reads four adjacent elements of one head. The head
   width is a multiple of 32, so every v4f starts on a 16-byte boundary. */
KERNEL k_qsa_val4(const df_dev *g, const df_dlayer *l) {
    const int t = tid(), w = t >> 5, s = t & 31, hd = g->head_dim;
    const int h = (4 * w) / hd, d = (4 * w) % hd;
    if (h >= g->n_head) return;
    const int n_keep = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int gk = h / (g->n_head / g->n_head_kv);
    const u64 cell_sz = (u64)g->n_head_kv * hd;
    const float *aw = CF(g->aw) + (u64)h * g->max_sel;
    const kvp vc = KVV(l) + gk * hd + d;
    const int *cells = MI(g->cells);
    float acc[4] = {};
#ifdef __clang__
#pragma unroll 4
#endif
    for (int a = s; a < n_keep; a += 32) {
        const v4f v = KV4(vc + (u64)(ident ? a : cells[a]) * cell_sz);
        UNROLL_ALL for (int j = 0; j < 4; j++) acc[j] = FMA(aw[a], v[j], acc[j]);
    }
    UNROLL_ALL for (int j = 0; j < 4; j++) {
        const float o = wsum(acc[j], s);
        if (s == j) MF(g->att)[h * hd + d + j] = o * sigmoid1(CF(g->qf)[h * 2 * hd + hd + d + j]);
    }
}

#if defined(DF_PACKED) && !defined(DF_SM80)
/* Each lane takes two adjacent stripes and eight elements.
   Four heads share every read of the value cache. Adjacent lanes
   read consecutive float4s from the same cell. */
typedef u64 qsa_pair __attribute__((may_alias));
typedef int qsa_cells2 __attribute__((vector_size(8), may_alias));
DEV void qsa_value_pair(float x[2][16], const kvp vc, const float *aw) {
    v4f v[2];
    UNROLL_ALL for (int j = 0; j < 2; j++) v[j] = KV4(vc + 8 * j);
    UNROLL_ALL for (int r = 0; r < 4; r++) {
        const float weight = aw[r];
        UNROLL_ALL for (int j = 0; j < 8; j++) {
            const int i = r * 8 + j;
            x[i / 16][i % 16] = FMA(weight, v[j / 4][j % 4], x[i / 16][i % 16]);
        }
    }
}
/* One warp takes eight dimensions of all eight heads sharing a KV
   head. Lane s accumulates kept cells s mod 32 in ascending order. */
DEV void qsa_tile8(const df_dev *g0, const df_dev *g, int w, int s, u64 slab) {
    const int gk = w >> 5, dim = w & 31;
    const int n = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int *cells = MI(g->cells);
    const float *tile = AT_I(const float *, g0->xn, gk) + 256 * dim;
    const float *aw[8];
    UNROLL_ALL for (int r = 0; r < 8; r++) {
        aw[r] = CF(g->aw) + (u64)(8 * gk + r) * g->max_sel;
    }
    float acc[2][32] = {};
    LOOP1 for (int a = s; a < n; a += 32) {
        const int cell = ident ? a : cells[a];
        const float *src = AT_I(const float *, tile, 2 * (cell >> 5)) + 4 * (cell & 31);
        const v4f v[2] = {*(const v4f *)src, *(const v4f *)(src + 128)};
        UNROLL_ALL for (int r = 0; r < 8; r++) {
            const float wt = aw[r][a];
            UNROLL_ALL for (int j = 0; j < 8; j++)
                acc[r >> 2][8 * (r & 3) + j] = FMA(wt, v[j >> 2][j & 3], acc[r >> 2][8 * (r & 3) + j]);
        }
    }
    UNROLL_ALL for (int p = 0; p < 2; p++) {
        const float y = qsa_fold<32, 1, 32>(acc[p], s);
        const int h = 8 * gk + 4 * p + (s >> 3), d = 8 * dim + (s & 7);
        MF(g->att)[h * 256 + d] = y * sigmoid1(CF(g->qf)[h * 512 + 256 + d]);
    }
}
/* Keep room for the largest supported --block-wide launch. */
KERNEL
#ifndef DF_EMU
__attribute__((launch_bounds(512)))
#endif
k_qsa_val4_b(const df_dev *g0, const df_dlayer *l, SLOT_ARGS) {
    const int t = tid(), s = t & 31, wave = t >> 5;
    /* A warp processes 64 results, either four heads by sixteen
       dimensions or eight heads by eight. Half the grid is idle. */
    const int count = per >> 6;
    if (wave >= count * nslot) return;
    const int sb = wave / count, w = wave % count;
    const df_dev *g = AT_I(const df_dev *, g0, sb);
    const int hd = g->head_dim, nk = g->n_head_kv, R = g->n_head / nk;
    if (g0->n_head == 16 && use_value_copy(g0, nslot)) {
        qsa_tile8(g0, g, w, s, slab);
        return;
    }
    const int nr = (R + 3) / 4, nd = hd / 16, gk = w / (nd * nr);
    const int r0 = 4 * (w % nr), d0 = 16 * ((w / nr) % nd) + 4 * (s % 2);
    const int n = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int *cells = MI(g->cells);
    const u64 step = (u64)nk * hd;
    const kvp vc = KVV(l) + gk * hd + d0;
    const float *aw[4];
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

    /* For even pool widths an adjacent pair always lies within one
       pool. The open pool and any unaligned rows use the scalar tail. */
    if (use_value_copy(g0, nslot)) {
        const float *tile = AT_I(const float *, g0->xn, gk) + 512 * (d0 >> 4) + (d0 & 15);
        LOOP1 for (int b = 0; b < end; b += 32) {
            const int a = b + a0;
            const int cell = ident ? a : cells[a];
            const float *src = AT_I(const float *, tile, 2 * (cell >> 5)) + 8 * ((cell >> 1) & 15);
            v4f v[2][2];
            UNROLL_ALL for (int p = 0; p < 2; p++) UNROLL_ALL for (int j = 0; j < 2; j++)
                v[p][j] = *(const v4f *)(src + 256 * p + 128 * j);
            UNROLL_ALL for (int r = 0; r < 4; r++) {
                const u64 w = *(const qsa_pair *)(aw[r] + a);
                UNROLL_ALL for (int p = 0; p < 2; p++) {
                    const float wt = bits_f32((u32)(w >> (32 * p)));
                    UNROLL_ALL for (int j = 0; j < 8; j++) {
                        const int i = 8 * r + j;
                        acc[p][i / 16][i % 16] = FMA(wt, v[p][j / 4][j % 4], acc[p][i / 16][i % 16]);
                    }
                }
            }
        }
    } else
    LOOP1 for (int b = 0; b < end; b += 32) {
        const int a = b + a0;
        qsa_cells2 cell = {};
        if (!ident) cell = *(const qsa_cells2 *)(cells + a);
        float weight[4][2];
        UNROLL_ALL for (int r = 0; r < 4; r++) {
            const u64 v = *(const qsa_pair *)(aw[r] + a);
            weight[r][0] = bits_f32((u32)v);
            weight[r][1] = bits_f32((u32)(v >> 32));
        }
        UNROLL_ALL for (int p = 0; p < 2; p++) {
            float x[4];
            UNROLL_ALL for (int r = 0; r < 4; r++) x[r] = weight[r][p];
            qsa_value_pair(acc[p], vc + (u64)(ident ? a + p : cell[p]) * step, x);
        }
    }
    /* A short tail or an unaligned weight row uses individual reads. */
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
    /* Distances 16 through 2 cross lanes. Each lane adds the last pair. */
    UNROLL_ALL for (int k = 0; k < 2; k++) {
        float y[2];
        UNROLL_ALL for (int p = 0; p < 2; p++) y[p] = qsa_fold<16, 2, 8>(acc[p][k], s);
        y[0] = y[0] + y[1];
        const int i = 16 * k + stripe, r = r0 + i / 8, j = i % 8;
        const int h = gk * R + r, d = d0 + 8 * (j / 4) + j % 4;
        if (r < R) MF(g->att)[h * hd + d] = y[0] * sigmoid1(CF(g->qf)[h * 2 * hd + hd + d]);
    }
}
#else
/* In a pass a pair of lanes reads eight adjacent elements for four heads.
   One warp computes 32 outputs. Pair i holds stripes i and i + 16. */
DEV void val4_cell(float *acc, const float *const *aw, const kvp vc, u64 cell_sz, const int *cells, int ident, int a) {
    const v4f v = KV4(vc + (u64)(ident ? a : cells[a]) * cell_sz);
    UNROLL_ALL for (int r = 0; r < 4; r++) {
        const float weight = aw[r][a];
        UNROLL_ALL for (int j = 0; j < 4; j++) acc[4 * r + j] = FMA(weight, v[j], acc[4 * r + j]);
    }
}
KERNEL k_qsa_val4_b(const df_dev *g0, const df_dlayer *l, SLOT_ARGS) {
    SLOT_OPEN;
    const df_dev *g = AT(const df_dev *, g0);
    const int w = t >> 5, s = t & 31, stripe = s >> 1;
    const int hd = g->head_dim, R = g->n_head / g->n_head_kv;
    const int nd = hd / 8, nr = (R + 3) / 4, group = w / nd, gk = group / nr;
    if (gk >= g->n_head_kv) return;
    const int r0 = 4 * (group % nr), d0 = 8 * (w % nd) + 4 * (s & 1);
    const int n_keep = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const u64 cell_sz = (u64)g->n_head_kv * hd;
    const kvp vc = KVV(l) + gk * hd + d0;
    const float *aw[4];
    const int *cells = MI(g->cells);
    UNROLL_ALL for (int r = 0; r < 4; r++) {
        const int h = gk * R + (r0 + r < R ? r0 + r : R - 1);
        aw[r] = CF(g->aw) + (u64)h * g->max_sel;
    }
    float lo[16] = {}, hi[16] = {};
    int a = stripe;
    LOOP1 for (; a + 16 < n_keep; a += 32) {
        val4_cell(lo, aw, vc, cell_sz, cells, ident, a);
        val4_cell(hi, aw, vc, cell_sz, cells, ident, a + 16);
    }
    if (a < n_keep) val4_cell(lo, aw, vc, cell_sz, cells, ident, a);

    /* L-4 distance 16 is local. At each smaller distance the pair keeps
       half the outputs and sends the other half to its partner. All
       lanes shuffle, including padded heads in the last group. */
    UNROLL_ALL for (int i = 0; i < 16; i++) lo[i] = lo[i] + hi[i];
    UNROLL_ALL for (int gap = 8; gap; gap >>= 1) {
        const int upper = stripe & gap;
        UNROLL_ALL for (int j = 0; j < gap; j++) {
            const float x = lo[j], y = lo[j + gap];
            const float z = wget(upper ? x : y, s, s ^ (2 * gap));
            lo[j] = upper ? z + y : x + z;
        }
    }
    const int r = r0 + (stripe >> 2), d = d0 + (stripe & 3);
    if (r < R) {
        const int h = gk * R + r;
        MF(g->att)[h * hd + d] = lo[0] * sigmoid1(CF(g->qf)[h * 2 * hd + hd + d]);
    }
}
#endif
#else
/* In a prefill pass: warp per (KV head, DF_VR of its query heads, 32 elements), lane = element. For
   each (head, element) the L-4 reduction over the kept cells of weight * value, then the gate. A
   lane holds the 32 stripes of its sums and adds their tree itself (no shuffle); a cell's values
   are one line for the warp and its weights the same word for every lane. Heads and elements past
   the end are computed from the last one and not written. */
#define VAL_CELL(st) do { \
    const int a = a0 + (st); \
    const float v = vc[(u64)(ident ? a : cells[a]) * cell_sz]; \
    UNROLL_ALL for (int r = 0; r < DF_VR; r++) acc[r][st] = FMA(aw[r][a], v, acc[r][st]); \
} while (0)
DEV void qsa_val_body(int t, const df_dev *g, const df_dlayer *l) {
    const int n_keep = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    const int w = t >> 5, s = t & 31, hd = g->head_dim, R = g->n_head / g->n_head_kv;
    const int nd = (hd + 31) >> 5, nr = (R + DF_VR - 1) / DF_VR, gk = w / (nd * nr), r0 = DF_VR * ((w / nd) % nr), d = 32 * (w % nd) + s;
    if (gk >= g->n_head_kv) return;
    const u64 cell_sz = (u64)(g->n_head_kv * hd), ms = (u64)g->max_sel;
    const kvp vc = KVV(l) + gk * hd + (d < hd ? d : hd - 1);
    const float *aw[DF_VR];
    UNROLL_ALL for (int r = 0; r < DF_VR; r++) aw[r] = CF(g->aw) + (u64)(gk * R + (r0 + r < R ? r0 + r : R - 1)) * ms;
    const int *cells = MI(g->cells);
    float acc[DF_VR][32];
    UNROLL_ALL for (int r = 0; r < DF_VR; r++) UNROLL_ALL for (int st = 0; st < 32; st++) acc[r][st] = 0.0f;
    int a0 = 0;
    LOOP1 for (; a0 + 32 <= n_keep; a0 += 32) UNROLL_ALL for (int st = 0; st < 32; st++) VAL_CELL(st);
    UNROLL_ALL for (int st = 0; st < 32; st++) if (a0 + st < n_keep) VAL_CELL(st);
    UNROLL_ALL for (int r = 0; r < DF_VR; r++) {
        const float o = tree32r(acc[r]);
        const int h = gk * R + r0 + r;
        if (r0 + r < R && d < hd) MF(g->att)[h * hd + d] = o * sigmoid1(CF(g->qf)[h * 2 * hd + hd + d]);
    }
}
/* In a step: a warp per (head, element). */
DEV void qsa_val1_body(int t, const df_dev *g, const df_dlayer *l) {
    int n_keep = DF_STEP(g)[DF_ST_KEEP], ident = DF_STEP(g)[DF_ST_IDENT];
    int w = t >> 5, s = t & 31, hd = g->head_dim, h = w / hd, d = w % hd;
    if (h >= g->n_head) return;
    int gk = h / (g->n_head / g->n_head_kv);
    u64 cell_sz = (u64)(g->n_head_kv * hd);
    const float *aw = CF(g->aw) + (u64)h * g->max_sel;
    const kvp vc = KVV(l) + gk * hd + d;
    const int *cells = MI(g->cells);
    float acc = 0.0f;
    for (int a = s; a < n_keep; a += 32) acc = FMA(aw[a], vc[(u64)(ident ? a : cells[a]) * cell_sz], acc);
    float o = wsum(acc, s);
    if (s == 0) MF(g->att)[h * hd + d] = o * sigmoid1(CF(g->qf)[h * 2 * hd + hd + d]);
}
KERNEL k_qsa_val(const df_dev *g, const df_dlayer *l) { qsa_val1_body(tid(), g, l); }
KERNEL k_qsa_val_b(const df_dev *g, const df_dlayer *l, SLOT_ARGS) { SLOT_OPEN; qsa_val_body(t, AT(const df_dev *, g), l); }

#endif

/* ---- n-gram layer (PLE) ---- */

/* Warp per stream: gate the value by key . query, both rms-normed; then the norm for the conv. */
DEV void ple_gate_body(int t, const df_dev *g, const df_dlayer *l) {
    int w = t >> 5, s = t & 31, E = g->E;
    if (w >= g->hc) return;
    const float *key = CF(g->a) + w * E, *res = CF(g->res) + w * E, *val = CF(g->b);
    const float *nk = CF(l->ple_norm_key) + w * E, *nq = CF(l->ple_norm_query) + w * E, *nc = CF(l->ple_norm_conv) + w * E;
    float acc = 0.0f;
    for (int k = s; k < E; k += 32) acc = FMA(key[k], key[k], acc);
    float r1 = 1.0f / SQRT(wsum(acc, s) / (float)E + g->eps);
    acc = 0.0f;
    for (int k = s; k < E; k += 32) acc = FMA(res[k], res[k], acc);
    float r2 = 1.0f / SQRT(wsum(acc, s) / (float)E + g->eps);
    acc = 0.0f;
    for (int k = s; k < E; k += 32) acc = FMA((key[k] * r1) * nk[k], (res[k] * r2) * nq[k], acc);
    float sv = wsum(acc, s) * g->isq;
    int bad = !(sv - sv == 0.0f);       /* L-1: the gate would turn a non-finite argument into a finite value */
    float gate = sigmoid1(signed_sqrt1(sv, 1e-6f));
    acc = 0.0f;
    for (int k = s; k < E; k += 32) { float gv = val[k] * gate; acc = FMA(gv, gv, acc); }
    float r4 = 1.0f / SQRT(wsum(acc, s) / (float)E + g->eps);
    if (bad) MI(g->flag)[0] = 1;
    for (int k = s; k < E; k += 32) {
        float gv = val[k] * gate;
        MF(g->gated)[w * E + k] = gv;
        MF(g->nrm)[w * E + k] = (gv * r4) * nc[k];
    }
}
K_GL(k_ple_gate, ple_gate_body)

/* Thread per channel: causal dilated conv over the history, silu, into the residual. */
KERNEL k_ple_conv(const df_dev *g, const df_dlayer *l) {
    int ch = tid(), hcd = g->hc * g->E, Kc = g->ple_kern, dil = g->ple_ngram, hist = (Kc - 1) * dil;
    if (ch >= hcd) return;
    const float *nrm = CF(g->nrm), *wc = CF(l->ple_conv);
    float *ph = MF(l->ph), acc = 0.0f;
    for (int k = 0; k < Kc; k++) {
        int back = (Kc - 1 - k) * dil;
        float x = back == 0 ? nrm[ch] : ph[(u64)(hist - back) * hcd + ch];
        acc = FMA(wc[k + Kc * ch], x, acc);
    }
    MF(g->res)[ch] = CF(g->res)[ch] + (CF(g->gated)[ch] + silu1(acc));
    for (int r = 0; r + 1 < hist; r++) ph[(u64)r * hcd + ch] = ph[(u64)(r + 1) * hcd + ch];
    if (hist > 0) ph[(u64)(hist - 1) * hcd + ch] = nrm[ch];
}
/* The same for the positions of a prefill launch, thread per (position, channel): an input `back`
   positions before this one is that of position sb - back of the launch when there is one, else a
   history row; the history is left as it is and moves after the launch (k_ple_hist_b). */
KERNEL k_ple_conv_b(const df_dev *g0, const df_dlayer *l, SLOT_ARGS) {
    SLOT_OPEN;
    const df_dev *g = AT(const df_dev *, g0);
    int ch = t, hcd = g->hc * g->E, Kc = g->ple_kern, dil = g->ple_ngram, hist = (Kc - 1) * dil;
    if (ch >= hcd) return;
    const float *nrm = CF(g->nrm), *wc = CF(l->ple_conv), *ph = CF(l->ph);
    float acc = 0.0f;
    for (int k = 0; k < Kc; k++) {
        int back = (Kc - 1 - k) * dil;
        float x = back <= sb ? ((const float *)((u64)nrm - (u64)back * slab))[ch] : ph[(u64)(hist - back + sb) * hcd + ch];
        acc = FMA(wc[k + Kc * ch], x, acc);
    }
    MF(g->res)[ch] = CF(g->res)[ch] + (CF(g->gated)[ch] + silu1(acc));
}
/* Thread per (position, word) of a pass's host parts: from the side-by-side copy into the position's slot. */
KERNEL k_in_b(const float *stage, float *res, int nw, int nslot, u64 slab) {
    const int t = tid(), sb = t / nw;
    if (sb >= nslot) return;
    ((float *)((u64)res + (u64)sb * slab))[t - sb * nw] = stage[t];
}
/* Thread per word: y = x (the MTP feed keeps a residual for the next pair; a verify pass puts the
   recurrent state back from a snapshot). */
KERNEL k_copy(float *y, const float *x, int n) {
    const int t = tid();
    if (t < n) y[t] = x[t];
}
/* ---- L-7 on the card: the greedy token of each slot's logits ----
   (value, id) a before (bv, bj): the larger value, the lower id between equal values. Two zeros of
   different sign are equal here, as in the host's argmax (df_model.c), which keeps the first. */
DEV int am_before(float v, float j, float bv, float bj) { return v > bv || (v == bv && j < bj); }
/* The 32 candidates of a warp, lane by lane: every lane leaves with the same pick. */
#define AM_WARP(bv, bj) do { \
    float cv_ = -__builtin_inff(), cj_ = 0x1p24f; \
    WALL(amv, bv); WALL(amj, bj); \
    for (int l_ = 0; l_ < 32; l_++) { const float v_ = WAT(amv, bv, l_), j_ = WAT(amj, bj, l_); if (am_before(v_, j_, cv_, cj_)) { cv_ = v_; cj_ = j_; } } \
    bv = cv_; bj = cj_; \
} while (0)
/* DF_AM_W warps a slot (slot b's logits at lg + b lstride): warp w scans ids w chunk .. (w + 1) chunk - 1,
   lane s every 32nd from w chunk + s, in order; out: its (value, id) at am[2 (b DF_AM_W + w)]. Ids are
   below 2^24, exact as binary32. A value that is not finite sets the flag (L-1) and takes no part. */
KERNEL k_am_part(const float *lg, int V, u64 lstride, float *am, int *flag, int nslot) {
    const int t = tid(), s = t & 31, sb = (t >> 5) / DF_AM_W, w = (t >> 5) - sb * DF_AM_W;
    if (sb >= nslot) return;
    const float *x = (const float *)((u64)lg + (u64)sb * lstride);
    const int chunk = (V + DF_AM_W - 1) / DF_AM_W, j1 = w * chunk + chunk < V ? w * chunk + chunk : V;
    float bv = -__builtin_inff(), bj = 0x1p24f;
    int bad = 0;
    for (int j = w * chunk + s; j < j1; j += 32) {
        const float v = x[j];
        if (!(v - v == 0.0f)) { bad = 1; continue; }
        if (v > bv) { bv = v; bj = (float)j; }
    }
    if (bad) flag[0] = 1;
    AM_WARP(bv, bj);
    if (s == 0) { am[2 * (sb * DF_AM_W + w)] = bv; am[2 * (sb * DF_AM_W + w) + 1] = bj; }
}
/* A warp a slot: the DF_AM_W candidates of k_am_part, lane s every 32nd from s; out: the slot's id at tok[b]. */
KERNEL k_am_pick(const float *am, int nslot, int *tok) {
    const int t = tid(), s = t & 31, sb = t >> 5;
    if (sb >= nslot) return;
    float bv = -__builtin_inff(), bj = 0x1p24f;
    for (int w = s; w < DF_AM_W; w += 32) {
        const float v = am[2 * (sb * DF_AM_W + w)], j = am[2 * (sb * DF_AM_W + w) + 1];
        if (am_before(v, j, bv, bj)) { bv = v; bj = j; }
    }
    AM_WARP(bv, bj);
    if (s == 0) tok[sb] = (int)bj;
}
/* The MTP block's pair (GRAPH.md "MTP block"), W warps per position of a launch: h_norm = rms_norm(h
   over all hc E elements) * hnorm and e_norm = rms_norm(e) * enorm, where e is the token row in the
   slot's n-gram input and h the residual streams `back` slots before (mh for a slot before the
   first). Out: pair[s] = [e_norm ; h_norm_s], 2 E elements per stream, the input of eh_proj.
   Each warp computes both sums (lane s holds stripe s), then writes one in W of the outputs. */
KERNEL k_mtp_pair_b(const df_dev *g0, const float *hnorm, const float *enorm, const float *mh, float *pair, int back, int W, SLOT_ARGS) {
    SLOT_OPEN;
    const df_dev *g = AT(const df_dev *, g0);
    const int w = t >> 5, s = t & 31, E = g->E, hcd = g->hc * E;
    if (w >= W) return;
    const float *h = sb < back ? mh : (const float *)((u64)g->res - (u64)back * slab), *e = CF(g->in);
    float ah = 0.0f, ae = 0.0f;
    const int nh = (hcd - s + 31) / 32, ne = (E - s + 31) / 32;
    FOLD8(ah, nh, h[s + 32 * k], h[s + 32 * k]);
    FOLD8(ae, ne, e[s + 32 * k], e[s + 32 * k]);
    const float rh = 1.0f / SQRT(wsum(ah, s) / (float)hcd + g->eps), re = 1.0f / SQRT(wsum(ae, s) / (float)E + g->eps);
    float *out = AT(float *, pair);
    for (int i = s + 32 * w; i < 2 * hcd; i += 32 * W) {
        const int st = i / (2 * E), o = i - st * 2 * E;
        out[i] = o < E ? (e[o] * re) * enorm[o] : (h[st * E + o - E] * rh) * hnorm[st * E + o - E];
    }
}
/* Thread per channel, after k_ple_conv_b: the history takes the inputs of the launch's last
   positions (g is its first). A row is read from a later row or from a slot, then written. */
KERNEL k_ple_hist_b(const df_dev *g, const df_dlayer *l, int nslot, u64 slab, u64 sd, u64 ss) {
    int ch = tid(), hcd = g->hc * g->E, hist = (g->ple_kern - 1) * g->ple_ngram;
    if (ch >= hcd) return;
    float *ph = MF(l->ph);
    if (sd) for (int b = 0; b + 1 < nslot; b++)
        for (int r = 0; r < hist; r++) {
            int q = b + 1 - hist + r;
            SNAP(float *, ph, b)[(u64)r * hcd + ch] = q < 0 ? ph[(u64)(r + b + 1) * hcd + ch] : CF(g->nrm + (u64)q * slab)[ch];
        }
    for (int r = 0; r < hist; r++) {
        int q = nslot - hist + r;
        ph[(u64)r * hcd + ch] = q < 0 ? ph[(u64)(r + nslot) * hcd + ch] : CF(g->nrm + (u64)q * slab)[ch];
    }
}

#ifdef DF_M
/* ---- L-5 on integer tensor cores (cards from sm_80 on; ptx/df_fwd80.ptx) ----
   mma.sync m16n8k32 takes 16 x 32 signed bytes (A) and 32 x 8 signed bytes (B) held across a warp
   and gives their 16 x 8 integer sums of products: for one run of 32 inputs, the term sums of 16
   weight rows against the codes of 8 positions, the integers dp4 gives. A warp serves a tile of 16
   rows and the 32 positions of a pass group: per term it decodes the tile's weights once and
   multiplies four times. Lane 4 g + c holds
     A: rows g and g + 8, inputs 4c .. 4c + 3 and 16 + 4c ..  (words: row g low, row g + 8 low, row g high, row g + 8 high)
     B: position g, inputs 4c .. and 16 + 4c ..
     D: rows g and g + 8 at positions 2c and 2c + 1           (words: (g, 2c), (g, 2c + 1), (g + 8, 2c), (g + 8, 2c + 1))
   GT1_XS and GT2_XS rows put inputs 8c .. 8c + 3 and 8c + 4 .. in place of 4c .. and 16 + 4c .. in A and in
   B alike (tile_x, gt_words8): the same sums of a permuted order, which integers do not see.
   (the layout m3_probe derives from a card), so a lane folds four (row, position) sums per
   multiplication. Each is the L-4 chain of its product: the terms of stripe s in ascending order
   from +0, the stripes in the order of the tree, five partial sums held at a time (j with j + 16,
   then + 8, + 4, + 2, + 1). */
#ifdef DF_EMU
void df_emu_mma(int *d, const u32 *a, const u32 *b, int s);
#define MMA(d, a, b) df_emu_mma(d, a, b, s)
#else
DEV void mma_s8(int *d, const u32 *a, const u32 *b) {
    int d0, d1, d2, d3;
    const int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 %{%0,%1,%2,%3%}, %{%4,%5,%6,%7%}, %{%8,%9%}, %{%10,%11,%12,%13%};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(z), "r"(z), "r"(z), "r"(z));
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
}
#define MMA(d, a, b) mma_s8(d, a, b)
#endif

/* Word c of run k of a row: elements 4c .. 4c + 3 (A) and 16 + 4c .. (B) as signed bytes, the
   integer scales of the run's two halves (equal but in Q6_K), its offset code and its two binary32
   scales: what run_load gives, for one word. */
typedef struct { u32 A, B; int sa, sb, mn; w_t dw, dmin; } word_t;
/* What the file holds for it (word_read: loads alone) and the word made of that (word_make: no load),
   so a thread can have the loads of many words under way before it uses the first. */
typedef struct { v4u h; u64 q; u32 w, x; w_t f; } wraw_t;
DEV void word_read(int type, const u8 *row, const float *ws, int pl, int k, int c, wraw_t *W) {
    const int b = k >> 3, j = k & 7;
    if (type == 8) {
        const u8 *p = row + 32 * k + 4 * c;
        W->w = ld32(p); W->x = ld32(p + 16); W->f = ((const w_t *)ws)[k];
    } else if (type == 14) {
        const u8 *blk = row + 224 * b;
        W->w = ld32(blk + 16 * j + 4 * c);
        W->q = *(const u64 *)(blk + 128 + 8 * j);
        W->x = ld32(blk + 192 + 4 * (j >> 1));
        W->f = *(const w_t *)(blk + 208);
    } else if (type == 23) {
        W->q = *(const u64 *)iq4_hd(row, pl, b);
        W->w = ld32(iq4_run(row, pl, b, j) + 4 * c);
    } else if (type == 1001 || type == 1002) {
        /* the two plane bytes that hold the word's four trits, for A and for B; d and the run's ls */
        const u8 *blk = row + (type == 1002 ? 116 : 64) * b;
        const int pa = (32 * j + 4 * c) / 5, pb = (32 * j + 16 + 4 * c) / 5;
        W->w = gt_bytes(blk + 12, pa, pb);
        W->x = type == 1002 ? gt_bytes(blk + 64, pa, pb) : 0;
        W->q = (u64)rd16(blk) | (u64)blk[4 + j] << 16;
    } else {
        const u8 *blk = row + (type == 13 ? 176 : 144) * b;
        W->h = *(const v4u *)blk;
        W->w = ld32(blk + 16 + 16 * j + 4 * c);
        if (type == 13) W->x = ld32(blk + 144 + 4 * j);
    }
}
DEV void word_make(int type, const wraw_t *W, int j, int c, word_t *R) {
    R->mn = 0; R->dmin = 0;
    if (type == 8) {
        R->A = W->w; R->B = W->x;
        R->sa = R->sb = 1; R->dw = W->f;
    } else if (type == 14) {
        const u32 w = W->w, scw = W->x >> (16 * (j & 1));
        const u64 hw = W->q;
        R->A = minus32((w & 0x0F0F0F0Fu) | (spread2((u32)(hw >> (8 * c)) & 255) << 4));
        R->B = minus32(((w >> 4) & 0x0F0F0F0Fu) | (spread2((u32)(hw >> (32 + 8 * c)) & 255) << 4));
        R->sa = (int)(i8)(u8)scw; R->sb = (int)(i8)(u8)(scw >> 8);
        R->dw = W->f;
    } else if (type == 1001 || type == 1002) {    /* the weights t or 3 t_hi + t_lo as signed bytes, four trits at a time */
        const int oa = (32 * j + 4 * c) % 5, ob = (32 * j + 16 + 4 * c) % 5;
        u32 a, b;
        gt_four(W->w, oa, ob, &a, &b);
        if (type == 1002) {
            u32 ha, hb;
            gt_four(W->x, oa, ob, &ha, &hb);
            R->A = minus_k(a + 3 * ha, 4); R->B = minus_k(b + 3 * hb, 4);
        } else { R->A = minus_k(a, 1); R->B = minus_k(b, 1); }
        R->sa = R->sb = (int)(i8)(u8)(W->q >> 16);
        R->dw = W_HALF((u32)W->q & 65535);
    } else if (type == 23) {
        const u64 hd = W->q;
        const u32 h = (u32)hd, sl = (u32)(hd >> 32), sh = h >> 16;
        iq4_word(W->w, &R->A, &R->B);
        R->sa = R->sb = (int)(((sl >> (4 * j)) & 15) | (((sh >> (2 * j)) & 3) << 4)) - 32;
        R->dw = W_HALF(h & 65535);
    } else {
        const v4u hd = W->h;
        const u32 w = W->w;
        u32 A = w & 0x0F0F0F0Fu, B = (w >> 4) & 0x0F0F0F0Fu;
        if (type == 13) {
            const u32 hb = W->x;
            A |= spread4((hb >> (4 * c)) & 15) << 4; B |= spread4((hb >> (16 + 4 * c)) & 15) << 4;
        }
        R->A = A; R->B = B;
        R->sa = R->sb = q4k_sc(hd[1], hd[3], j); R->mn = q4k_mn(hd[2], hd[3], j);
        R->dw = W_HALF(hd[0] & 65535); R->dmin = W_HALF(hd[0] >> 16);
    }
}
DEV void run_word(int type, const u8 *row, const float *ws, int pl, int k, int c, word_t *R) {
    wraw_t W;
    word_read(type, row, ws, pl, k, c, &W);
    word_make(type, &W, k & 7, c, R);
}
/* Edition 3 in the tensor-core tiles (tile_m, stage_m): lane c takes elements 8c .. 8c + 3 of a run
   as its A word and 8c + 4 .. 8c + 7 as its B word, and its code words come from the same places
   (tile_x, tile_dx), so the multiplication pairs the same weights and codes and its integer sums are the same
   (exact in any order). A lane's eight trits then lie in three plane bytes p .. p + 2, p = (32 j + 8c) / 5,
   which two aligned words hold: the second only when p mod 4 >= 2, so no read passes the plane's byte 51. */
DEV int gt_type(int ty) { return ty == 1001 || ty == 1002; }
DEV int tile_x(int ty, int c) { return gt_type(ty) ? 8 * c : 4 * c; }        /* code word 0 of lane c; word 1 is tile_dx on */
DEV int tile_dx(int ty) { return gt_type(ty) ? 4 : 16; }
/* The plane words of run k that hold lane c's trits (h[0], h[1] the low plane; h[2], h[3] GT2_XS's high
   one). The second word of a plane is read only when p mod 4 >= 2; else the first is read again and
   masked, so every lane issues the same loads and none diverges. */
DEV void gt_planes8(int type, const u8 *row, int k, int c, u32 *h) {
    const int b = k >> 3, j = k & 7, p = (32 * j + 8 * c) / 5, two = (p & 3) >= 2;
    const u32 m = 0u - (u32)two;
    const u8 *blk = row + (type == 1002 ? 116 : 64) * b;
    const u32 *lo = (const u32 *)(blk + 12 + (p & ~3));      /* planes start at multiples of 4 bytes */
    h[0] = lo[0]; h[1] = lo[two] & m;
    if (type == 1002) { const u32 *hi = (const u32 *)(blk + 64 + (p & ~3)); h[2] = hi[0]; h[3] = hi[two] & m; }
}
DEV void gt_read8(int type, const u8 *row, int k, int c, wraw_t *W) {
    const u8 *blk = row + (type == 1002 ? 116 : 64) * (k >> 3);
    u32 h[4];
    gt_planes8(type, row, k, c, h);
    W->h[0] = h[0]; W->h[1] = h[1]; W->h[2] = h[2]; W->h[3] = h[3];
    W->q = (u64)rd16(blk) | (u64)blk[4 + (k & 7)] << 16;
}
/* The base-4 digits t + 1 of trits o .. o + 7 of bytes 0..2 of w: the first four as the bytes of *a,
   the next four of *b. Byte 3 is canonical too (a plane byte, or 0 from a word not read). */
DEV void gt_eight(u32 w, int o, u32 *a, u32 *b) {
    u32 e, od;
    pt5_four(w, &e, &od);
    const u32 t = ((e & 1023) | (od & 1023) << 10 | (e >> 16) << 20) >> (2 * o);
    *a = spread2(t & 255); *b = spread2(t >> 8 & 255);
}
#ifdef DF_EMU
DEV const u32 *sp_tab(void) { static u32 t[256]; static int ok; if (!ok) { for (u32 v = 0; v < 256; v++) t[v] = spread2(v); ok = 1; } return t; }
DEV void sp_tab_fill(void) { }
#else
DEV u32 *sp_tab(void) { static __attribute__((shared)) u32 t[256] __attribute__((aligned(16))); return t; }
/* gt_tab_fill and the table of spread2 by byte; every thread of the block comes here before any return */
DEV void sp_tab_fill(void) {
    const int n = (int)__nvvm_read_ptx_sreg_ntid_x();
    for (int i = (int)__nvvm_read_ptx_sreg_tid_x(); i < 256; i += n) sp_tab()[i] = spread2((u32)i);
    gt_tab_fill();
}
#endif
DEV void gt_eight_t(u32 w, int o, u32 *a, u32 *b) {
    const u32 *tab = gt_tab(), *sp = sp_tab();
    const u32 t = (tab[w & 255] | tab[w >> 8 & 255] << 10 | tab[w >> 16 & 255] << 20) >> (2 * o);
    *a = sp[t & 255]; *b = sp[t >> 8 & 255];
}
/* Lane c's weights of run j of a block from its plane words h: elements 8c .. 8c + 3 (*A) and
   8c + 4 .. 8c + 7 (*B) as signed bytes. tab: the base-4 forms from gt_tab (the kernel filled it). */
DEV void gt_words8(int type, const u32 *h, int j, int c, u32 *A, u32 *B, int tab = 0) {
    const int e = 32 * j + 8 * c, p = e / 5, o = e - 5 * p;
    u32 a, b;
    if (tab) gt_eight_t(bytes_at(h[0], h[1], p & 3), o, &a, &b); else gt_eight(bytes_at(h[0], h[1], p & 3), o, &a, &b);
    if (type == 1002) {
        u32 ha, hb;
        if (tab) gt_eight_t(bytes_at(h[2], h[3], p & 3), o, &ha, &hb); else gt_eight(bytes_at(h[2], h[3], p & 3), o, &ha, &hb);
        *A = minus_k(a + 3 * ha, 4); *B = minus_k(b + 3 * hb, 4);
    } else { *A = minus_k(a, 1); *B = minus_k(b, 1); }
}
DEV void gt_make8(int type, const wraw_t *W, int j, int c, word_t *R) {
    const u32 h[4] = {W->h[0], W->h[1], W->h[2], W->h[3]};
    gt_words8(type, h, j, c, &R->A, &R->B);
    R->sa = R->sb = (int)(i8)(u8)(W->q >> 16);
    R->dw = W_HALF((u32)W->q & 65535);
    R->mn = 0; R->dmin = 0;
}
DEV void tile_read(int ty, const u8 *row, const float *ws, int pl, int k, int c, wraw_t *W) {
    if (gt_type(ty)) gt_read8(ty, row, k, c, W); else word_read(ty, row, ws, pl, k, c, W);
}
DEV void tile_make(int ty, const wraw_t *W, int j, int c, word_t *R) {
    if (gt_type(ty)) gt_make8(ty, W, j, c, R); else word_make(ty, W, j, c, R);
}
DEV void tile_word(int ty, const u8 *row, const float *ws, int pl, int k, int c, word_t *R) {
    wraw_t W;
    tile_read(ty, row, ws, pl, k, c, &W);
    tile_make(ty, &W, k & 7, c, R);
}

#ifndef DF_MG
#define DF_MG 4             /* multiplications per term: 8 columns each; a tile of 32 columns takes 4 / DF_MG rounds over its weights */
#endif
#define DF_MV (4 * DF_MG)   /* products a lane holds in a round: v[i] is row M_ROW(i) of its tile at column M_POS(i); m0: the round's first 8 columns */
#define M_ROW(i) ((s >> 2) + 8 * (((i) >> 1) & 1))
#define M_POS(i) (8 * (m0 + ((i) >> 2)) + 2 * (s & 3) + ((i) & 1))
#define M_ROUNDS(ncol) LOOP1 for (int m0 = 0; 8 * m0 < (ncol); m0 += DF_MG)
/* A lane's products of a round lie in M_NQ columns (column q: M_CQ(q); product i: column M_Q(i)) with two
   rows each. A tail reads what all of them need before it uses any of it, the same for the places a
   round reads its columns at: a warp waits at the first use of a load, so loads issued together cost
   one wait and loads issued one by one a wait each (measured on the 3090 Ti: these kernels wait on memory, not on
   arithmetic). A column or row past the end reads the last one's place and stores nothing. */
#define M_NQ (2 * DF_MG)
#define M_Q(i) (2 * ((i) >> 2) + ((i) & 1))
#define M_CQ(q) (8 * (m0 + ((q) >> 1)) + 2 * (s & 3) + ((q) & 1))
#define M_CQC(q, ncol) (M_CQ(q) < (ncol) ? M_CQ(q) : (ncol) - 1)
#define M_ROWC(i, nrow) (M_ROW(i) < (nrow) ? M_ROW(i) : (nrow) - 1)
#define M_OK(i, nrow, ncol) (M_ROW(i) < (nrow) && M_POS(i) < (ncol))
/* A tile's columns are input vectors of n elements, each by the place of its codes in the
   side-by-side layout (act32_body): the record of the vector's arena offset o in the group of its
   slot. A lane holds the codes of the columns its B words come from (8 m + g) and the scales of the
   columns its sums belong to (M_POS). */
typedef struct { const u8 *b[DF_MG]; const float *f[2 * DF_MG]; } cols_t;
DEV const u8 *z_rec(const u8 *pq, u64 qcap, u64 o, int slot) { return pq + ((u64)(slot >> 5) * qcap + o) * 32; }
DEV const u8 *z_codes(const u8 *pq, u64 qcap, u64 o, int slot) { return z_rec(pq, qcap, o, slot) + 32 * (slot & 31); }
DEV const float *z_scales(const u8 *pq, u64 qcap, u64 o, int slot, int n) { return (const float *)(z_rec(pq, qcap, o, slot) + 32 * (u64)n) + (slot & 31); }
/* The columns a lane needs places for: those of its DF_MG code words, then those of its M_NQ scales. */
#define M_NX (3 * DF_MG)
DEV int cols_j(int x, int m0, int s, int ncol) {
    const int j = x < DF_MG ? 8 * (m0 + x) + (s >> 2) : 8 * (m0 + ((x - DF_MG) >> 1)) + 2 * (s & 3) + ((x - DF_MG) & 1);
    return j < ncol ? j : ncol - 1;
}
/* COLS(C, ncol, n, P, O, SLOT): C for lane s in the round at m0. P, O and SLOT are expressions of the
   column j (below ncol); O and SLOT may use p, the value of P at that column. Every P is read before
   an O, every O before a place is made. */
#define COLS(C, ncol, n, P, O, SLOT) do { \
    int p_[M_NX], sl_[M_NX]; u64 o_[M_NX]; \
    UNROLL_ALL for (int x_ = 0; x_ < M_NX; x_++) { const int j = cols_j(x_, m0, s, ncol); (void)j; p_[x_] = (P); } \
    UNROLL_ALL for (int x_ = 0; x_ < M_NX; x_++) { const int j = cols_j(x_, m0, s, ncol), p = p_[x_]; (void)j; (void)p; o_[x_] = (O); sl_[x_] = (SLOT); } \
    UNROLL_ALL for (int m_ = 0; m_ < DF_MG; m_++) (C).b[m_] = z_codes(pq, qcap, o_[m_], sl_[m_]); \
    UNROLL_ALL for (int q_ = 0; q_ < M_NQ; q_++) (C).f[q_] = z_scales(pq, qcap, o_[DF_MG + q_], sl_[DF_MG + q_], n); \
} while (0)
/* Asking ahead (DF_PF terms, 0: never): a term names the lines a later term will read, so they are on
   their way while its own sums are taken. No value depends on it. */
/* DF_X (0 in every committed module): a term of an unstaged tile does one of its parts twice, the
   second time into values that reach nothing (z is 0 on a card and unknown to the compiler), so the
   bytes stay and the kernel's time grows by that part's cost with its memory already at hand.
   1: the weights' reads and decode; 2: the codes' and scales' reads; 4: the integer sums and float steps. */
#ifndef DF_X
#define DF_X 0
#endif
#ifndef DF_PF
#define DF_PF 1             /* measured on the 3090 Ti: 1,323 tok/s against 1,212 without; 2 and 4 terms ahead are slower */
#endif
#if DF_PF
#ifdef DF_EMU
#define AHEAD(p) ((void)(p))
#else
DEV void ahead_(u64 p) { asm volatile("prefetch.global.L1 [%0];" : : "l"(p)); }
#define AHEAD(p) ahead_((u64)(p))
#endif
DEV int rev5(int s) { return ((s & 1) << 4) | ((s & 2) << 2) | (s & 4) | ((s & 8) >> 2) | ((s & 16) >> 4); }
/* The term tile_m takes after term k (nt: none): the next of its stripe, else the first of the next stripe in the order of the tree. */
DEV int term_next(int k, int nt) {
    if (k >= nt) return nt;
    if (k + 32 < nt) return k + 32;
    int u = rev5(k & 31) + 1;
    while (u < 32 && rev5(u) >= nt) u++;
    return u < 32 ? rev5(u) : nt;
}
/* The lines a tile's word c of run k reads (run_word's; gt_planes8's for GT1_XS and GT2_XS). */
DEV void run_ahead(int type, const u8 *row, const float *ws, int pl, int k, int c) {
    const int b = k >> 3, j = k & 7;
    if (type == 8) { AHEAD(row + 32 * k + 4 * c); AHEAD(row + 32 * k + 16 + 4 * c); AHEAD(ws + k); }
    else if (type == 14) { const u8 *blk = row + 224 * b; AHEAD(blk + 16 * j + 4 * c); AHEAD(blk + 128 + 8 * j); AHEAD(blk + 192 + 4 * (j >> 1)); AHEAD(blk + 208); }
    else if (type == 23) { AHEAD(iq4_hd(row, pl, b)); AHEAD(iq4_run(row, pl, b, j) + 4 * c); }
    else if (type == 1001 || type == 1002) {
        const u8 *blk = row + (type == 1002 ? 116 : 64) * b;
        AHEAD(blk); AHEAD(blk + 12 + (32 * j + 8 * c) / 5);       /* the places gt_read8 reads */
        if (type == 1002) AHEAD(blk + 64 + (32 * j + 8 * c) / 5);
    }
    else { const u8 *blk = row + (type == 13 ? 176 : 144) * b; AHEAD(blk); AHEAD(blk + 12); AHEAD(blk + 16 + 16 * j + 4 * c); if (type == 13) AHEAD(blk + 144 + 4 * j); }
}
#endif
/* ---- a tile's weights in the block's shared memory ----
   A launch in blocks of 8 warps on one tile (M_OPEN): the block makes the tile's words once and each
   warp multiplies them with its own 32 columns, so a tile is read and decoded once for 256 columns
   (measured on the 3090 Ti with Q8_0 rows: 110 cycles a term against 130). The shared memory holds 64
   runs: a row of up to 2048 inputs whole, a longer one (up to 128 or 256 runs) in 2 or 4 parts, run k in
   part k mod parts, which is how the tree's order visits them. Word j of lane l for the part's run
   kk is at (4 kk + j) 32 + l (a warp's load of a word meets every bank once); a run's integer
   scales, offset code and binary32 scales for row r follow at ST_SC + 48 kk + 16 field + r. */
#define ST_SC (64 * 4 * 32)
#define ST_WORDS (ST_SC + 64 * 3 * 16)
#ifdef DF_EMU
static u32 df_emu_stage[ST_WORDS];
#define SM_STAGE() df_emu_stage
#else
DEV u32 *sm_stage(void) { static __attribute__((shared)) u32 st[ST_WORDS]; return st; }
#define SM_STAGE() sm_stage()
#endif
/* The parts a staged row of nt runs takes (nt at most 256: df_card.c gives a wider product to the
   kernels without tensor cores). */
DEV int st_parts(int nt) { return nt <= 64 ? 1 : nt <= 128 ? 2 : 4; }
#define ST_K(kk, np, ph) ((kk) * (np) + (ph))
#define ST_K0(ph) (ph)
#define WS_ROW(ws0, r, nt) ((ws0) ? (ws0) + (u64)(r) * (u64)(nt) : (ws0))
/* Part ph of the tile, by all 256 threads of the block (t: the thread): warp wi makes rows wi and
   wi + 8, a lane word c of the runs kq, kq + 8, ... of the part; every load before the first word
   is made. Between the two barriers no thread reads the shared memory. */
DEV void stage_m(int ty, const u8 *w0, u64 rb, const float *ws0, int pl, int nt, int np, int ph, int nrow, int t, int s) {
    u32 *sm = SM_STAGE();
    const int wi = (t >> 5) & 7, c = s & 3, kq = s >> 2;
    wraw_t W[16];
    BSYNC();
    UNROLL_ALL for (int i = 0; i < 16; i++) {
        const int r = wi + 8 * (i & 1), k = ST_K(8 * (i >> 1) + kq, np, ph), rc = r < nrow ? r : nrow - 1;
        tile_read(ty, w0 + (u64)rc * rb, WS_ROW(ws0, rc, nt), pl, k < nt ? k : ST_K0(ph), c, &W[i]);
    }
    UNROLL_ALL for (int i = 0; i < 16; i++) {
        const int r = wi + 8 * (i & 1), kk = 8 * (i >> 1) + kq, k = ST_K(kk, np, ph);
        word_t R;
        tile_make(ty, &W[i], (k < nt ? k : ST_K0(ph)) & 7, c, &R);
        if (k < nt) {
            const int l = 4 * (r & 7) + c;
            sm[(4 * kk + (r >> 3)) * 32 + l] = R.A; sm[(4 * kk + 2 + (r >> 3)) * 32 + l] = R.B;
            if (c == 0) {
                u32 *q = sm + ST_SC + 48 * kk + r;
                q[0] = (u32)(R.sa & 255) | (u32)(R.sb & 255) << 8 | (u32)(R.mn & 255) << 16;
                ((w_t *)q)[16] = R.dw; ((w_t *)q)[32] = R.dmin;
            }
        }
    }
    BSYNC();
}
/* Lane s's words of the part's run kk: rows g and g + 8 as tile_m names them. */
DEV void word_st(int kk, int s, word_t *A, word_t *B) {
    const u32 *sm = SM_STAGE(), *w = sm + 128 * kk + s, *q = sm + ST_SC + 48 * kk + (s >> 2);
    const u32 a0 = w[0], b0 = w[32], a1 = w[64], b1 = w[96], pa = q[0], pb = q[8];
    const w_t da = ((const w_t *)q)[16], db = ((const w_t *)q)[24], ma = ((const w_t *)q)[32], mb = ((const w_t *)q)[40];
    A->A = a0; A->B = a1; B->A = b0; B->B = b1;
    A->sa = (int)(i8)(u8)pa; A->sb = (int)(i8)(u8)(pa >> 8); A->mn = (int)(i8)(u8)(pa >> 16); A->dw = da; A->dmin = ma;
    B->sa = (int)(i8)(u8)pb; B->sb = (int)(i8)(u8)(pb >> 8); B->mn = (int)(i8)(u8)(pb >> 16); B->dw = db; B->dmin = mb;
}
/* The products of the tile's rows (w0: its first row; nrow of them, at most 16) with the round's
   columns (from 8 m0 on, below ncol). Lanes whose row or column is past the end compute with the
   last one and their values are not used. st: the block stages the tile (thread t; a warp with no
   columns of its own, idle, takes part in the staging alone). */
DEV void tile_m(int ty, const u8 *w0, u64 rb, const float *ws0, int pl, const cols_t *C, int n, int nrow, int ncol, int m0, int s, float *v, int st, int t, int idle) {
    const int g = s >> 2, c = s & 3, nt = n / 32, nm = ((ncol + 7) >> 3) - m0, np = st_parts(nt), sh = np >> 1;
    const int r0 = g < nrow ? g : nrow - 1, r1 = g + 8 < nrow ? g + 8 : nrow - 1;
    const u8 *wa = w0 + (u64)r0 * rb, *wb = w0 + (u64)r1 * rb;
    const float *sa = ws0 ? ws0 + (u64)r0 * (u64)nt : ws0, *sb = ws0 ? ws0 + (u64)r1 * (u64)nt : ws0;
    float l1[DF_MV], l2[DF_MV], l4[DF_MV], l8[DF_MV], l16[DF_MV];
    LOOP1 for (int i1 = 0; i1 < 2; i1++) {
        LOOP1 for (int i2 = 0; i2 < 4; i2 += 2) {
            /* the part these stripes' runs are in, when the loop comes to its first stripe */
            if (st && ((i1 + i2) & (4 - np)) == 0) stage_m(ty, w0, rb, ws0, pl, nt, np, (i1 + i2) & (np - 1), nrow, t, s);
            LOOP1 for (int i4 = 0; i4 < 8; i4 += 4) {
                LOOP1 for (int i8 = 0; i8 < 16; i8 += 8) {
                    LOOP1 for (int i16 = 0; i16 < 32; i16 += 16) {
                        float p[DF_MV];
                        UNROLL_ALL for (int i = 0; i < DF_MV; i++) p[i] = 0.0f;
                        LOOP1 for (int k = i1 + i2 + i4 + i8 + i16; k < nt && !idle; k += 32) {
                            word_t A, B;
                            u32 xb[DF_MG][2];
                            float fx[2 * DF_MG];
                            int sq[2 * DF_MG];
                            /* every load of the term first: none waits for a product */
#if DF_PF
                            {
                                int ka = k;
                                UNROLL_ALL for (int a_ = 0; a_ < DF_PF; a_++) ka = term_next(ka, nt);
                                if (ka < nt) {
                                    if (!st) { run_ahead(ty, wa, sa, pl, ka, c); run_ahead(ty, wb, sb, pl, ka, c); }
                                    UNROLL_ALL for (int m = 0; m < DF_MG; m++) if (m < nm) {
                                        AHEAD(C->b[m] + 1024 * (u64)ka + 4 * c);
                                        UNROLL_ALL for (int cc = 0; cc < 2; cc++) {
                                            const u8 *xf = (const u8 *)(C->f[2 * m + cc] + 32 * (u64)ka);
                                            AHEAD(xf);
                                            if (ty == 12 || ty == 13) AHEAD(xf + 4 * (u64)n);
                                        }
                                    }
                                }
                            }
#endif
                            if (st) word_st(k >> sh, s, &A, &B);
                            else { tile_word(ty, wa, sa, pl, k, c, &A); tile_word(ty, wb, sb, pl, k, c, &B); }
#if DF_X
                            const u32 z = (u32)((u64)C->b[0] >> 60), zm = 0u - z;   /* zm: every bit of a masked value is asked for */
#endif
#if DF_X & 1
                            if (!st) {
                                word_t A2, B2;
                                tile_word(ty, wa + z, sa, pl, k, c, &A2); tile_word(ty, wb + z, sb, pl, k, c, &B2);
                                A.A |= (A2.A ^ A2.B ^ (u32)A2.sa ^ __builtin_bit_cast(u32, A2.dw)) & zm; B.A |= (B2.A ^ B2.B ^ (u32)B2.sa ^ __builtin_bit_cast(u32, B2.dw)) & zm;
                            }
#endif
                            UNROLL_ALL for (int m = 0; m < DF_MG; m++) if (m < nm) {
                                const u8 *x = C->b[m] + 1024 * (u64)k + tile_x(ty, c);
                                xb[m][0] = ld32(x); xb[m][1] = ld32(x + tile_dx(ty));
                                UNROLL_ALL for (int cc = 0; cc < 2; cc++) {
                                    const float *xf = C->f[2 * m + cc] + 32 * (u64)k;
                                    fx[2 * m + cc] = *xf;
                                    sq[2 * m + cc] = ty == 12 || ty == 13 ? *(const int *)((const u8 *)xf + 4 * (u64)n) : 0;
                                }
                            }
#if DF_X & 2
                            if (!st) UNROLL_ALL for (int m = 0; m < DF_MG; m++) if (m < nm) {
                                const u8 *x = C->b[m] + 1024 * (u64)k + tile_x(ty, c) + z;
                                xb[m][0] |= (ld32(x) ^ ld32(x + tile_dx(ty))) & zm;
                                UNROLL_ALL for (int cc = 0; cc < 2; cc++) {
                                    const float *xf = C->f[2 * m + cc] + 32 * (u64)k + z;
                                    xb[m][1] |= __builtin_bit_cast(u32, *xf) & zm;
                                    if (ty == 12 || ty == 13) xb[m][1] |= (u32)*(const int *)((const u8 *)xf + 4 * (u64)n) & zm;
                                }
                            }
#endif
                            /* Q6_K: a half of the run at a time, the other half's weights as zeros */
                            const u32 a[4] = {A.A, B.A, ty == 14 ? 0 : A.B, ty == 14 ? 0 : B.B}, a2[4] = {0, 0, A.B, B.B};
#if DF_X & 4
                            u32 zz = 0;
                            if (!st) UNROLL_ALL for (int m = 0; m < DF_MG; m++) if (m < nm) {
                                int d[4];
                                const u32 ax[4] = {a[0] ^ z, a[1] ^ z, a[2] ^ z, a[3] ^ z};
                                MMA(d, ax, xb[m]);
                                UNROLL_ALL for (int cc = 0; cc < 2; cc++) UNROLL_ALL for (int r = 0; r < 2; r++) {
                                    const word_t *R = r ? &B : &A;
                                    const int i = 4 * m + 2 * r + cc;
                                    float q = FMA((float)(R->sa * d[2 * r + cc]), R->dw * fx[2 * m + cc], p[i]);
                                    if (ty == 12 || ty == 13) q = FMA(-(float)(R->mn * sq[2 * m + cc]), R->dmin * fx[2 * m + cc], q);
                                    zz |= __builtin_bit_cast(u32, q) & zm;
                                }
                            }
#endif
                            UNROLL_ALL for (int m = 0; m < DF_MG; m++) if (m < nm) {
                                int d[4], d2[4] = {0, 0, 0, 0};
                                MMA(d, a, xb[m]);
                                if (ty == 14) MMA(d2, a2, xb[m]);
                                UNROLL_ALL for (int cc = 0; cc < 2; cc++) UNROLL_ALL for (int r = 0; r < 2; r++) {
                                    const word_t *R = r ? &B : &A;
                                    const int i = 4 * m + 2 * r + cc;
                                    p[i] = FMA((float)(R->sa * d[2 * r + cc] + R->sb * d2[2 * r + cc]), R->dw * fx[2 * m + cc], p[i]);
                                    if (ty == 12 || ty == 13) p[i] = FMA(-(float)(R->mn * sq[2 * m + cc]), R->dmin * fx[2 * m + cc], p[i]);
                                }
                            }
#if DF_X & 4
                            p[0] = __builtin_bit_cast(float, __builtin_bit_cast(u32, p[0]) | zz);
#endif
                        }
                        UNROLL_ALL for (int i = 0; i < DF_MV; i++) l16[i] = i16 ? l16[i] + p[i] : p[i];
                    }
                    UNROLL_ALL for (int i = 0; i < DF_MV; i++) l8[i] = i8 ? l8[i] + l16[i] : l16[i];
                }
                UNROLL_ALL for (int i = 0; i < DF_MV; i++) l4[i] = i4 ? l4[i] + l8[i] : l8[i];
            }
            UNROLL_ALL for (int i = 0; i < DF_MV; i++) l2[i] = i2 ? l2[i] + l4[i] : l4[i];
        }
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) l1[i] = i1 ? l1[i] + l2[i] : l2[i];
    }
    UNROLL_ALL for (int i = 0; i < DF_MV; i++) v[i] = l1[i];
}
#define M_TILE(b, w, ws, row0, C, nrow, ncol, ty, v) tile_m(ty, (const u8 *)(w) + (u64)(row0) * (u64)(b)->rb, (u64)(b)->rb, \
    (ws) ? CF(ws) + (u64)(row0) * (u64)((b)->n_in / 32) : (const float *)0, (int)(b)->pl, C, (b)->n_in, nrow, ncol, m0, s, v, 0, 0, 0)
/* The same with the tile staged by the block (a kernel whose launch M_OPEN lays out). */
#define M_TILE_ST(b, w, ws, row0, C, nrow, ncol, ty, v) tile_m(ty, (const u8 *)(w) + (u64)(row0) * (u64)(b)->rb, (u64)(b)->rb, \
    (ws) ? CF(ws) + (u64)(row0) * (u64)((b)->n_in / 32) : (const float *)0, 0, C, (b)->n_in, nrow, ncol, m0, s, v, 1, t, M_ST_IDLE)
/* qa0: the code arena of the pass's first slot; pq: the side-by-side codes, qcap bytes of arena per
   slot (32 qcap per group of 32 slots). */
#define Q_ARGS u64 qa0, const u8 *pq, u64 qcap
/* A launch over the positions of a pass in groups of 32: `per` threads per group; the thread's tile
   is tw, its columns the group's npos positions, slot0 on. */
#define M_ARGS PASS_ARGS, Q_ARGS
/* A block of 8 warps serves one tile, a warp one group: a tile's groups take (groups + 7) / 8 blocks
   one after another, and a block's warps past the last group are not live (they name the last
   group's columns and store nothing). */
#define M_OPEN const int t = tid(), s = t & 31, ng_ = (nslot + 31) >> 5, nb_ = (ng_ + 7) >> 3, pg = ((t >> 8) % nb_) * 8 + ((t >> 5) & 7), tw = (t >> 8) / nb_; \
    if (tw >= per >> 5) return; \
    const int live = pg < ng_, slot0 = 32 * (live ? pg : ng_ - 1), npos = nslot - slot0 < 32 ? nslot - slot0 : 32; (void)live

/* Each warp stages two rows for the whole block. In a narrow build the
   first group sets the round count, even for warps with no columns left. */
#if DF_MG < 4
#define M_ST_ROUNDS M_ROUNDS((pg & ~7) + 1 < ng_ ? 32 : npos)
#define M_ST_IDLE (!live || 8 * m0 >= npos)
#else
#define M_ST_ROUNDS M_ROUNDS(npos)
#define M_ST_IDLE (!live)
#endif

/* mv_put for a lane's products v (rows from row0 on): the jobs of its columns' slots and their
   positions first, then the vectors a gate or a decay reads, then the values. */
DEV void mv_put_m(const df_job *b, const int *pp, u64 slab, int slot0, int row0, int nrow, int ncol, int m0, int s, const float *v) {
    const int post = b->post;
    float c[M_NQ], *y[M_NQ], o[DF_MV];
    const float *a1[M_NQ], *a2[M_NQ];
    UNROLL_ALL for (int q = 0; q < M_NQ; q++) {
        const int sl = slot0 + M_CQC(q, ncol);
        const df_job *bs = AT_I(const df_job *, b, sl);
        c[q] = bs->c; a1[q] = CF(bs->aux); a2[q] = CF(bs->aux2);
        y[q] = MF(bs->y) + (u64)*AT_I(const int *, pp, sl) * (u64)bs->y_step + row0;
    }
    if (post == DF_POST_GATE) {
        float x[DF_MV];
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) x[i] = a1[M_Q(i)][row0 + M_ROWC(i, nrow)];
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) o[i] = x[i] * sigmoid1(v[i]);
    } else if (post == DF_POST_DECAY) {
        float x[DF_MV], x2[DF_MV];
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) { x[i] = a1[M_Q(i)][row0 + M_ROWC(i, nrow)]; x2[i] = a2[M_Q(i)][row0 + M_ROWC(i, nrow)]; }
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) o[i] = exp1(softplus1(v[i] + x[i]) * x2[i]);
    } else UNROLL_ALL for (int i = 0; i < DF_MV; i++) {
        o[i] = v[i];
        if (post == DF_POST_SCALE) o[i] = v[i] * c[M_Q(i)];
        else if (post == DF_POST_SCALE_SILU) o[i] = silu1(v[i] * c[M_Q(i)]);
        else if (post == DF_POST_SIGMOID) o[i] = sigmoid1(v[i]);
    }
    UNROLL_ALL for (int i = 0; i < DF_MV; i++) if (M_OK(i, nrow, ncol)) y[M_Q(i)][M_ROW(i)] = o[i];
}
/* res_add for a lane's products v (rows from row0 on), stream by stream: a stream's weights and
   sums of all of them, then its stores. */
DEV void res_add_m(const df_dev *g, u64 slab, int slot0, int row0, int nrow, int ncol, int m0, int s, const float *v) {
    const int hc = g->hc, E = g->E;
    const float *w[M_NQ];
    float *r[DF_MV];
    UNROLL_ALL for (int q = 0; q < M_NQ; q++) w[q] = AT_I(const float *, g->injw, slot0 + M_CQC(q, ncol));
    UNROLL_ALL for (int i = 0; i < DF_MV; i++) r[i] = AT_I(float *, g->res, slot0 + M_CQC(M_Q(i), ncol)) + row0 + M_ROWC(i, nrow);
    LOOP1 for (int st = 0; st < hc; st++) {
        float wv[M_NQ], x[DF_MV];
        UNROLL_ALL for (int q = 0; q < M_NQ; q++) wv[q] = w[q][st];
#if defined(DF_PACKED)
        /* A padded lane shares an address with a live lane. Only the
           live lane may read the residual it will update in place. */
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) if (M_OK(i, nrow, ncol)) x[i] = r[i][(u64)st * (u64)E];
#else
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) x[i] = r[i][(u64)st * (u64)E];
#endif
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) if (M_OK(i, nrow, ncol)) r[i][(u64)st * (u64)E] = x[i] + v[i] * wv[M_Q(i)];
    }
}
/* PW2(0) + PW2(1), the probabilities read first. */
DEV float pw_sum(const float *pw, int U) {
    float p[32];
    UNROLL_ALL for (int j = 0; j < 32; j++) p[j] = PW(j);
    UNROLL_ALL for (int h = 16; h; h >>= 1) UNROLL_ALL for (int j = 0; j < h; j++) p[j] = p[j] + p[j + h];
    return p[0];
}

#if defined(DF_PACKED) && DF_MG == 4
/* Each of the eight warps stages two rows. A lane unpacks one run of
   32 weights for each row. The low three bits of the run select a row
   permutation so that adjacent vector stores use different banks.
   Each run has 128 words of weights and three planes of 16 scales. */
enum { DENSE_CODES = 32 * 128, DENSE_SIZE = DENSE_CODES + 32 * 48 };
typedef u64 dense_pair __attribute__((may_alias));
DEV u32 *dense_stage_words(void) {
#ifdef DF_EMU
    static v4u st[DENSE_SIZE / 4];
#else
    static __attribute__((shared)) v4u st[DENSE_SIZE / 4];
#endif
    return (u32 *)st;
}
DEV void stage_dense(int ty, const u8 *w, int rb, const float *sc, int nt, int sh,
                     int ph, int nr, int t, int s) {
    u32 *sm = dense_stage_words();
    const int wi = (t >> 5) & 7;
    BSYNC();
    UNROLL_ALL for (int i = 0; i < 2; i++) {
        const int r = wi + 8 * i, rc = r < nr ? r : nr - 1;
        const int k = (s << sh) + ph;
        if (k < nt) {
            const u8 *row = w + (u64)rc * rb;
            v4u a, b;
            float dw, dm = 0.0f;
            u32 pair = 1;
            if (ty == 8) {
                const v4u *v = (const v4u *)(row + 32 * k);
                a = v[0]; b = v[1]; dw = sc[rc * nt + k];
            } else {
                const u8 *blk = row + (ty == 13 ? 176 : 144) * (k >> 3);
                const int j = k & 7;
                const v4u hd = *(const v4u *)blk, v = ((const v4u *)blk)[1 + j];
                const u32 hi = ty == 13 ? ld32(blk + 144 + 4 * j) : 0;
                UNROLL_ALL for (int c = 0; c < 4; c++) {
                    a[c] = v[c] & 0x0f0f0f0fu;
                    b[c] = (v[c] >> 4) & 0x0f0f0f0fu;
                    if (ty == 13) {
                        a[c] |= spread4((hi >> (4 * c)) & 15) << 4;
                        b[c] |= spread4((hi >> (16 + 4 * c)) & 15) << 4;
                    }
                }
                pair = (u32)q4k_sc(hd[1], hd[3], j) | ((u32)q4k_mn(hd[2], hd[3], j) << 8);
                dw = W_HALF(hd[0] & 65535); dm = W_HALF(hd[0] >> 16);
            }
            v4u *dst = (v4u *)(sm + 128 * s + 32 * (r >> 3) + 4 * ((r ^ s) & 7));
            /* A lane reads consecutive words 2c and 2c+1 of the input.
               Permute the weights once for all eight warps. Each run
               has one integer dot and one scale for its 32 elements. */
            dst[0] = (v4u){a[0], a[2], b[0], b[2]};
            dst[16] = (v4u){a[1], a[3], b[1], b[3]};
            u32 *q = sm + DENSE_CODES + 48 * s + (r ^ ((s >> 1) & 7));
            q[0] = __builtin_bit_cast(u32, dw);
            if (ty != 8) { q[16] = pair; q[32] = __builtin_bit_cast(u32, dm); }
        }
    }
    BSYNC();
}

/* Enumerate the stripes in fold order. The first zero bit from the left
   becomes one and the bits above it become zero. */
DEV int dense_next(int k, int nt) {
    if (k + 32 < nt) return k + 32;
    u32 stripe = (u32)k & 31u;
    do {
        const u32 z = ~stripe & 31u;
        const u32 bit = 0x80000000u >> __builtin_clz(z | 1u);
        stripe = z ? (stripe & (bit - 1)) | bit : 0;
    } while (stripe >= (u32)nt);
    return (int)stripe;
}

/* Each warp has two buffers for its columns. Each holds 1024 bytes
   of codes, 128 of scales and 128 of sums. A copy group fills one
   or both buffers, even across stages of the weight tile. */
DEV u8 *dense_queues(int t) {
#ifdef DF_EMU
    static v4u input[8 * 2 * 80];
#else
    static __attribute__((shared)) v4u input[8 * 2 * 80];
#endif
    return (u8 *)input + ((t >> 5) & 7) * (2 * 1280);
}
DEV void dense_copy(u8 *to, const u8 *from) {
#ifdef DF_EMU
    *(v4u *)to = *(const v4u *)from;
#else
    u64 addr;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(addr) : "l"((u64)to));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32)addr), "l"((u64)from) : "memory");
#endif
}
DEV void dense_fill(u8 *buf, int s, const u8 *z, int n, int k, int ty) {
    const u8 *x = z + 1024 * k;
    const u8 *f = z + 32 * n + 128 * k;
    dense_copy(buf + 16 * s, x + 16 * s);
    dense_copy(buf + 512 + 16 * s, x + 512 + 16 * s);
    if (s < 8) {
        dense_copy(buf + 1024 + 16 * s, f + 16 * s);
        if (ty != 8) dense_copy(buf + 1152 + 16 * s, f + 4 * n + 16 * s);
    }
}
DEV void dense_issue(u8 *buf, int s, const u8 *z, int n, int k, int ty) {
    dense_fill(buf, s, z, n, k, ty);
#ifndef DF_EMU
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

/* The stripe has an even number of runs. Commit two at a time. */
DEV void dense_issue_two(u8 *buf, int s, const u8 *z, int n, int k, int ty) {
    dense_fill(buf, s, z, n, k, ty);
    dense_issue(buf + 1280, s, z, n, k + 32, ty);
}

/* The side-by-side arena always reserves a complete 32-column group.
   Even the last group has room for aligned pairs. Each padded column
   is independent of all live columns and mv_put_m masks its store. */
template<int Runs = 1>
DEV void tile_dense(int ty, const u8 *w, int rb, const float *sc, const u8 *z, int n,
                    int nr, int live, int t, int s, float *v) {
    /* The host limits these tiles to 256 runs. Stage one residue class
       at a time in the order visited by the five nested folds. */
    const int nt = n >> 5, sh = nt <= 32 ? 0 : nt <= 64 ? 1 : nt <= 128 ? 2 : 3;
    const int c = s & 3, g = s >> 2;
    int offset = 0;
    u8 *buf = dense_queues(t);
    if (live) {
        if (Runs == 2) dense_issue_two(buf, s, z, n, 0, ty);
        else dense_issue(buf, s, z, n, 0, ty);
    }
    const u32 *sm = dense_stage_words();
    float l1[DF_MV], l2[DF_MV], l4[DF_MV], l8[DF_MV], l16[DF_MV];
    LOOP1 for (int i1 = 0; i1 < 2; i1++) {
        /* A stage spans 32 runs. At widths 2048 and 4096 it covers
           an entire i1 or i2 iteration. All warps stage the weights. */
        if (Runs == 2 && nt == 64) {
            stage_dense(ty, w, rb, sc, nt, sh, i1, nr, t, s);
            if (!live) continue;
        }
        LOOP1 for (int i2 = 0; i2 < 4; i2 += 2) {
            if (Runs == 2 && nt == 128)
                stage_dense(ty, w, rb, sc, nt, sh, i1 + i2, nr, t, s);
            LOOP1 for (int i4 = 0; i4 < 8; i4 += 4) {
                const int ph = i1 + i2 + i4;
                if ((Runs == 1 || nt == 256) && ph < (1 << sh)) stage_dense(ty, w, rb, sc, nt, sh, ph, nr, t, s);
                LOOP1 for (int i8 = 0; i8 < 16; i8 += 8) {
                    LOOP1 for (int i16 = 0; i16 < 32; i16 += 16) {
                        float p[DF_MV];
                        UNROLL_ALL for (int i = 0; i < DF_MV; i++) p[i] = 0.0f;
                        /* A single run leaves one copy in flight. For a pair,
                           read both buffers before we refill them together.
                           The two terms enter the same accumulation in order. */
                        if (live) LOOP1 for (int start = ph + i8 + i16; start < nt; start += 32 * Runs) {
                            if (Runs == 1) {
                                dense_issue(buf + (1280 - offset), s, z, n, dense_next(start, nt), ty);
#ifndef DF_EMU
                                asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
                            } else {
#ifndef DF_EMU
                                asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
                            }
                            WSYNC();
                            u32 xb[Runs][DF_MG][2];
                            u64 fx[Runs][DF_MG], sq[Runs][DF_MG];
                            UNROLL_ALL for (int u = 0; u < Runs; u++) {
                                const u8 *cur = buf + (Runs == 2 ? 1280 * u : offset);
                                if (Runs == 1) offset = 1280 - offset;
                                UNROLL_ALL for (int m = 0; m < DF_MG; m++) {
                                    const u8 *x = cur + 8 * s + 256 * m;
                                    const u8 *f = cur + 1024 + 8 * c + 32 * m;
                                    const u64 pair = *(const dense_pair *)x;
                                    xb[u][m][0] = (u32)pair; xb[u][m][1] = (u32)(pair >> 32);
                                    fx[u][m] = *(const dense_pair *)f;
                                    sq[u][m] = ty == 8 ? 0 : *(const dense_pair *)(f + 128);
                                }
                            }
                            WSYNC();
                            if (Runs == 2 && start + 32 != nt - 1)
                                dense_issue_two(buf, s, z, n, dense_next(start + 32, nt), ty);
                            UNROLL_ALL for (int u = 0; u < Runs; u++) {
                                const int k = start + 32 * u;
                                const int kk = k >> sh;
                                const u32 *a = sm + 128 * kk + (s ^ (4 * (kk & 7)));
                                const u32 *q = sm + DENSE_CODES + 48 * kk + (g ^ ((kk >> 1) & 7));
                                const u32 aw[4] = {a[0], a[32], a[64], a[96]};
                                UNROLL_ALL for (int m = 0; m < DF_MG; m++) {
                                    int d[4];
                                    MMA(d, aw, xb[u][m]);
                                    UNROLL_ALL for (int cc = 0; cc < 2; cc++) {
                                        const float scale = bits_f32((u32)(fx[u][m] >> (32 * cc)));
                                        /* Padded columns may contain arbitrary bits. Keep the product unsigned. */
                                        const u32 sum = (u32)(sq[u][m] >> (32 * cc));
                                        UNROLL_ALL for (int r = 0; r < 2; r++) {
                                            const int i = 4 * m + 2 * r + cc;
                                            const u32 smn = ty == 8 ? 1 : q[16 + 8 * r];
                                            p[i] = FMA((float)((int)(smn & 255) * d[2 * r + cc]), bits_f32(q[8 * r]) * scale, p[i]);
                                            if (ty != 8) p[i] = FMA(-(float)__builtin_bit_cast(int, (smn >> 8) * sum), bits_f32(q[32 + 8 * r]) * scale, p[i]);
                                        }
                                    }
                                }
                            }
                        }
                        UNROLL_ALL for (int i = 0; i < DF_MV; i++) l16[i] = i16 ? l16[i] + p[i] : p[i];
                    }
                    UNROLL_ALL for (int i = 0; i < DF_MV; i++) l8[i] = i8 ? l8[i] + l16[i] : l16[i];
                }
                UNROLL_ALL for (int i = 0; i < DF_MV; i++) l4[i] = i4 ? l4[i] + l8[i] : l8[i];
            }
            UNROLL_ALL for (int i = 0; i < DF_MV; i++) l2[i] = i2 ? l2[i] + l4[i] : l4[i];
        }
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) l1[i] = i1 ? l1[i] + l2[i] : l2[i];
    }
    if (live && Runs == 1) {
#ifndef DF_EMU
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        WSYNC();
    }
    if (Runs == 1 || live) UNROLL_ALL for (int i = 0; i < DF_MV; i++) v[i] = l1[i];
}
#endif

/* The coded jobs of a k_mv launch: tile w of a group belongs to the job whose tiles (16 rows each,
   the last one short) hold w. jobs and pp are those of the pass's first slot. */
DEV void mvm_body(const df_job *jobs, int njobs, const int *pp, int T, M_ARGS) {
    M_OPEN;
    int w = tw, j_ = 0;
    while (j_ < njobs) { const int ntl = (jobs[j_].n_out + 15) >> 4; if (w < ntl) break; w -= ntl; j_++; }
    if (j_ == njobs) return;
    const df_job *b = jobs + j_;
    if (!MCODED(b->type)) return;       /* rows held as binary32: a k_mv_b launch over the riders' table computes them */
    const int ty = TYPE_OF(b, T), nrow = b->n_out - 16 * w < 16 ? b->n_out - 16 * w : 16;
    const int nh = b->post == DF_POST_SWIGLU ? 2 : 1;
    M_ST_ROUNDS {
        cols_t C;
        COLS(C, npos, b->n_in, 0, (u64)b->xq - qa0, slot0 + j);
        float v[2][DF_MV], a0[DF_MV], a1[DF_MV], o[DF_MV];
#if defined(DF_PACKED) && DF_MG == 4
        if (T == 8 || T == 12) {
            float value[DF_MV] = {};
            if (nh == 1 && (b->n_in == 2048 || (T == 8 && b->n_in == 8192))) {
                const u8 *weights = (const u8 *)b->w + (u64)(16 * w) * b->rb;
                const float *scale = ty == 8 ? CF(b->ws) + (u64)(16 * w) * (b->n_in / 32) : 0;
                const u8 *z = z_rec(pq, qcap, (u64)b->xq - qa0, slot0);
                if (b->n_in == 2048) tile_dense<2>(ty, weights, b->rb, scale, z, 2048, nrow, live, t, s, value);
                else tile_dense<2>(ty, weights, b->rb, scale, z, 8192, nrow, live, t, s, value);
            } else {
                LOOP1 for (int h = 0; h < nh; h++) {
                    float part[DF_MV];
                    const u8 *weights = (const u8 *)(h ? b->w2 : b->w) + (u64)(16 * w) * b->rb;
                    const float *scale = ty == 8 ? CF(h ? b->ws2 : b->ws) + (u64)(16 * w) * (b->n_in / 32) : 0;
                    const u8 *z = z_rec(pq, qcap, (u64)b->xq - qa0, slot0);
                    tile_dense(ty, weights, b->rb, scale, z, b->n_in, nrow, live, t, s, part);
                    UNROLL_ALL for (int i = 0; i < DF_MV; i++)
                        value[i] = h ? silu1(value[i]) * part[i] : part[i];
                }
            }
            if (live) mv_put_m(b, pp, slab, slot0, 16 * w, nrow, npos, m0, s, value);
            continue;
        } else
#endif
            LOOP1 for (int h = 0; h < nh; h++) M_TILE_ST(b, h ? b->w2 : b->w, h ? b->ws2 : b->ws, 16 * w, &C, nrow, npos, ty, v[h]);
        if (M_ST_IDLE) continue;
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) { a0[i] = v[0][i]; a1[i] = v[nh - 1][i]; }
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) o[i] = nh == 2 ? silu1(a0[i]) * a1[i] : a0[i];
        mv_put_m(b, pp, slab, slot0, 16 * w, nrow, npos, m0, s, o);
    }
}
#define K_MVM(name, T) \
    KERNEL_M name##_m(const df_job *jobs, int njobs, const int *pp, M_ARGS) { mvm_body(jobs, njobs, pp, T, per, nslot, slab, qa0, pq, qcap); }
K_MVM(k_mv, -1) K_MVM(k_mv_q8, 8) K_MVM(k_mv_qk, 12) K_MVM(k_mv_iq4, 23)

/* An attention block's output product (out_res_body), tile tw of its n_embd rows. */
DEV void out_res_m_body(const df_dev *g, const df_job *b, int T, M_ARGS) {
    M_OPEN;
    if (16 * tw >= g->E) return;
    const int nrow = g->E - 16 * tw < 16 ? g->E - 16 * tw : 16;
    M_ST_ROUNDS {
        cols_t C;
        COLS(C, npos, b->n_in, 0, (u64)b->xq - qa0, slot0 + j);
        float v[DF_MV];
#if defined(DF_PACKED) && DF_MG == 4
        if (T == 8) {
            const u8 *w = (const u8 *)b->w + (u64)(16 * tw) * b->rb;
            const float *sc = CF(b->ws) + (u64)(16 * tw) * (b->n_in / 32);
            const u8 *z = z_rec(pq, qcap, (u64)b->xq - qa0, slot0);
            if (b->n_in == 4096) tile_dense<2>(8, w, b->rb, sc, z, 4096, nrow, live, t, s, v);
            else tile_dense(8, w, b->rb, sc, z, b->n_in, nrow, live, t, s, v);
        } else
#endif
            M_TILE_ST(b, b->w, b->ws, 16 * tw, &C, nrow, npos, TYPE_OF(b, T), v);
        if (M_ST_IDLE) continue;
        res_add_m(g, slab, slot0, 16 * tw, nrow, npos, m0, s, v);
    }
}
#define K_ORM(name, T) \
    KERNEL_M name##_m(const df_dev *g, const df_job *b, M_ARGS) { out_res_m_body(g, b, T, per, nslot, slab, qa0, pq, qcap); }
K_ORM(k_out_res, -1) K_ORM(k_out_res_q8, 8)

#if defined(DF_PACKED) && DF_MG == 4
/* A 256- or 512-wide product has at most one term in a stripe.
   Keep both folds against the empty +0 stripes for a 256-wide row.
   The last group of the arena has 32 places. M_OK masks its tail. */
template<int Ty, int Runs, int G>
DEV void mix_short(const df_job *b, u64 row0, const u8 *z, int nr, int m0, int s, float *out) {
    const int g = s >> 2, c = s & 3;
    const u64 ra = row0 + (g < nr ? g : nr - 1), rb = row0 + (g + 8 < nr ? g + 8 : nr - 1);
    const u8 *wa = (const u8 *)b->w + ra * b->rb, *wb = (const u8 *)b->w + rb * b->rb;
    const float *fa = Ty == 8 ? CF(b->ws) + ra * Runs : 0, *fb = Ty == 8 ? CF(b->ws) + rb * Runs : 0;
    float l1[4 * G], l2[4 * G], l4[4 * G];
    LOOP1 for (int i1 = 0; i1 < 2; i1++) {
        LOOP1 for (int i2 = 0; i2 < 4; i2 += 2) {
            UNROLL_ALL for (int i4 = 0; i4 < 8; i4 += 4) {
                float l8[4 * G];
                UNROLL_ALL for (int i8 = 0; i8 < Runs; i8 += 8) {
                    const int k = i1 + i2 + i4 + i8;
                    word_t A, B;
                    run_word(Ty, wa, fa, 0, k, c, &A);
                    run_word(Ty, wb, fb, 0, k, c, &B);
                    u32 xb[G][2];
                    u64 fx[G];
                    UNROLL_ALL for (int m = 0; m < G; m++) {
                        const u8 *x = z + 1024 * k + 256 * (m0 + m) + 32 * g + 4 * c;
                        xb[m][0] = ld32(x); xb[m][1] = ld32(x + 16);
                        fx[m] = *(const dense_pair *)(z + 1024 * Runs + 128 * k + 32 * (m0 + m) + 8 * c);
                    }
                    UNROLL_ALL for (int m = 0; m < G; m++) {
                        int d[4], hi[4] = {};
                        const u32 a[4] = {A.A, B.A, Ty == 14 ? 0 : A.B, Ty == 14 ? 0 : B.B};
                        MMA(d, a, xb[m]);
                        if (Ty == 14) {
                            const u32 ah[4] = {0, 0, A.B, B.B};
                            MMA(hi, ah, xb[m]);
                        }

                        UNROLL_ALL for (int cc = 0; cc < 2; cc++) {
                            const float scale = bits_f32((u32)(fx[m] >> (32 * cc)));
                            UNROLL_ALL for (int r = 0; r < 2; r++) {
                                const word_t *R = r ? &B : &A;
                                const int j = 2 * r + cc, i = 4 * m + j;
                                const int v = R->sa * d[j] + R->sb * hi[j];
                                const float p = FMA((float)v, R->dw * scale, 0.0f) + 0.0f;
                                l8[i] = i8 ? l8[i] + p : Runs == 8 ? p + 0.0f : p;
                            }
                        }
                    }
                }
                UNROLL_ALL for (int i = 0; i < 4 * G; i++) l4[i] = i4 ? l4[i] + l8[i] : l8[i];
            }
            UNROLL_ALL for (int i = 0; i < 4 * G; i++) l2[i] = i2 ? l2[i] + l4[i] : l4[i];
        }
        UNROLL_ALL for (int i = 0; i < 4 * G; i++) l1[i] = i1 ? l1[i] + l2[i] : l2[i];
    }
    UNROLL_ALL for (int i = 0; i < 4 * G; i++) out[i] = l1[i];
}

#endif

/* The mixer's up product and mix (up_mix_body), tile tw of the E elements: the tile's rows in each
   stream in turn. Tile 0 also writes the weights res_add uses after the block, lane s for column s. */
DEV void up_mix_m_body(const df_dev *g, const df_job *b, int T, M_ARGS) {
    M_OPEN;
    const int E = g->E, hc = g->hc;
    if (16 * tw >= E || !live) return;
    const int nrow = E - 16 * tw < 16 ? E - 16 * tw : 16;
#if defined(DF_PACKED) && DF_MG == 4
    /* Q6_K reaches this entry only at 256 or 512 inputs. Holding
       two fragments per round leaves room for the two half sums. */
    const int groups = T == 14 ? 2 : DF_MG;
#else
    const int groups = DF_MG;
#endif
    LOOP1 for (int m0 = 0; 8 * m0 < npos; m0 += groups) {
        cols_t C;
        COLS(C, npos, b->n_in, 0, (u64)b->xq - qa0, slot0 + j);
        float acc[DF_MV];
        const float *xn[DF_MV];
        const u64 cur = (u64)g->cur;
        const float inv_hc = g->inv_hc;
        UNROLL_ALL for (int i = 0; i < 4 * groups; i++) xn[i] = AT_I(const float *, b->aux, slot0 + M_CQC(M_Q(i), npos)) + 16 * tw + M_ROWC(i, nrow);
        LOOP1 for (int st = 0; st < hc; st++) {
            float v[DF_MV], x[DF_MV];
#if defined(DF_PACKED) && DF_MG == 4
            if (groups == 2) {
                const u64 row = (u64)st * E + 16 * tw;
                const u8 *z = z_rec(pq, qcap, (u64)b->xq - qa0, slot0);
                if (b->n_in == 256) mix_short<14, 8, 2>(b, row, z, nrow, m0, s, v);
                else mix_short<14, 16, 2>(b, row, z, nrow, m0, s, v);
            } else
#endif
                M_TILE(b, b->w, b->ws, (u64)st * (u64)E + (u64)(16 * tw), &C, nrow, npos, TYPE_OF(b, T), v);
            UNROLL_ALL for (int i = 0; i < 4 * groups; i++) x[i] = xn[i][(u64)st * (u64)E];
            UNROLL_ALL for (int i = 0; i < 4 * groups; i++) {
                const float tv = x[i] * sigmoid1(v[i]);
                acc[i] = st == 0 ? tv : acc[i] + tv;
            }
        }
        UNROLL_ALL for (int i = 0; i < 4 * groups; i++) if (M_OK(i, nrow, npos))
            AT_I(float *, cur, slot0 + M_POS(i))[16 * tw + M_ROW(i)] = acc[i] * inv_hc;
    }
    if (tw == 0 && s < npos) for (int i = 0; i < hc; i++)
        AT_I(float *, g->injw, slot0 + s)[i] = sigmoid1(AT_I(const float *, g->inj, slot0 + s)[i]) * 2.0f;
}
#define K_UPM(name, T) \
    KERNEL_M name##_m(const df_dev *g, const df_job *b, M_ARGS) { up_mix_m_body(g, b, T, per, nslot, slab, qa0, pq, qcap); }
K_UPM(k_up_mix, -1) K_UPM(k_up_mix_q6, 14)

/* k_act32 of a pass that feeds tensor-core launches: the codes in both layouts. */
#if defined(DF_PACKED)

/* One warp takes the same run of 32 values in multiple positions.
   Each position occupies L adjacent lanes. Padded positions take
   part in both shuffles and write nothing. */
typedef u32 act_word __attribute__((may_alias));
DEV u32 act_xor(u32 x, int s, int h) {
#ifdef DF_EMU
    return __builtin_bit_cast(u32, wget(bits_f32(x), s, s ^ h));
#else
    (void)s;
    return (u32)__nvvm_shfl_sync_bfly_i32(0xffffffffu, (int)x, h, 31);
#endif
}
/* For a normal magnitude at least 2^-100, dividing by 127 decreases
   the exponent by seven or six. The odd divisor excludes ties. */
DEV u32 act_scale(u32 peak) {
    const u32 m = (peak & 0x7fffffu) | 0x800000u;
    const u32 shift = m >= 0xfe0000u ? 6 : 7;
    const u32 sig = ((m << shift) + 63u) / 127u;
    return (((peak >> 23) - 1 - shift) << 23) + sig;
}
/* L-5 adds 12582912 and subtracts it again to round to an integer.
   There the spacing is one and the bias has a zero low byte. The
   rounded code lies in [-127, 127] since |x| <= peak and the two
   normal roundings cannot lift 127 to 127.5. */
DEV u32 act_byte(float v, float inv) {
    return __builtin_bit_cast(u32, v * inv + 12582912.0f) & 255u;
}
KERNEL_M k_act32_x8_m(const df_job *jobs, int njobs, SLOT_ARGS, u64 qa0, u8 *pq, u64 qcap) {
    const int L = 4, P = 32 / L;
    const u32 t = (u32)tid(), s = t & 31, lane = s & (L - 1);
    const u32 runs = (u32)per >> 5, warp = t >> 5;
    if (warp >= runs * (((u32)nslot + P - 1) / P)) return;
    const u32 group = warp / runs, rem = warp - group * runs;
    const int base = (int)group * P, w = (int)rem;
    const int p = base + (int)s / L;
    int j = 0;
    /* Expert stages often have consecutive jobs of 16 runs each. */
    if (njobs > 1 && (w >> 4) < njobs) {
        const df_job *f = jobs + (w >> 4);
        if (f->q0 >= 0 && w >= f->q0 && w < f->q0 + f->n_in / 32) j = w >> 4;
    }
    while (j < njobs && (jobs[j].q0 < 0 || w >= jobs[j].q0 + jobs[j].n_in / 32)) j++;
    if (j == njobs) return;
    const df_job *b = jobs + j;
    const int k = w - b->q0, n = b->n_in;
    if (k < 0) return;
    const u64 offset = (u64)(p < nslot ? p : nslot - 1) * slab;
    const float *x = CF(b->x + offset) + 32 * k;
    u32 peak = 0;
    v4u v[P / 4];
    UNROLL_ALL for (int i = 0; i < P / 4; i++) {
        const float *a = x + 4 * (lane + L * i);
        if (((u64)a & 15) == 0) v[i] = *(const v4u *)a;
        else UNROLL_ALL for (int l = 0; l < 4; l++) v[i][l] = __builtin_bit_cast(u32, a[l]);
    }
    UNROLL_ALL for (int i = 0; i < P / 4; i++) UNROLL_ALL for (int l = 0; l < 4; l++) {
        const u32 mag = v[i][l] & 0x7fffffffu;
        if (mag > peak) peak = mag;
    }
    UNROLL_ALL for (int h = L / 2; h; h >>= 1) {
        const u32 a = act_xor(peak, s, h);
        if (a > peak) peak = a;
    }
    u32 scale = peak >= 0x7f800000u ? 0x7fc00000u : 0u;
    const int ok = peak >= 0x0d800000u && peak < 0x7f800000u;
    if (ok) scale = act_scale(peak);
    const float inv = ok ? 127.0f / bits_f32(peak) : 0.0f;
    int sum;
    u32 code[P / 4];
    sum = 0;
    UNROLL_ALL for (int i = 0; i < P / 4; i++) {
        u32 a = 0;
        if (ok) UNROLL_ALL for (int l = 0; l < 4; l++)
            a |= act_byte(bits_f32(v[i][l]), inv) << (8 * l);
        code[i] = a;
        sum = dp4(a, 0x01010101u, sum);
    }
    UNROLL_ALL for (int h = L / 2; h; h >>= 1)
        sum += __builtin_bit_cast(int, act_xor((u32)sum, s, h));
    if (p >= nslot) return;
    u8 *q = (u8 *)(b->xq + offset);
    u8 *z = pq + 32 * ((u64)(p >> 5) * qcap + (b->xq - qa0));
    const int e = 32 * k + (p & 31);
    UNROLL_ALL for (int i = 0; i < P / 4; i++) {
        ((act_word *)q)[8 * k + lane + L * i] = code[i];
        ((act_word *)z)[8 * e + lane + L * i] = code[i];
    }
    if (lane == 0) {
        ((act_word *)(q + n))[k] = scale;
        ((int *)(q + n + n / 8))[k] = sum;
        ((act_word *)(z + 32 * (u64)n))[e] = scale;
        ((int *)(z + 36 * (u64)n))[e] = sum;
    }
}
#else
KERNEL_M k_act32_m(const df_job *jobs, int njobs, SLOT_ARGS, u64 qa0, u8 *pq, u64 qcap) {
    SLOT_OPEN;
#ifdef DF_PACKED_EXPERT
    /* The first slot has the same jobs. Both the input and code vectors
       move by one slab per slot. */
    act32_body(t, jobs, njobs, (const u8 *)(qa0 + so), pq + (u64)(sb >> 5) * 32 * qcap, sb & 31, so);
#else
    act32_body(t, AT(const df_job *, jobs), njobs, (const u8 *)(qa0 + so), pq + (u64)(sb >> 5) * 32 * qcap, sb & 31);
#endif
}
#endif

/* ---- the FFN of a pass by expert ----
   A tile's weights serve every column, so the (position, pick) pairs of the pass are taken expert by
   expert: perm lists the pairs (position * n_used + pick) in the order of their experts, and grp
   cuts that list into groups of at most 32 pairs of one expert: {expert, first place in perm, pairs},
   gmax records, the unused ones with 0 pairs. A pair's products are the bytes ffn_out_body computes
   for it; the order changes no value.
   Both kernels take a warp per expert, lane c the positions c * ch to (c + 1) * ch - 1 (ch = the
   positions of a pass over 32, rounded up), so a thread walks ch positions and not the pass.
   k_ffn_cnt_m: cnt[e] = the pairs that picked e, cnt[NE + 32 e + c] = those of the lanes before c.
   The counts pass between lanes as floats (at most 2^24 pairs: exact). */
#define X_OPEN const int t = tid(), s = t & 31, e = t >> 5, U = g->n_used, NE = g->n_expert, ch = (nslot + 31) >> 5; \
    if (e >= NE) return; \
    const int b0 = s * ch, b1 = b0 + ch < nslot ? b0 + ch : nslot
KERNEL_M k_ffn_cnt_m(const df_dev *g, int *cnt, int *perm, int *grp, int nslot, u64 slab, int gmax) {
    (void)perm; (void)grp; (void)gmax;
    X_OPEN;
#ifdef DF_PACKED_EXPERT
    /* Normalize the picked weights once per position. The mix kernel
       uses the same weights for every output row. */
    for (int slot = t; slot < nslot; slot += NE * 32) {
        float *pw = AT_I(float *, g->pw, slot);
        float den = pw_sum(pw, U);
        if (den < 6.103515625e-5f) den = 6.103515625e-5f;
        const float es = g->expert_scale;
        for (int a = 0; a < U; a++) {
            float w = pw[a] / den;
            if (es != 0.0f && es != 1.0f) w *= es;
            pw[a] = w;
        }
    }
#endif
    int n = 0, before = 0;
#ifdef DF_PACKED_EXPERT
    if (U == 8) {
#pragma unroll 4
        for (int b = b0; b < b1; b++) {
            const v4u *pk = AT_I(const v4u *, g->pick, b);
            const v4u a = pk[0], v = pk[1];
            UNROLL_ALL for (int j = 0; j < 4; j++) n += (int)a[j] == e;
            UNROLL_ALL for (int j = 0; j < 4; j++) n += (int)v[j] == e;
        }
    } else
#endif
    for (int b = b0; b < b1; b++) {
        const int *pk = AT_I(const int *, g->pick, b);
        for (int a = 0; a < U; a++) n += pk[a] == e;
    }
#ifdef DF_PACKED_EXPERT
    float scan = (float)n;
    UNROLL_ALL for (int d = 1; d < 32; d *= 2) {
        const float v = wget(scan, s, (s - d) & 31);
        if (s >= d) scan += v;
    }
    before = (int)scan - n;
#else
    const float f = (float)n;
    WALL(f, f);
    for (int i = 0; i < 31; i++) { const int o = (int)WAT(f, f, i); before += o & -(i < s); }   /* every lane takes every WAT */
#endif
    cnt[NE + 32 * e + s] = before;
    if (s == 31) cnt[e] = before + n;
}
/* Its groups (lane 0) and its part of perm, after those of the experts before it: lane c sums the
   experts c, c + 32, ... before e. */
#ifdef DF_TIER_GROUP
KERNEL_M k_tier_grp_m(const df_dev *g, const int *cnt, int *perm, int *grp, int nslot, u64 slab, int gmax, const df_tier *m) {
#else
KERNEL_M k_ffn_grp_m(const df_dev *g, const int *cnt, int *perm, int *grp, int nslot, u64 slab, int gmax) {
#endif
    X_OPEN;
    int rl = 0, gl = 0, n = 0;
    for (int i = s; i < e; i += 32) { rl += cnt[i]; gl += (cnt[i] + 31) >> 5; }
    const int r = (int)wsum((float)rl, s), gi = (int)wsum((float)gl, s), c = cnt[e], ng = (c + 31) >> 5;
    if (s == 0) {
        int key=e;
#ifdef DF_TIER_GROUP
        /* Keep order and logical picks intact. The group key is consumed
           only by the gate/up and down products in this pass. */
        if (ng && m) {
            const int slot=m->slot[e];
            const u32 late=slot<0 || (slot<m->slots && m->age[slot]>=m->boundary);
            key=__builtin_bit_cast(int,(late<<31)|((u32)m->gates[e]<<16)|(u32)m->downs[e]);
        }
#endif
        for (int i = 0; i < ng; i++) { int *G = grp + 3 * (gi + i); G[0] = key; G[1] = r + 32 * i; G[2] = c - 32 * i < 32 ? c - 32 * i : 32; }
        if (e == NE - 1) for (int i = gi + ng; i < gmax; i++) grp[3 * i + 2] = 0;
    }
    int *out = perm + r + cnt[NE + 32 * e + s];
#ifdef DF_PACKED_EXPERT
    if (U == 8) {
#pragma unroll 4
        for (int b = b0; b < b1; b++) {
            const v4u *pk = AT_I(const v4u *, g->pick, b);
            const v4u a = pk[0], v = pk[1];
            UNROLL_ALL for (int j = 0; j < 4; j++) if ((int)a[j] == e) out[n++] = 8 * b + j;
            UNROLL_ALL for (int j = 0; j < 4; j++) if ((int)v[j] == e) out[n++] = 8 * b + 4 + j;
        }
        return;
    }
#endif
    for (int b = b0; b < b1; b++) {
        const int *pk = AT_I(const int *, g->pick, b);
        for (int a = 0; a < U; a++) if (pk[a] == e) out[n++] = b * U + a;
    }
}
#ifdef DF_PACKED_EXPERT
/* Each expert group shares its codes across all output rows. A warp reads
   the B operands in the order they enter mma.sync. A run holds
   1024 bytes of codes, 128 of scales and, for down, 128 of sums. Copy the
   last live column into the tail. Only live columns reach the output. */
/* GT: the order of GT1_XS and GT2_XS rows (gt_words8): lane c's two words are codes 8c .. 8c + 3 and
   8c + 4 .. 8c + 7 of the run, words 2c and 2c + 1 of its 32 bytes, and down takes no sums. */
/* A GT expert can serve a partial group in independent eight-column
   rounds. The packed strides stay fixed, including the tail of every row. */
#if defined(DF_TIER_SPLIT) && (!defined(DF_TIER_COLS) || DF_TIER_COLS == 32)
#error "adaptive rounds require an 8 or 16 column starting width"
#endif
#if defined(DF_TIER_COLS)
#if DF_TIER_COLS != 8 && DF_TIER_COLS != 16 && DF_TIER_COLS != 32
#error "GT column count must be 8, 16 or 32"
#endif
#if !defined(DF_TIER_PIPE) || DF_MG != 4
#error "narrow GT groups require the tiered packed path"
#endif
#define GT_GROUPS (DF_TIER_COLS / 8)
#define GT_DOWN_GROUPS GT_GROUPS
#else
#define GT_GROUPS DF_MG
#define GT_DOWN_GROUPS 4
#endif
template<int GT>
DEV void ff_pack_body(const df_dev *g, const df_job *jobs, const int *perm, const int *grp,
                      int gmax, u64 slab, u8 *out, int down) {
    const int t = tid(), n = jobs->n_in, gi = t / n, j = t & 31;
    if (gi >= gmax) return;
    const int k = (t - gi * n) >> 5;
    if (!down && k >= 32) return;
    const int nc = grp[3 * gi + 2];
    /* Repeat the last live column so every MMA can read a full tile.
       Both projections restrict stores to the original column count. */
    if (!nc) return;
#ifdef DF_TIER_COLS
    /* Keep whole MMA fragments, including the tail of the last one. */
#ifdef DF_TIER_SPLIT
    const int pad=nc<=DF_TIER_COLS?DF_TIER_COLS:(nc<=16?16:32);
    if (GT && j>=pad) return;
#else
    if (GT && (j & -DF_TIER_COLS) >= nc) return;
#endif
#endif
    const int U = g->n_used;
    const int p = perm[grp[3 * gi + 1] + (j < nc ? j : nc - 1)];
    const u8 *q = AT_I(const u8 *, jobs[down ? p % U : 0].xq, p / U);
    const v4u *b = (const v4u *)(q + 32 * k);
    const v4u lo = b[0], hi = b[1];
    if (down && (GT || DF_MG == 4)) {
        /* The two 256-wide blocks contribute runs k and k + 8.
           Group the codes, scales and sums by their shared low index. */
        if (k >= 8) return;
        u8 *dst = out + ((u64)gi * 8 + k) * 2560;
        const v4u lo2 = b[16], hi2 = b[17];
        if (GT) {
            UNROLL_ALL for (int c = 0; c < 2; c++) {
                ((v4u *)dst)[4 * j + c] = (v4u){lo[2 * c], lo[2 * c + 1], lo2[2 * c], lo2[2 * c + 1]};
                ((v4u *)dst)[4 * j + 2 + c] = (v4u){hi[2 * c], hi[2 * c + 1], hi2[2 * c], hi2[2 * c + 1]};
            }
        } else {
            UNROLL_ALL for (int c = 0; c < 4; c++)
                ((v4u *)dst)[4 * j + c] = (v4u){lo[c], hi[c], lo2[c], hi2[c]};
        }
        const int f = 2 * (j & ~1) + (j & 1);
        UNROLL_ALL for (int h = 0; h < 2; h++) {
            ((float *)(dst + 2048))[f + 2 * h] = ((const float *)(q + n))[k + 8 * h];
            if (!GT) ((int *)(dst + 2304))[f + 2 * h] = ((const int *)(q + n + n / 8))[k + 8 * h];
        }
    } else if (down) {
        u8 *dst = out + (u64)(t >> 5) * 1280;
        v4u *d = (v4u *)(dst + 32 * j);
        d[0] = (v4u){lo[0], hi[0], lo[1], hi[1]};
        d[1] = (v4u){lo[2], hi[2], lo[3], hi[3]};
        ((float *)(dst + 1024))[j] = ((const float *)(q + n))[k];
        ((int *)(dst + 1152))[j] = ((const int *)(q + n + n / 8))[k];
    } else {
        /* Match IQ4 nibble order and place the two runs of stripe k
           in one vector. Scales follow in pairs of columns. */
        u8 *dst = out + ((u64)gi * 32 + k) * 2304;
        const v4u lo2 = b[64], hi2 = b[65];
        if (GT) {
            UNROLL_ALL for (int c = 0; c < 2; c++) {
                ((v4u *)dst)[4 * j + c] = (v4u){lo[2 * c], lo[2 * c + 1], lo2[2 * c], lo2[2 * c + 1]};
                ((v4u *)dst)[4 * j + 2 + c] = (v4u){hi[2 * c], hi[2 * c + 1], hi2[2 * c], hi2[2 * c + 1]};
            }
        } else {
            UNROLL_ALL for (int c = 0; c < 4; c++)
                ((v4u *)dst)[4 * j + c] = (v4u){
                    iq4_perm(lo[c], hi[c], 0x5140u), iq4_perm(lo[c], hi[c], 0x7362u),
                    iq4_perm(lo2[c], hi2[c], 0x5140u), iq4_perm(lo2[c], hi2[c], 0x7362u)};
        }
        float *scale = (float *)(dst + 2048) + 2 * (j & ~1) + (j & 1);
        scale[0] = ((const float *)(q + n))[k];
        scale[2] = ((const float *)(q + n))[k + 32];
    }
}
KERNEL_M k_ff_pack_m(const df_dev *g, const df_job *jobs, const int *perm, const int *grp,
                     int gmax, u64 slab, u8 *out, int down) { ff_pack_body<0>(g, jobs, perm, grp, gmax, slab, out, down); }
KERNEL_M k_ff_pack_gt_m(const df_dev *g, const df_job *jobs, const int *perm, const int *grp,
                        int gmax, u64 slab, u8 *out, int down) { ff_pack_body<1>(g, jobs, perm, grp, gmax, slab, out, down); }

/* The first eight rows of an IQ4 tile hold gate weights and the next
   eight hold the matching up weights. Each stripe takes two runs. The
   512-wide down projection uses all 16 rows and only 16 stripes. */
typedef u64 pair_bits __attribute__((may_alias));

DEV void expert_tile(const df_job *b, const u8 *w, u64 row0, const u8 *packed, int gi, int nrow,
                     int m0, int s, int ty, float *v) {
    const int down = ty != 23;
    const int g = s >> 2, c = s & 3, nm = 4 % DF_MG == 0 ? DF_MG : 4 - m0;
    const u8 *wa = w + (row0 + (g < nrow ? g : nrow - 1)) * (u64)b->rb;
    const u8 *wb = down ? w + (row0 + (g + 8 < nrow ? g + 8 : nrow - 1)) * (u64)b->rb
                        : (const u8 *)b->w2 + (row0 + (g < nrow ? g : nrow - 1)) * (u64)b->rb;
    const u8 *base = packed + (u64)gi * (u64)b->n_in * (down ? 40 : 36);
    const int place = down ? 0 : (int)b->pl;
    /* Within each row quartet, lane c takes headers c and c+4 for
       gate and up. All eight low positions reuse those headers. */
    u64 hdr[2][2]; float dw[2][2];
    if (!down) {
        UNROLL_ALL for (int j = 0; j < 2; j++) {
            const int off = (c + j * 4) * (place ? 8 : 136);
            hdr[j][0] = *(const u64 *)(wa + off);
            hdr[j][1] = *(const u64 *)(wb + off);
        }
        UNROLL_ALL for (int j = 0; j < 2; j++) UNROLL_ALL for (int r = 0; r < 2; r++)
            dw[j][r] = W_HALF((u32)hdr[j][r] & 65535u);
    }
    float l1[DF_MV], l2[DF_MV], l4[DF_MV], l8[DF_MV], l16[DF_MV];
    LOOP1 for (int i1 = 0; i1 < 2; i1++) {
        LOOP1 for (int i2 = 0; i2 < 4; i2 += 2) {
            LOOP1 for (int i4 = 0; i4 < 8; i4 += 4) {
                int ls[2][2];
                if (!down) {
                    const int lo = i1 + i2 + i4;
                    UNROLL_ALL for (int j = 0; j < 2; j++) UNROLL_ALL for (int r = 0; r < 2; r++) {
                        const u64 h = hdr[j][r];
                        ls[j][r] = (int)((((u32)(h >> 32) >> (4 * lo)) & 15) | ((((u32)h >> (16 + 2 * lo)) & 3) << 4)) - 32;
                    }
                }
                /* Pair stripes 16 apart for IQ4 and 8 apart for down.
                   In down the missing upper 16 stripes contribute +0. */
                LOOP1 for (int outer = 0; outer < (down ? 1 : 2); outer++) {
                    UNROLL_ALL for (int inner = 0; inner < 2; inner++) {
                        const int i8 = (down ? inner : outer) * 8, i16 = down ? 0 : inner * 16;
                        float p[DF_MV];
                        UNROLL_ALL for (int i = 0; i < DF_MV; i++) p[i] = 0.0f;
                        const int stripe = i1 + i2 + i4 + i8 + i16;
                        const u8 *z = base + (u64)stripe * (down ? 1280 : 2304);
                        v4u codes[DF_MG], scales[DF_MG];
                        if (!down) {
                            UNROLL_ALL for (int m = 0; m < DF_MG; m++) if (m < nm) {
                                const int h = (DF_MG == 4 ? 0 : m0) + m;
                                codes[m] = ((const v4u *)z)[32 * h + s];
                                scales[m] = ((const v4u *)(z + 2048))[4 * h + c];
                            }
                        }
                        UNROLL_ALL for (int j = 0; j < (down ? 1 : 2); j++) {
                            const int k = stripe + j * 32;
                            word_t A, B;
                            if (down) {
                                run_word(ty, wa, 0, 0, k, c, &A);
                                run_word(ty, wb, 0, 0, k, c, &B);
                            } else {
                                /* Each 2048-wide IQ4 row has eight blocks. In the
                                   placed layout all eight headers precede the runs. */
                                const int lo = i1 + i2 + i4, hi = i8 / 8 + i16 / 8 + j * 4;
                                const int off = place ? 64 + 128 * lo + 16 * hi : 8 + 136 * hi + 16 * lo;
                                {
                                    const u32 w = ld32(wa + off + 4 * c);
                                    const u32 x = iq4_four(w), y = iq4_four(w >> 16);
                                    A.A = x;
                                    A.B = y;
                                }
                                {
                                    const u32 w = ld32(wb + off + 4 * c);
                                    const u32 x = iq4_four(w), y = iq4_four(w >> 16);
                                    B.A = x;
                                    B.B = y;
                                }
                                const int src = (s & 28) + outer + inner * 2;
                                A.dw = wget(dw[j][0], s, src);
                                B.dw = wget(dw[j][1], s, src);
                                A.sa = __builtin_bit_cast(int, wget(bits_f32((u32)ls[j][0]), s, src));
                                B.sa = __builtin_bit_cast(int, wget(bits_f32((u32)ls[j][1]), s, src));
                            }
                            u32 xb[DF_MG][2];
                            float fx[2 * DF_MG];
                            int sq[2 * DF_MG];
                            UNROLL_ALL for (int m = 0; m < DF_MG; m++) if (m < nm) {
                                const int h = (DF_MG == 4 ? 0 : m0) + m, pair = 4 * h + c;
                                if (!down) {
                                    xb[m][0] = codes[m][2 * j]; xb[m][1] = codes[m][2 * j + 1];
                                    fx[2 * m] = bits_f32(scales[m][2 * j]);
                                    fx[2 * m + 1] = bits_f32(scales[m][2 * j + 1]);
                                } else {
                                    const u64 x = ((const pair_bits *)z)[32 * h + s];
                                    const u64 f = ((const pair_bits *)(z + 1024))[pair];
                                    const u64 q = ((const pair_bits *)(z + 1152))[pair];
                                    xb[m][0] = (u32)x; xb[m][1] = (u32)(x >> 32);
                                    fx[2 * m] = bits_f32((u32)f); fx[2 * m + 1] = bits_f32((u32)(f >> 32));
                                    sq[2 * m] = (int)(u32)q; sq[2 * m + 1] = (int)(u32)(q >> 32);
                                }
                            }
                            const u32 a[4] = {A.A, B.A, A.B, B.B};
                            UNROLL_ALL for (int m = 0; m < DF_MG; m++) if (m < nm) {
                                int d[4];
                                MMA(d, a, xb[m]);
                                UNROLL_ALL for (int cc = 0; cc < 2; cc++) UNROLL_ALL for (int r = 0; r < 2; r++) {
                                    const word_t *R = r ? &B : &A;
                                    const int i = 4 * m + 2 * r + cc;
                                    p[i] = FMA((float)(R->sa * d[2 * r + cc]), R->dw * fx[2 * m + cc], p[i]);
                                    if (down) p[i] = FMA(-(float)(R->mn * sq[2 * m + cc]), R->dmin * fx[2 * m + cc], p[i]);
                                }
                            }
                        }
                        UNROLL_ALL for (int i = 0; i < DF_MV; i++) {
                            if (down) l8[i] = i8 ? l8[i] + (p[i] + 0.0f) : p[i] + 0.0f;
                            else l16[i] = i16 ? l16[i] + p[i] : p[i];
                        }
                    }
                    if (!down) {
                        UNROLL_ALL for (int i = 0; i < DF_MV; i++) l8[i] = outer ? l8[i] + l16[i] : l16[i];
                    }
                }
                UNROLL_ALL for (int i = 0; i < DF_MV; i++) l4[i] = i4 ? l4[i] + l8[i] : l8[i];
            }
            UNROLL_ALL for (int i = 0; i < DF_MV; i++) l2[i] = i2 ? l2[i] + l4[i] : l4[i];
        }
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) l1[i] = i1 ? l1[i] + l2[i] : l2[i];
    }
    UNROLL_ALL for (int i = 0; i < DF_MV; i++) v[i] = l1[i];
}
#endif

/* expert_tile's gate and up for GT1_XS and GT2_XS rows of 2048 inputs: rows g of gate (A) and of up (B)
   for the group's 32 columns, the codes as k_ff_pack_gt_m lays them out (gt_words8's order). Lane c holds
   the headers of blocks c and c + 4 of both rows (d and the eight run scales ls) and hands each run's
   to the lanes of its row; the sums and their order are tile_m's. */
template<int W>
DEV void gt_expert_tile(const df_job *b, u64 row0, const u8 *packed, int gi, int nrow, int m0, int s, int ty, float *v) {
    const int g = s >> 2, c = s & 3, bs = ty == 1002 ? 116 : 64;
    const u64 r = row0 + (u64)(g < nrow ? g : nrow - 1);
    const u8 *wa = (const u8 *)b->w + r * (u64)b->rb, *wb = (const u8 *)b->w2 + r * (u64)b->rb;
    const u8 *base = packed + (u64)gi * (u64)b->n_in * 36;
    float dw[2][2];
    u32 ls[2][2][2];
    UNROLL_ALL for (int j = 0; j < 2; j++) UNROLL_ALL for (int rr = 0; rr < 2; rr++) {
        const u8 *blk = (rr ? wb : wa) + (c + 4 * j) * bs;
        dw[j][rr] = W_HALF(ld32(blk) & 65535u);
        ls[j][rr][0] = ld32(blk + 4); ls[j][rr][1] = ld32(blk + 8);
    }
    float l1[4 * W], l2[4 * W], l4[4 * W], l8[4 * W], l16[4 * W];
    LOOP1 for (int i1 = 0; i1 < 2; i1++) {
        LOOP1 for (int i2 = 0; i2 < 4; i2 += 2) {
            LOOP1 for (int i4 = 0; i4 < 8; i4 += 4) {
                const int lo = i1 + i2 + i4;
                int sc[2][2];
                UNROLL_ALL for (int j = 0; j < 2; j++) UNROLL_ALL for (int rr = 0; rr < 2; rr++)
                    sc[j][rr] = (int)(i8)(u8)((i4 ? ls[j][rr][1] : ls[j][rr][0]) >> (8 * (lo & 3)));
                LOOP1 for (int outer = 0; outer < 2; outer++) {
                    UNROLL_ALL for (int inner = 0; inner < 2; inner++) {
                        float p[4 * W];
                        UNROLL_ALL for (int i = 0; i < 4 * W; i++) p[i] = 0.0f;
                        const int stripe = lo + 8 * outer + 16 * inner, src = (s & 28) + outer + inner * 2;
                        const u8 *z = base + (u64)stripe * 2304;
                        v4u codes[W], scales[W];
                        UNROLL_ALL for (int m = 0; m < W; m++) {     /* column group m0 + m */
                            codes[m] = ((const v4u *)z)[32 * (m0 + m) + s];
                            scales[m] = ((const v4u *)(z + 2048))[4 * (m0 + m) + c];
                        }
                        UNROLL_ALL for (int j = 0; j < 2; j++) {
                            const int k = stripe + 32 * j;
                            u32 ha[4], hb[4], a[4];
                            gt_planes8(ty, wa, k, c, ha);
                            gt_planes8(ty, wb, k, c, hb);
                            gt_words8(ty, ha, lo, c, &a[0], &a[2], 1);
                            gt_words8(ty, hb, lo, c, &a[1], &a[3], 1);
                            const float da = wget(dw[j][0], s, src), db = wget(dw[j][1], s, src);
                            const int sa = __builtin_bit_cast(int, wget(bits_f32((u32)sc[j][0]), s, src));
                            const int sb = __builtin_bit_cast(int, wget(bits_f32((u32)sc[j][1]), s, src));
                            UNROLL_ALL for (int m = 0; m < W; m++) {
                                const u32 xb[2] = {codes[m][2 * j], codes[m][2 * j + 1]};
                                const float fx[2] = {bits_f32(scales[m][2 * j]), bits_f32(scales[m][2 * j + 1])};
                                int d[4];
                                MMA(d, a, xb);
                                UNROLL_ALL for (int cc = 0; cc < 2; cc++) UNROLL_ALL for (int rr = 0; rr < 2; rr++) {
                                    const int i = 4 * m + 2 * rr + cc;
                                    p[i] = FMA((float)((rr ? sb : sa) * d[2 * rr + cc]), (rr ? db : da) * fx[cc], p[i]);
                                }
                            }
                        }
                        UNROLL_ALL for (int i = 0; i < 4 * W; i++) l16[i] = inner ? l16[i] + p[i] : p[i];
                    }
                    UNROLL_ALL for (int i = 0; i < 4 * W; i++) l8[i] = outer ? l8[i] + l16[i] : l16[i];
                }
                UNROLL_ALL for (int i = 0; i < 4 * W; i++) l4[i] = i4 ? l4[i] + l8[i] : l8[i];
            }
            UNROLL_ALL for (int i = 0; i < 4 * W; i++) l2[i] = i2 ? l2[i] + l4[i] : l4[i];
        }
        UNROLL_ALL for (int i = 0; i < 4 * W; i++) l1[i] = i1 ? l1[i] + l2[i] : l2[i];
    }
    UNROLL_ALL for (int i = 0; i < 4 * W; i++) v[i] = l1[i];
}
/* A launch over the groups: `per` threads per group; the thread's tile is tw, its columns the
   group's pairs perm[r0 ..], all of expert ex. */
#define G_ARGS const int *perm, const int *grp, int per, int gmax, u64 slab, Q_ARGS
#define G_OPEN const int t = tid(), s = t & 31, gi = t / per, tw = (t - gi * per) >> 5; \
    if (gi >= gmax) return; \
    const int ncol = grp[3 * gi + 2], ex = grp[3 * gi], *pr = perm + grp[3 * gi + 1]; \
    if (!ncol) return
/* Gate and up of the picked experts: g[pick][r] = silu(gate row . x) * (up row . x), tile tw of the
   F rows. jobs: the stage's table in the pass's first slot (job a = pick a; every job reads the same x). */
template<int W=GT_GROUPS>
DEV void ffx_m_body(const df_job *jobs, const df_dev *g, int T, G_ARGS) {
    G_OPEN;
    const int U = g->n_used, F = g->F;
    if (16 * tw >= F) return;
    const df_job *b = jobs;
    const int nrow = F - 16 * tw < 16 ? F - 16 * tw : 16, ty = TYPE_OF(b, T);
#ifdef DF_TIER_GROUP
    const u64 row0 = (u64)(b->aux ? (((u32)ex>>16)&32767u) : (u32)ex) * (u64)b->pick_rows + (u64)(16 * tw);
#else
    const u64 row0 = (u64)EXPERT_POS(b, ex) * (u64)b->pick_rows + (u64)(16 * tw);
#endif
#ifdef DF_TIER_COLS
    LOOP1 for (int m0 = 0; 8 * m0 < ncol; m0 += T == 1001 ? W : DF_MG) {
#else
    M_ROUNDS(ncol) {
#endif
        cols_t C;
#ifdef DF_PACKED_EXPERT
        if (T < 0)
#endif
            COLS(C, ncol, b->n_in, pr[j], (u64)b->xq - qa0, p / U);
        float v[2][DF_MV], a0[DF_MV], a1[DF_MV];
        int pc[M_NQ];
        const u64 gg = (u64)g->g;
#ifdef DF_PACKED_EXPERT
        if (T == 23) {
            LOOP1 for (int off = 0; off < nrow; off += 8) {
                float pair[DF_MV];
                expert_tile(b, (const u8 *)b->w, row0 + off, pq, gi, nrow - off, m0, s, ty, pair);
                UNROLL_ALL for (int q = 0; q < M_NQ; q++) pc[q] = pr[M_CQC(q, ncol)];
                const int r = off + (s >> 2);
                UNROLL_ALL for (int q = 0; q < M_NQ; q++) if (r < nrow && M_CQ(q) < ncol) {
                    const int p = pc[q], k = 4 * (q >> 1) + (q & 1);
                    AT_I(float *, gg, p / U)[(u64)(p % U) * F + 16 * tw + r] = silu1(pair[k]) * pair[k + 2];
                }
            }
            continue;
        } else if (T == 1001) {
            LOOP1 for (int off = 0; off < nrow; off += 8) {
                float pair[4 * W];
                gt_expert_tile<W>(b, row0 + off, pq, gi, nrow - off, m0, s, ty, pair);
                UNROLL_ALL for (int q = 0; q < 2 * W; q++) pc[q] = pr[M_CQC(q, ncol)];
                const int r = off + (s >> 2);
                UNROLL_ALL for (int q = 0; q < 2 * W; q++) if (r < nrow && M_CQ(q) < ncol) {
                    const int p = pc[q], k = 4 * (q >> 1) + (q & 1);
                    AT_I(float *, gg, p / U)[(u64)(p % U) * F + 16 * tw + r] = silu1(pair[k]) * pair[k + 2];
                }
            }
            continue;
        } else
#endif
        LOOP1 for (int h = 0; h < 2; h++) M_TILE(b, h ? b->w2 : b->w, h ? b->ws2 : b->ws, row0, &C, nrow, ncol, ty, v[h]);
        UNROLL_ALL for (int q = 0; q < M_NQ; q++) pc[q] = pr[M_CQC(q, ncol)];
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) { a0[i] = v[0][i]; a1[i] = v[1][i]; }
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) if (M_OK(i, nrow, ncol)) {
            const int p = pc[M_Q(i)];
            AT_I(float *, gg, p / U)[(u64)(p % U) * (u64)F + (u64)(16 * tw + M_ROW(i))] = silu1(a0[i]) * a1[i];
        }
    }
}
#define K_FFX(name, T) \
    KERNEL_M name(const df_job *jobs, const df_dev *g, G_ARGS) { ffx_m_body(jobs, g, T, perm, grp, per, gmax, slab, qa0, pq, qcap); }
K_FFX(k_ffx_m, -1)
#ifdef DF_PACKED_EXPERT
KERNEL_M k_ffx_gt_packed_m(const df_job *jobs, const df_dev *g, G_ARGS) { sp_tab_fill(); ffx_m_body(jobs, g, 1001, perm, grp, per, gmax, slab, qa0, pq, qcap); }
#ifdef DF_TIER_PIPE
/* Each 512-row gate group owns four full CTAs. Skip whole groups before the
   shared lookup table barrier. The second launch covers precisely the misses. */
DEV void tier_gate(const df_job *jobs,const df_dev *g,int late,G_ARGS) {
    const int i=tid()/per;
    if (i>=gmax || !grp[3*i+2]) return;
#ifdef DF_TIER_GROUP
    const int fresh=grp[3*i]<0;
#else
    const df_tier *m=(const df_tier *)(jobs->aux-__builtin_offsetof(df_tier,gates));
    const int slot=m->slot[grp[3*i]];
    const int fresh=slot<0 || (slot<m->slots && m->age[slot]>=m->boundary);
#endif
    if (fresh!=late) return;
    sp_tab_fill();
#ifdef DF_TIER_SPLIT
    /* A group already fits in 32. Use a single width for every warp in
       that group so a popularity spike never makes us reread its weights. */
    const int n=grp[3*i+2];
#if DF_TIER_COLS == 8
    if (n<=8) return ffx_m_body<1>(jobs,g,1001,perm,grp,per,gmax,slab,qa0,pq,qcap);
#endif
    if (n<=16) return ffx_m_body<2>(jobs,g,1001,perm,grp,per,gmax,slab,qa0,pq,qcap);
    ffx_m_body<4>(jobs,g,1001,perm,grp,per,gmax,slab,qa0,pq,qcap);
#else
    ffx_m_body(jobs,g,1001,perm,grp,per,gmax,slab,qa0,pq,qcap);
#endif
}
KERNEL_M k_tier_hot_m(const df_job *jobs,const df_dev *g,G_ARGS) {
    tier_gate(jobs,g,0,perm,grp,per,gmax,slab,qa0,pq,qcap);
}
KERNEL_M k_tier_late_m(const df_job *jobs,const df_dev *g,G_ARGS) {
    tier_gate(jobs,g,1,perm,grp,per,gmax,slab,qa0,pq,qcap);
}
#endif
K_FFX(k_ffx_iq4_packed_m, 23)
#else
K_FFX(k_ffx_iq4_m, 23)
#endif
#if defined(DF_PACKED_EXPERT) && DF_MG == 4

/* Each down row has two blocks. Expand all eight six-bit scales and
   minima in each header once, retaining four per word. */
struct down_header { u32 sc[2], mn[2]; float dw, dm; };

/* In [2^-14, 2^-13), 8192 binary32 steps equal 2^-24.
   Subtracting the lower bound is exact. Restore the sign after the subtraction. */
DEV float down_half(u32 h) {
    const u32 m = h & 0x7fffu;
    const float sub = bits_f32(0x38800000u | ((m & 1023u) << 13)) - 0.00006103515625f;
    const u32 norm = (m << 13) + (m >= 0x7c00u ? 0x70000000u : 0x38000000u);
    const u32 mag = m < 1024u ? __builtin_bit_cast(u32, sub) : norm;
    return bits_f32(((h & 0x8000u) << 16) | mag);
}

DEV down_header down_load(const u8 *row) {
    const v4u h = *(const v4u *)row;
    down_header H;
    H.sc[0] = h[1] & 0x3f3f3f3fu;
    H.mn[0] = h[2] & 0x3f3f3f3fu;
    H.sc[1] = (h[3] & 0x0f0f0f0fu) | ((h[1] >> 2) & 0x30303030u);
    H.mn[1] = ((h[3] >> 4) & 0x0f0f0f0fu) | ((h[2] >> 2) & 0x30303030u);
    H.dw = down_half(h[0] & 65535);
    H.dm = down_half(h[0] >> 16);
    return H;
}

template<int G>
DEV void down_tile(const u8 *const *row, const down_header (*hdr)[2],
                   const u8 *packed, int m0, int s, int ty, float *v) {
    const int bs = ty == 13 ? 176 : 144, c = s & 3;
    float l1[4 * G], l2[4 * G], l4[4 * G], l8[4 * G];
    LOOP1 for (int i1 = 0; i1 < 2; i1++) {
        LOOP1 for (int i2 = 0; i2 < 4; i2 += 2) {
            const int lo = i1 + i2;
            LOOP1 for (int high = 0; high < 2; high++) {
                const int j = lo + 4 * high;
                const u8 *z = packed + 2560 * j;
                v4u codes[G], scales[G], sums[G];
                UNROLL_ALL for (int m = 0; m < G; m++) {
                    const int col = m0 + m, pair = 4 * col + c;
                    codes[m] = ((const v4u *)z)[32 * col + s];
                    scales[m] = ((const v4u *)(z + 2048))[pair];
                    sums[m] = ((const v4u *)(z + 2304))[pair];
                }
                UNROLL_ALL for (int h = 0; h < 2; h++) {
                    u32 a[4], xb[G][2];
                    int scale[2], mn[2], sq[G][2];
                    float fx[G][2];
                    UNROLL_ALL for (int m = 0; m < G; m++) {
                        UNROLL_ALL for (int t = 0; t < 2; t++) {
                            xb[m][t] = codes[m][2 * h + t];
                            fx[m][t] = bits_f32(scales[m][2 * h + t]);
                            sq[m][t] = (int)sums[m][2 * h + t];
                        }
                    }
                    UNROLL_ALL for (int r = 0; r < 2; r++) {
                        const down_header *H = &hdr[r][h];
                        scale[r] = ((high ? H->sc[1] : H->sc[0]) >> (8 * lo)) & 63;
                        mn[r] = ((high ? H->mn[1] : H->mn[0]) >> (8 * lo)) & 63;
                        const u8 *block = row[r] + h * bs;
                        const u32 w = ld32(block + 16 + 16 * j + 4 * c);
                        a[r] = w & 0x0f0f0f0fu;
                        a[r + 2] = (w >> 4) & 0x0f0f0f0fu;
                        if (ty == 13) {
                            const u32 hb = ld32(block + 144 + 4 * j) >> (4 * c);
                            a[r] |= spread4(hb & 15) << 4;
                            a[r + 2] |= spread4((hb >> 16) & 15) << 4;
                        }
                    }
                    UNROLL_ALL for (int m = 0; m < G; m++) {
                        int d[4];
                        MMA(d, a, xb[m]);
                        UNROLL_ALL for (int r = 0; r < 2; r++) UNROLL_ALL for (int cc = 0; cc < 2; cc++) {
                            const int o = 2 * r + cc, i = 4 * m + o;
                            const down_header *H = &hdr[r][h];
                            float p = FMA((float)(scale[r] * d[o]), H->dw * fx[m][cc], 0.0f);
                            p = FMA(-(float)(mn[r] * sq[m][cc]), H->dm * fx[m][cc], p);
                            const float y = p + 0.0f;
                            l8[i] = h ? l8[i] + y : y;
                        }
                    }
                }
                UNROLL_ALL for (int i = 0; i < 4 * G; i++) l4[i] = high ? l4[i] + l8[i] : l8[i];
            }
            UNROLL_ALL for (int i = 0; i < 4 * G; i++) l2[i] = i2 ? l2[i] + l4[i] : l4[i];
        }
        UNROLL_ALL for (int i = 0; i < 4 * G; i++) l1[i] = i1 ? l1[i] + l2[i] : l2[i];
    }
    UNROLL_ALL for (int i = 0; i < 4 * G; i++) v[i] = l1[i];
}
#endif
#ifdef DF_PACKED_EXPERT
/* down_tile for GT1_XS and GT2_XS rows of 512 inputs (two blocks): rows g and g + 8 (row[0], row[1]),
   columns 8 m0 .. 8 (m0 + G) - 1, the codes as k_ff_pack_gt_m lays them out. dw[r][h] and ls[r][h]: block
   h's d and its eight run scales. No minima: GT rows have none. */
template<int G>
DEV void gt_down_tile(const u8 *const *row, const float (*dw)[2], const u32 (*ls)[2][2],
                      const u8 *packed, int m0, int s, int ty, float *v) {
    const int bs = ty == 1002 ? 116 : 64, c = s & 3;
    float l1[4 * G], l2[4 * G], l4[4 * G], l8[4 * G];
    LOOP1 for (int i1 = 0; i1 < 2; i1++) {
        LOOP1 for (int i2 = 0; i2 < 4; i2 += 2) {
            const int lo = i1 + i2;
            LOOP1 for (int high = 0; high < 2; high++) {
                const int j = lo + 4 * high;
                const u8 *z = packed + 2560 * j;
                v4u codes[G], scales[G];
                UNROLL_ALL for (int m = 0; m < G; m++) {
                    const int col = m0 + m;
                    codes[m] = ((const v4u *)z)[32 * col + s];
                    scales[m] = ((const v4u *)(z + 2048))[4 * col + c];
                }
                UNROLL_ALL for (int h = 0; h < 2; h++) {
                    u32 a[4];
                    int scale[2];
                    UNROLL_ALL for (int r = 0; r < 2; r++) {
                        scale[r] = (int)(i8)(u8)((high ? ls[r][h][1] : ls[r][h][0]) >> (8 * lo));
                        u32 w[4];
                        gt_planes8(ty, row[r] + h * bs, j, c, w);
                        gt_words8(ty, w, j, c, &a[r], &a[r + 2], 1);
                    }
                    UNROLL_ALL for (int m = 0; m < G; m++) {
                        const u32 xb[2] = {codes[m][2 * h], codes[m][2 * h + 1]};
                        int d[4];
                        MMA(d, a, xb);
                        UNROLL_ALL for (int r = 0; r < 2; r++) UNROLL_ALL for (int cc = 0; cc < 2; cc++) {
                            const int o = 2 * r + cc, i = 4 * m + o;
                            const float p = FMA((float)(scale[r] * d[o]), dw[r][h] * bits_f32(scales[m][2 * h + cc]), 0.0f);
                            const float y = p + 0.0f;
                            l8[i] = h ? l8[i] + y : y;
                        }
                    }
                }
                UNROLL_ALL for (int i = 0; i < 4 * G; i++) l4[i] = high ? l4[i] + l8[i] : l8[i];
            }
            UNROLL_ALL for (int i = 0; i < 4 * G; i++) l2[i] = i2 ? l2[i] + l4[i] : l4[i];
        }
        UNROLL_ALL for (int i = 0; i < 4 * G; i++) l1[i] = i1 ? l1[i] + l2[i] : l2[i];
    }
    UNROLL_ALL for (int i = 0; i < 4 * G; i++) v[i] = l1[i];
}
#endif
/* Down of the picked experts: dn[pick][i] = down row i . g[pick], tile tw of the E rows. jobs: the
   ffn_down table in the pass's first slot (job a reads g[a]). */
template<int W=GT_DOWN_GROUPS>
DEV void ffd_m_body(const df_dev *g, const df_job *jobs, int T, G_ARGS) {
    G_OPEN;
    const int U = g->n_used, E = g->E;
    if (16 * tw >= E) return;
    const df_job *b = jobs;
    const int nrow = E - 16 * tw < 16 ? E - 16 * tw : 16, ty = TYPE_OF(b, T);
#ifdef DF_TIER_GROUP
    const u64 row0 = (u64)(b->aux ? ((u32)ex&65535u) : (u32)ex) * (u64)b->pick_rows + (u64)(16 * tw);
#else
    const u64 row0 = (u64)EXPERT_POS(b, ex) * (u64)b->pick_rows + (u64)(16 * tw);
#endif
#if defined(DF_PACKED_EXPERT) && DF_MG == 4
    if (T == 12) {
        const u8 *packed = pq + (u64)gi * 20480;
        /* Both 16-column rounds share the same weight rows and scales. */
        const int bs = ty == 13 ? 176 : 144;
        const u8 *row[2];
        down_header hdr[2][2];
        UNROLL_ALL for (int r = 0; r < 2; r++) {
            const int rr = (s >> 2) + 8 * r;
            row[r] = (const u8 *)b->w + (row0 + (rr < nrow ? rr : nrow - 1)) * (u64)b->rb;
            UNROLL_ALL for (int j = 0; j < 2; j++) hdr[r][j] = down_load(row[r] + j * bs);
        }
        const int G = 2;
        LOOP1 for (int m0 = 0; 8 * m0 < ncol; m0 += G) {
            float v[4 * G];
            down_tile<G>(row, hdr, packed, m0, s, ty, v);
            UNROLL_ALL for (int q = 0; q < 2 * G; q++) {
                const int col = M_CQ(q);
                if (col < ncol) {
                    const int p = pr[col];
                    const int slot = U == 8 ? p >> 3 : p / U, pick = U == 8 ? p & 7 : p % U;
                    float *dst = AT_I(float *, g->dn, slot) + (u64)pick * E + 16 * tw;
                    UNROLL_ALL for (int r = 0; r < 2; r++) {
                        const int j = (s >> 2) + 8 * r;
                        if (j < nrow) dst[j] = v[4 * (q >> 1) + 2 * r + (q & 1)];
                    }
                }
            }
        }
        return;
    }
#endif
#ifdef DF_PACKED_EXPERT
    if (T == 1001) {
        const u8 *packed = pq + (u64)gi * 20480;
        /* As above, the headers read once: block h's d and run scales of rows g and g + 8. */
        const int bs = ty == 1002 ? 116 : 64;
        const u8 *row[2];
        float dw[2][2];
        u32 ls[2][2][2];
        UNROLL_ALL for (int r = 0; r < 2; r++) {
            const int rr = (s >> 2) + 8 * r;
            row[r] = (const u8 *)b->w + (row0 + (rr < nrow ? rr : nrow - 1)) * (u64)b->rb;
            UNROLL_ALL for (int h = 0; h < 2; h++) {
                const u8 *blk = row[r] + h * bs;
                dw[r][h] = W_HALF(ld32(blk) & 65535u);
                ls[r][h][0] = ld32(blk + 4); ls[r][h][1] = ld32(blk + 8);
            }
        }
        const int G = W;
        LOOP1 for (int m0 = 0; 8 * m0 < ncol; m0 += G) {
            float v[4 * G];
            gt_down_tile<G>(row, dw, ls, packed, m0, s, ty, v);
            UNROLL_ALL for (int q = 0; q < 2 * G; q++) {
                const int col = M_CQ(q);
                if (col < ncol) {
                    const int p = pr[col];
                    const int slot = U == 8 ? p >> 3 : p / U, pick = U == 8 ? p & 7 : p % U;
                    float *dst = AT_I(float *, g->dn, slot) + (u64)pick * E + 16 * tw;
                    UNROLL_ALL for (int r = 0; r < 2; r++) {
                        const int j = (s >> 2) + 8 * r;
                        if (j < nrow) dst[j] = v[4 * (q >> 1) + 2 * r + (q & 1)];
                    }
                }
            }
        }
        return;
    }
#endif
    M_ROUNDS(ncol) {
        cols_t C;
#ifdef DF_PACKED_EXPERT
        if (T < 0)
#endif
            COLS(C, ncol, b->n_in, pr[j], (u64)jobs[p % U].xq - qa0, p / U);
        float v[DF_MV];
        int pc[M_NQ];
        const u64 dn = (u64)g->dn;
#ifdef DF_PACKED_EXPERT
        if (T == 12) {
            expert_tile(b, (const u8 *)b->w, row0, pq, gi, nrow, m0, s, ty, v);
        } else
#endif
        M_TILE(b, b->w, b->ws, row0, &C, nrow, ncol, ty, v);
        UNROLL_ALL for (int q = 0; q < M_NQ; q++) pc[q] = pr[M_CQC(q, ncol)];
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) if (M_OK(i, nrow, ncol)) {
            const int p = pc[M_Q(i)];
            AT_I(float *, dn, p / U)[(u64)(p % U) * (u64)E + (u64)(16 * tw + M_ROW(i))] = v[i];
        }
    }
}
#define K_FFD(name, T) \
    KERNEL_M name(const df_dev *g, const df_job *jobs, G_ARGS) { ffd_m_body(g, jobs, T, perm, grp, per, gmax, slab, qa0, pq, qcap); }
K_FFD(k_ffd_m, -1)
#ifdef DF_PACKED_EXPERT
KERNEL_M k_ffd_gt_packed_m(const df_dev *g, const df_job *jobs, G_ARGS) {
    sp_tab_fill();
#ifdef DF_TIER_SPLIT
    const int i=tid()/per;
    if (i>=gmax) return;
    const int n=grp[3*i+2];
#if DF_TIER_COLS == 8
    if (n<=8) return ffd_m_body<1>(g,jobs,1001,perm,grp,per,gmax,slab,qa0,pq,qcap);
#endif
    if (n<=16) return ffd_m_body<2>(g,jobs,1001,perm,grp,per,gmax,slab,qa0,pq,qcap);
    ffd_m_body<4>(g,jobs,1001,perm,grp,per,gmax,slab,qa0,pq,qcap);
#else
    ffd_m_body(g,jobs,1001,perm,grp,per,gmax,slab,qa0,pq,qcap);
#endif
}
K_FFD(k_ffd_qk_packed_m, 12)
#else
K_FFD(k_ffd_qk_m, 12)
#endif
/* The tail: the shared expert's down product, tile tw of the E rows for a group of positions; then
   per position the picked ones from dn, weighted and summed as in ffn_out_body. */
DEV void ffn_mix_m_body(const df_dev *g, const df_job *jobs, int TS, M_ARGS) {
    M_OPEN;
    const int U = g->n_used, E = g->E;
    if (16 * tw >= E || !live) return;
    const df_job *b = jobs + U;
    const int nrow = E - 16 * tw < 16 ? E - 16 * tw : 16;
    M_ROUNDS(npos) {
        cols_t C;
        COLS(C, npos, b->n_in, 0, (u64)b->xq - qa0, slot0 + j);
        float v[DF_MV], acc[DF_MV], o[DF_MV], sg[M_NQ];
        const float *pwq[M_NQ], *dn[DF_MV];
#ifndef DF_PACKED_EXPERT
        float ws[M_NQ];
        const float es = g->expert_scale;
#endif
#if defined(DF_PACKED) && DF_MG == 4
        if (TS == 8 && b->n_in == 512) {
            const u8 *z = z_rec(pq, qcap, (u64)b->xq - qa0, slot0);
            mix_short<8, 16, 4>(b, 16 * tw, z, nrow, m0, s, v);
        } else
#endif
            M_TILE(b, b->w, b->ws, 16 * tw, &C, nrow, npos, TYPE_OF(b, TS), v);
        /* Each column takes its shared gate and accumulates down products in pick order. */
        UNROLL_ALL for (int q = 0; q < M_NQ; q++) {
            pwq[q] = AT_I(const float *, g->pw, slot0 + M_CQC(q, npos));
            sg[q] = *AT_I(const float *, g->sg, slot0 + M_CQC(q, npos));
        }
#ifndef DF_PACKED_EXPERT
        UNROLL_ALL for (int q = 0; q < M_NQ; q++) {
            ws[q] = pw_sum(pwq[q], U);
            if (ws[q] < 6.103515625e-5f) ws[q] = 6.103515625e-5f;
        }
#endif
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) dn[i] = AT_I(const float *, g->dn, slot0 + M_CQC(M_Q(i), npos)) + 16 * tw + M_ROWC(i, nrow);
        LOOP1 for (int a = 0; a < U; a++) {
            float wa[M_NQ], y[DF_MV];
            UNROLL_ALL for (int q = 0; q < M_NQ; q++) wa[q] = pwq[q][a];
            UNROLL_ALL for (int i = 0; i < DF_MV; i++) y[i] = dn[i][(u64)a * (u64)E];
#ifndef DF_PACKED_EXPERT
            UNROLL_ALL for (int q = 0; q < M_NQ; q++) {
                wa[q] = wa[q] / ws[q];
                if (es != 0.0f && es != 1.0f) wa[q] = wa[q] * es;
            }
#endif
            UNROLL_ALL for (int i = 0; i < DF_MV; i++) acc[i] = a == 0 ? y[i] * wa[M_Q(i)] : acc[i] + y[i] * wa[M_Q(i)];
        }
        UNROLL_ALL for (int i = 0; i < DF_MV; i++) o[i] = acc[i] + v[i] * sg[M_Q(i)];
        res_add_m(g, slab, slot0, 16 * tw, nrow, npos, m0, s, o);
    }
}
#define K_MIX(name, TS) \
    KERNEL_M name##_m(const df_dev *g, const df_job *jobs, M_ARGS) { ffn_mix_m_body(g, jobs, TS, per, nslot, slab, qa0, pq, qcap); }
K_MIX(k_ffn_mix, -1) K_MIX(k_ffn_mix_q8, 8)
#endif
