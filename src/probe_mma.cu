/* Integer tensor-core probe kernels (mma.sync m16n8k32, signed bytes into 32-bit sums): what the
   exact-block form of L-5 can reach when one launch serves 8 G positions. Not part of the law
   artifact. Integer sums are exact, so any order gives the same bits.
   A warp serves a tile of 16 weight rows. Per chunk of 32 inputs it holds the tile's 16 x 32 weight
   bytes (16 per thread) and, per group of 8 positions, the 32 x 8 input bytes (8 per thread); the
   instruction adds the 16 x 8 dot products into 4 sums per thread. The host lays the bytes out
   thread by thread (it derives which thread holds which element from the card, see m3_probe.c),
   so a kernel only loads registers.
   pb_mma_gG   weights as signed bytes, 16 per thread and chunk
   pb_mmac_gG  weights as 4-bit codes, 8 bytes per thread and chunk, widened in the kernel through
               a table of 256 byte pairs (the IQ4_XS code values), as weights held resident would be
   Compiled for sm_80, PTX 7.0. */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64p;
typedef u32 v4u __attribute__((vector_size(16)));
typedef u32 v2u __attribute__((vector_size(8)));
#define KERNEL extern "C" __attribute__((global)) void
#define DEV static inline __attribute__((device, always_inline))
#define P_ALL _Pragma("clang loop unroll(full)")
#define P_OFF _Pragma("clang loop unroll(disable)")
DEV int tid() { return (int)(__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x()); }
DEV void mma(int *d, v4u a, v2u b) {
    int d0, d1, d2, d3;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 %{%0,%1,%2,%3%}, %{%4,%5,%6,%7%}, %{%8,%9%}, %{%10,%11,%12,%13%};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
}

KERNEL pm_nop(int *out) { (void)out; }

/* xbuf: ngroup groups of nchunk chunks of 256 bytes (thread s reads 8 at 8 s). Warp w takes the G
   groups from (w mod (ngroup / G)) G. out: 4 G sums per thread. */
#define PB_MMA(G) \
KERNEL pb_mma_g##G(const u8 *xbuf, const u8 *wbuf, int *out, int nwarps, int nchunk, int ngroup) { \
    int t = tid(), w = t >> 5, s = t & 31; \
    if (w >= nwarps) return; \
    const v4u *wp = (const v4u *)(wbuf + (u64p)w * (u64p)nchunk * 512) + s; \
    const v2u *xp = (const v2u *)(xbuf + (u64p)((w % (ngroup / G)) * G) * (u64p)nchunk * 256) + s; \
    int d[G][4]; \
    P_ALL for (int g = 0; g < G; g++) P_ALL for (int i = 0; i < 4; i++) d[g][i] = 0; \
    P_OFF for (int c = 0; c < nchunk; c++) { \
        v4u a = wp[32 * c]; \
        v2u b[G]; \
        P_ALL for (int g = 0; g < G; g++) b[g] = xp[((u64p)g * (u64p)nchunk + c) * 32]; \
        P_ALL for (int g = 0; g < G; g++) mma(d[g], a, b[g]); \
    } \
    P_ALL for (int g = 0; g < G; g++) P_ALL for (int i = 0; i < 4; i++) out[((u64p)t * G + g) * 4 + i] = d[g][i]; \
}
PB_MMA(1) PB_MMA(2) PB_MMA(4)

/* wbuf: per warp and chunk 256 bytes of codes (thread s reads 8 at 8 s; nibble n of the 64 bits is
   the code of the thread's byte n). lut: 256 pairs, lut[b] = value(b & 15) | value(b >> 4) << 8. */
#define PB_MMAC(G) \
KERNEL pb_mmac_g##G(const u8 *xbuf, const u8 *wbuf, int *out, int nwarps, int nchunk, int ngroup, const u16 *lut) { \
    int t = tid(), w = t >> 5, s = t & 31; \
    if (w >= nwarps) return; \
    const u64p *wp = (const u64p *)(wbuf + (u64p)w * (u64p)nchunk * 256) + s; \
    const v2u *xp = (const v2u *)(xbuf + (u64p)((w % (ngroup / G)) * G) * (u64p)nchunk * 256) + s; \
    int d[G][4]; \
    P_ALL for (int g = 0; g < G; g++) P_ALL for (int i = 0; i < 4; i++) d[g][i] = 0; \
    P_OFF for (int c = 0; c < nchunk; c++) { \
        u64p q = wp[32 * c]; \
        v2u b[G]; \
        P_ALL for (int g = 0; g < G; g++) b[g] = xp[((u64p)g * (u64p)nchunk + c) * 32]; \
        v4u a; \
        P_ALL for (int i = 0; i < 4; i++) a[i] = (u32)lut[(q >> (16 * i)) & 255] | ((u32)lut[(q >> (16 * i + 8)) & 255] << 16); \
        P_ALL for (int g = 0; g < G; g++) mma(d[g], a, b[g]); \
    } \
    P_ALL for (int g = 0; g < G; g++) P_ALL for (int i = 0; i < 4; i++) out[((u64p)t * G + g) * 4 + i] = d[g][i]; \
}
PB_MMAC(1) PB_MMAC(2) PB_MMAC(4)
