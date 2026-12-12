/* Calibration kernels for the 3090 Ti cost model: what a warp's instruction costs by kind, alone on
   its SM and with 2 .. 64 warps beside it. Not part of the law artifact. Every kernel runs n
   iterations of 8 like operations in a warp and writes a value that depends on all of them.
   pc_alu    8 integer accumulators, 2 operations each (no memory)
   pc_fma    8 binary32 accumulators, one fma each
   pc_chain  one accumulator, 8 fma in a row
   pc_fold   8 x (integer multiply, convert, multiply, fma): the float step of an L-5 term
   pc_tree   one L-4 tree over the warp (5 shuffles, 5 adds) per iteration
   pc_mma    8 x mma.sync m16n8k32 on registers
   pc_hot1   8 loads of 4 B per lane, the warp's 32 lanes in one 128 B line, 4 KiB reread
   pc_hot32  8 loads of 4 B per lane, every lane in a line of its own, 32 KiB reread
   pc_sm     8 loads of 4 B per lane from shared memory, no two lanes in one bank
   pc_far1   8 loads of 4 B per lane, one line per load, 512 KiB per warp before a line is read again
   pc_far32  8 loads of 4 B per lane, 32 lines per load, 512 KiB per warp before a line is read again
   Compiled for sm_80, PTX 7.0. */
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64p;
#define KERNEL extern "C" __attribute__((global)) void
#define DEV static inline __attribute__((device, always_inline))
#define P_ALL _Pragma("clang loop unroll(full)")
#define P_OFF _Pragma("clang loop unroll(disable)")
DEV int tid() { return (int)(__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x()); }
#define OPEN int t = tid(), w = t >> 5, s = t & 31; if (w >= nwarps) return; (void)s

KERNEL pc_nop(u32 *out, int nwarps, int n) { (void)out; (void)nwarps; (void)n; }

KERNEL pc_alu(u32 *out, int nwarps, int n) {
    OPEN;
    u32 a[8];
    P_ALL for (int i = 0; i < 8; i++) a[i] = (u32)t + i;
    P_OFF for (int k = 0; k < n; k++) P_ALL for (int i = 0; i < 8; i++) a[i] = (a[i] ^ (u32)k) + (a[i] >> 3);
    u32 r = 0;
    P_ALL for (int i = 0; i < 8; i++) r ^= a[i];
    out[t] = r;
}
KERNEL pc_fma(u32 *out, int nwarps, int n, float c, float d) {
    OPEN;
    float a[8];
    P_ALL for (int i = 0; i < 8; i++) a[i] = (float)(s + i);
    P_OFF for (int k = 0; k < n; k++) P_ALL for (int i = 0; i < 8; i++) a[i] = __builtin_fmaf(a[i], c, d);
    float r = 0.0f;
    P_ALL for (int i = 0; i < 8; i++) r += a[i];
    out[t] = (u32)r;
}
KERNEL pc_chain(u32 *out, int nwarps, int n, float c, float d) {
    OPEN;
    float a = (float)s;
    P_OFF for (int k = 0; k < n; k++) P_ALL for (int i = 0; i < 8; i++) a = __builtin_fmaf(a, c, d);
    out[t] = (u32)a;
}
KERNEL pc_fold(u32 *out, int nwarps, int n, float c, int m) {
    OPEN;
    float p[8];
    int q[8];
    P_ALL for (int i = 0; i < 8; i++) { p[i] = 0.0f; q[i] = t + i; }
    P_OFF for (int k = 0; k < n; k++) P_ALL for (int i = 0; i < 8; i++) { q[i] += k; p[i] = __builtin_fmaf((float)(m * q[i]), c * (float)q[i], p[i]); }
    float r = 0.0f;
    P_ALL for (int i = 0; i < 8; i++) r += p[i];
    out[t] = (u32)r;
}
DEV float shfl(float v, int lane) {
    float r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(lane));
    return r;
}
KERNEL pc_tree(u32 *out, int nwarps, int n, float c) {
    OPEN;
    float a = (float)s, r = 0.0f;
    P_OFF for (int k = 0; k < n; k++) {
        float v = a;
        P_ALL for (int h = 16; h > 0; h >>= 1) v = v + shfl(v, s ^ h);
        a = v * c;
        r += a;
    }
    out[t] = (u32)r;
}
KERNEL pc_mma(u32 *out, int nwarps, int n) {
    OPEN;
    int d[4] = {0, 0, 0, 0};
    u32 a0 = (u32)t * 0x01010101u, b0 = (u32)s * 0x01000193u;
    P_OFF for (int k = 0; k < n; k++) P_ALL for (int i = 0; i < 8; i++) {
        int e0, e1, e2, e3;
        const u32 a1 = a0 + (u32)i, b1 = b0 ^ (u32)k;
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 %{%0,%1,%2,%3%}, %{%4,%5,%6,%7%}, %{%8,%9%}, %{%10,%11,%12,%13%};"
            : "=r"(e0), "=r"(e1), "=r"(e2), "=r"(e3)
            : "r"(a0), "r"(a1), "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
        d[0] = e0; d[1] = e1; d[2] = e2; d[3] = e3;
    }
    out[t] = (u32)(d[0] ^ d[1] ^ d[2] ^ d[3]);
}
/* buf: per warp a region of its own (span bytes). */
#define PC_LD(name, ADDR) \
KERNEL name(u32 *out, int nwarps, int n, const u8 *buf, u64p span) { \
    OPEN; \
    const u8 *b = buf + (u64p)w * span; \
    u32 a[8]; \
    P_ALL for (int i = 0; i < 8; i++) a[i] = 0; \
    P_OFF for (int k = 0; k < n; k++) P_ALL for (int i = 0; i < 8; i++) a[i] ^= *(const u32 *)(b + (ADDR)); \
    u32 r = 0; \
    P_ALL for (int i = 0; i < 8; i++) r ^= a[i]; \
    out[t] = r; \
}
PC_LD(pc_hot1, (u64p)(((k & 3) * 8 + i) * 128 + 4 * s))
PC_LD(pc_hot32, (u64p)((((k & 7) * 32 + s) * 128) + 4 * i))
PC_LD(pc_far1, (u64p)(((k & 511) * 8 + i) * 128 + 4 * s))
PC_LD(pc_far32, (u64p)((((k & 15) * 8 + i) * 32 + s) * 128))
KERNEL pc_sm(u32 *out, int nwarps, int n) {
    OPEN;
    static __attribute__((shared)) u32 sm[1024];
    P_OFF for (int j = s; j < 1024; j += 32) sm[j] = (u32)(t + j);
    asm volatile("bar.warp.sync 0xffffffff;");
    u32 a[8];
    P_ALL for (int i = 0; i < 8; i++) a[i] = 0;
    P_OFF for (int k = 0; k < n; k++) P_ALL for (int i = 0; i < 8; i++) a[i] ^= sm[((((k & 3) * 8 + i) * 32) + ((s + k) & 31)) & 1023];
    u32 r = 0;
    P_ALL for (int i = 0; i < 8; i++) r ^= a[i];
    out[t] = r;
}
