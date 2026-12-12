/* Float tensor-core probe kernels: mma.sync on binary16 inputs (m16n8k16) and on TF32 inputs
   (m16n8k8), both into binary32 sums. Not part of the law artifact: the probe asks what these
   instructions compute, against sums made on the host in candidate orders (m3_probe.c, fmma).
   A warp is one case. The host lays the registers out thread by thread, so a kernel only loads
   them, runs one instruction and stores the four sums of each thread.
   pf_f16, pf_tf32            one instruction a warp
   pf_t_s8, pf_t_f16, pf_t_tf32   nrep instructions a warp on registers alone (rate)
   Compiled for sm_80, PTX 7.0. */
typedef unsigned int u32;
typedef unsigned long long u64p;
#define KERNEL extern "C" __attribute__((global)) void
#define DEV static inline __attribute__((device, always_inline))
#define P_OFF _Pragma("clang loop unroll(disable)")
DEV int tid() { return (int)(__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x()); }
#define MMA_F(NAME, INS) \
DEV void NAME(float *d, const u32 *a, const u32 *b, const float *c) { \
    float d0, d1, d2, d3; \
    asm("mma.sync.aligned." INS " %{%0,%1,%2,%3%}, %{%4,%5,%6,%7%}, %{%8,%9%}, %{%10,%11,%12,%13%};" \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])); \
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3; \
}
MMA_F(mma_f16, "m16n8k16.row.col.f32.f16.f16.f32")
MMA_F(mma_tf32, "m16n8k8.row.col.f32.tf32.tf32.f32")
DEV void mma_s8(int *d, const u32 *a, const u32 *b, const int *c) {
    int d0, d1, d2, d3;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 %{%0,%1,%2,%3%}, %{%4,%5,%6,%7%}, %{%8,%9%}, %{%10,%11,%12,%13%};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
}

KERNEL pf_nop(float *out) { (void)out; }

/* a: 4 words a thread; b: 2 words a thread; c, d: 4 floats a thread */
#define PF_ONE(NAME, MMA) \
KERNEL NAME(const u32 *a, const u32 *b, const float *c, float *d, int nwarps) { \
    int t = tid(); \
    if ((t >> 5) >= nwarps) return; \
    float o[4]; \
    MMA(o, a + 4 * (u64p)t, b + 2 * (u64p)t, c + 4 * (u64p)t); \
    for (int i = 0; i < 4; i++) d[4 * (u64p)t + i] = o[i]; \
}
PF_ONE(pf_f16, mma_f16) PF_ONE(pf_tf32, mma_tf32)

/* Rate: the sums of an instruction feed the next one, so a warp runs them one after another. The
   inputs come from memory (4 + 2 words a thread, the same for every warp) and stay in registers. */
#define PF_RATE(NAME, MMA, T) \
KERNEL NAME(const u32 *a, const u32 *b, T *out, int nrep) { \
    int t = tid(), s = t & 31; \
    u32 ra[4], rb[2]; \
    T d[4] = {0, 0, 0, 0}; \
    for (int i = 0; i < 4; i++) ra[i] = a[4 * s + i]; \
    for (int i = 0; i < 2; i++) rb[i] = b[2 * s + i]; \
    P_OFF for (int r = 0; r < nrep; r++) MMA(d, ra, rb, d); \
    if (t < 4096) out[t] = d[0] + d[1] + d[2] + d[3]; \
}
PF_RATE(pf_t_s8, mma_s8, int) PF_RATE(pf_t_f16, mma_f16, float) PF_RATE(pf_t_tf32, mma_tf32, float)
