/* M3 probe kernels: two reduction orders for a product against IQ4_XS and F32 weights, to time on
   a card before the law fixes one. Not part of the law artifact (ptx/df_kern.ptx).
   chain:  one thread per output row, a left fold over k (the M1 and M2 order).
   stripe: one warp per output row. Lane s folds the elements k = s mod 32 in ascending order with
           fma from +0; the 32 partial sums combine in a fixed tree: s with s+16, then +8, +4, +2, +1. */
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned int u32;
#define FMA __builtin_fmaf
#define KERNEL extern "C" __attribute__((global)) void
#define DEV static inline __attribute__((device, always_inline))
DEV int tid() { return (int)(__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x()); }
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
DEV int kv(u32 code) {
    const unsigned long long lo = 0xF6EADDCFBFAD9881ull, hi = 0x7159453526190D01ull;
    return (int)(i8)(u8)((code < 8 ? lo >> (8 * code) : hi >> (8 * (code - 8))) & 255);
}
DEV int iq4xs_ls(const u8 *blk, int ib) {
    u32 sh = rd16(blk + 2);
    const u8 *sl = blk + 4;
    return (int)(((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
}
DEV float tree32(float v) {     /* every lane ends with the same sum; lane 0 writes it */
    v = v + __nvvm_shfl_sync_bfly_f32(0xffffffffu, v, 16, 31);
    v = v + __nvvm_shfl_sync_bfly_f32(0xffffffffu, v, 8, 31);
    v = v + __nvvm_shfl_sync_bfly_f32(0xffffffffu, v, 4, 31);
    v = v + __nvvm_shfl_sync_bfly_f32(0xffffffffu, v, 2, 31);
    v = v + __nvvm_shfl_sync_bfly_f32(0xffffffffu, v, 1, 31);
    return v;
}

KERNEL p_iq4xs_chain(const u8 *w, const float *x, float *y, int nb, int n_out) {
    int r = tid();
    if (r >= n_out) return;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const u8 *blk = w + ((unsigned long)r * (unsigned long)nb + (unsigned long)b) * 136;
        const u8 *qs = blk + 8;
        const float *xb = x + 256 * b;
        float dw = half_to_f32(rd16(blk));
        for (int ib = 0; ib < 8; ib++) {
            float dl = dw * (float)iq4xs_ls(blk, ib);
            for (int j = 0; j < 16; j++) acc = FMA(dl * (float)kv(qs[16 * ib + j] & 15), xb[32 * ib + j], acc);
            for (int j = 0; j < 16; j++) acc = FMA(dl * (float)kv(qs[16 * ib + j] >> 4), xb[32 * ib + 16 + j], acc);
        }
    }
    y[r] = acc;
}

/* Launch with a block size that is a multiple of 32. */
KERNEL p_iq4xs_stripe(const u8 *w, const float *x, float *y, int nb, int n_out) {
    int t = tid(), r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const u8 *blk = w + ((unsigned long)r * (unsigned long)nb + (unsigned long)b) * 136;
        const u8 *qs = blk + 8;
        const float *xb = x + 256 * b;
        float dw = half_to_f32(rd16(blk));
        for (int ib = 0; ib < 8; ib++) {
            u32 byte = qs[16 * ib + (s & 15)];
            float dl = dw * (float)iq4xs_ls(blk, ib);
            acc = FMA(dl * (float)kv(s < 16 ? byte & 15 : byte >> 4), xb[32 * ib + s], acc);
        }
    }
    acc = tree32(acc);
    if (s == 0) y[r] = acc;
}

KERNEL p_f32_chain(const float *w, const float *x, float *y, int n_in, int n_out) {
    int r = tid();
    if (r >= n_out) return;
    const float *wr = w + (unsigned long)r * (unsigned long)n_in;
    float acc = 0.0f;
    for (int k = 0; k < n_in; k++) acc = FMA(wr[k], x[k], acc);
    y[r] = acc;
}

KERNEL p_f32_stripe(const float *w, const float *x, float *y, int n_in, int n_out) {
    int t = tid(), r = t >> 5, s = t & 31;
    if (r >= n_out) return;
    const float *wr = w + (unsigned long)r * (unsigned long)n_in;
    float acc = 0.0f;
    for (int k = s; k < n_in; k += 32) acc = FMA(wr[k], x[k], acc);
    acc = tree32(acc);
    if (s == 0) y[r] = acc;
}

/* Launch cost probe. p_nop does nothing: queued, or as the nodes of a graph, it times a launch.
   p_barrier keeps G blocks on the card through n stages and makes them pass each stage boundary
   together: thread 0 of a block counts its block in, then waits until all G have counted. One
   launch then carries n dependent stages. A wait that never ends is cut off and flagged. */
KERNEL p_nop(int *flag) { (void)flag; }

KERNEL p_barrier(int *ctr, float *x, int n, int G, int work) {
    int t = (int)__nvvm_read_ptx_sreg_tid_x(), b = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int i = b * (int)__nvvm_read_ptx_sreg_ntid_x() + t;
    volatile int *c = ctr;          /* c[0] blocks counted in, c[1] cut off, c[16 + b] block b stops */
    for (int s = 0; s < n; s++) {
        float v = x[i];
        for (int k = 0; k < work; k++) v = FMA(v, 0.5f, 1.0f);
        x[i] = v;
        __nvvm_membar_gl();
        __nvvm_bar_sync(0);
        if (t == 0) {
            if (!c[1]) {
                __sync_fetch_and_add(ctr, 1);
                int spins = 0;
                while (c[0] < (s + 1) * G) if (++spins > (1 << 26)) { c[1] = 1; break; }
            }
            c[16 + b] = c[1];       /* one decision per block, read by its threads after the barrier */
            __nvvm_membar_gl();
        }
        __nvvm_bar_sync(0);
        if (c[16 + b]) return;
    }
}

/* Read-rate probe: what a warp's reads of card memory cost, by width and by how many are in
   flight. Warp w reads the 32768 bytes at buf + 32768 w and writes the xor of what it read.
   mode 0: 4 bytes per lane (128 per warp read), one read then its xor, 256 reads
   mode 1: the same, 8 reads then their xors      mode 2: 32 reads then their xors
   mode 3: 16 bytes per lane (512 per warp read), one read then its xor, 64 reads
   mode 4: the same, 8 reads then their xors
   mode 5: 1 byte per lane at a stride of 34 bytes (the Q8_0 block), 960 reads
   mode 6: 1 byte per lane, 32 adjacent bytes per warp read, 1024 reads
   mode 7: 8 bytes per lane (256 per warp read), 128 reads
   mode 8: as mode 0 through a pointer read from card memory (ind[0]), the way the forward kernels
           get theirs: the compiler then emits reads with no state space named */
typedef u32 v4u __attribute__((vector_size(16)));
typedef unsigned long long u64p;
#define P_ALL _Pragma("clang loop unroll(full)")
#define P_OFF _Pragma("clang loop unroll(disable)")
DEV u32 fold4(v4u v) { return v[0] ^ v[1] ^ v[2] ^ v[3]; }
KERNEL p_read(const u8 *buf, u32 *out, int nwarps, int mode, const u64p *ind) {
    int t = tid(), w = t >> 5, s = t & 31;
    if (w >= nwarps) return;
    const u8 *b = buf + (u64p)w * 32768;
    u32 acc = 0;
    if (mode == 0) { P_OFF for (int k = 0; k < 256; k++) acc ^= *(const u32 *)(b + 128 * k + 4 * s); }
    else if (mode == 1) { P_OFF for (int k = 0; k < 256; k += 8) {
        u32 v[8];
        P_ALL for (int i = 0; i < 8; i++) v[i] = *(const u32 *)(b + 128 * (k + i) + 4 * s);
        P_ALL for (int i = 0; i < 8; i++) acc ^= v[i]; } }
    else if (mode == 2) { P_OFF for (int k = 0; k < 256; k += 32) {
        u32 v[32];
        P_ALL for (int i = 0; i < 32; i++) v[i] = *(const u32 *)(b + 128 * (k + i) + 4 * s);
        P_ALL for (int i = 0; i < 32; i++) acc ^= v[i]; } }
    else if (mode == 3) { P_OFF for (int k = 0; k < 64; k++) acc ^= fold4(*(const v4u *)(b + 512 * k + 16 * s)); }
    else if (mode == 4) { P_OFF for (int k = 0; k < 64; k += 8) {
        v4u v[8];
        P_ALL for (int i = 0; i < 8; i++) v[i] = *(const v4u *)(b + 512 * (k + i) + 16 * s);
        P_ALL for (int i = 0; i < 8; i++) acc ^= fold4(v[i]); } }
    else if (mode == 5) { P_OFF for (int k = 0; k < 960; k++) acc ^= b[34 * k + 2 + s]; }
    else if (mode == 6) { P_OFF for (int k = 0; k < 1024; k++) acc ^= b[32 * k + s]; }
    else if (mode == 7) { P_OFF for (int k = 0; k < 128; k++) { u64p v = *(const u64p *)(b + 256 * k + 8 * s); acc ^= (u32)v ^ (u32)(v >> 32); } }
    else if (mode == 8) {
        const u8 *g = (const u8 *)ind[0] + (u64p)w * 32768;
        P_OFF for (int k = 0; k < 256; k++) acc ^= *(const u32 *)(g + 128 * k + 4 * s);
    }
    out[t] = acc;
}

/* Fold probe: what bounds a striped product once its weight bytes arrive in words. Every warp
   folds 256 terms per lane the way lane_dot does (fma from +0, ascending k). The input vector x is
   one 8192-float buffer shared by all warps, as in a product (it stays in the caches); xl holds
   the same values lane-major: lane s finds its terms 4g .. 4g+3 in the four floats at 128 g + 4 s.
   mode 0  fma chain alone, operands in registers
   mode 1  the x reads alone (xor), one per term
   mode 2  one x read and one fma per term, serial
   mode 3  8 x reads, then 8 fma (the form the kernels use today)
   mode 4  one 16-byte read of xl, then 4 fma
   mode 5  two 16-byte reads of xl, then 8 fma
   mode 6  mode 3 with a weight: per 8 terms one word of 8 codes from the warp's own memory
   mode 7  mode 5 with the same weight word
   mode 8  mode 6 with x copied into the block's shared memory first (one copy per block) */
typedef float v4fp __attribute__((vector_size(16)));
#define PF_W(i) ((float)(int)((cw >> (4 * (i))) & 15) - 7.5f)
KERNEL p_fold(const float *x, const float *xl, const u8 *wbuf, u32 *out, int nwarps, int mode) {
    int t = tid(), w = t >> 5, s = t & 31;
    if (w >= nwarps) return;
    const u32 *cwp = (const u32 *)(wbuf + (u64p)w * 4096) + s;
    float acc = 0.0f, c = 0.5f + (float)s, d = 0.25f + 0.03125f * (float)s;
    u32 xa = 0;
    if (mode == 0) { P_OFF for (int k = 0; k < 256; k++) acc = FMA(c, d, acc); }
    else if (mode == 1) { P_OFF for (int k = 0; k < 256; k++) xa ^= __builtin_bit_cast(u32, x[32 * k + s]); }
    else if (mode == 2) { P_OFF for (int k = 0; k < 256; k++) acc = FMA(c, x[32 * k + s], acc); }
    else if (mode == 3) { P_OFF for (int k = 0; k < 256; k += 8) {
        float v[8];
        P_ALL for (int i = 0; i < 8; i++) v[i] = x[32 * (k + i) + s];
        P_ALL for (int i = 0; i < 8; i++) acc = FMA(c, v[i], acc); } }
    else if (mode == 4) { P_OFF for (int g = 0; g < 64; g++) {
        v4fp v = *(const v4fp *)(xl + 128 * g + 4 * s);
        P_ALL for (int i = 0; i < 4; i++) acc = FMA(c, v[i], acc); } }
    else if (mode == 5) { P_OFF for (int g = 0; g < 64; g += 2) {
        v4fp v0 = *(const v4fp *)(xl + 128 * g + 4 * s), v1 = *(const v4fp *)(xl + 128 * (g + 1) + 4 * s);
        P_ALL for (int i = 0; i < 4; i++) acc = FMA(c, v0[i], acc);
        P_ALL for (int i = 0; i < 4; i++) acc = FMA(c, v1[i], acc); } }
    else if (mode == 6) { P_OFF for (int k = 0; k < 256; k += 8) {
        u32 cw = cwp[4 * k];
        float v[8];
        P_ALL for (int i = 0; i < 8; i++) v[i] = x[32 * (k + i) + s];
        P_ALL for (int i = 0; i < 8; i++) acc = FMA(PF_W(i), v[i], acc); } }
    else if (mode == 8) {                 /* mode 6 with x copied into the block's shared memory first */
        static __attribute__((shared)) float sx[8192];
        int bt = (int)__nvvm_read_ptx_sreg_tid_x(), bn = (int)__nvvm_read_ptx_sreg_ntid_x();
        P_OFF for (int i = bt; i < 8192; i += bn) sx[i] = x[i];
        __nvvm_bar_sync(0);
        P_OFF for (int k = 0; k < 256; k += 8) {
            u32 cw = cwp[4 * k];
            float v[8];
            P_ALL for (int i = 0; i < 8; i++) v[i] = sx[32 * (k + i) + s];
            P_ALL for (int i = 0; i < 8; i++) acc = FMA(PF_W(i), v[i], acc); } }
    else { P_OFF for (int g = 0; g < 64; g += 2) {
        u32 cw = cwp[16 * g];
        v4fp v0 = *(const v4fp *)(xl + 128 * g + 4 * s), v1 = *(const v4fp *)(xl + 128 * (g + 1) + 4 * s);
        P_ALL for (int i = 0; i < 4; i++) acc = FMA(PF_W(i), v0[i], acc);
        P_ALL for (int i = 0; i < 4; i++) acc = FMA(PF_W(4 + i), v1[i], acc); } }
    out[t] = mode == 1 ? xa : __builtin_bit_cast(u32, acc);
}
