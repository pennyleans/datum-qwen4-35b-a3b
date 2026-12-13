/* Tile probe for the prefill product kernel (3090 Ti): what a term-tile (16,384 products of signed
   bytes, then the float step of L-5 in the stripe order of L-4) costs when a block of 8 warps holds
   its weight tile in shared memory, against reading the weights a term at a time. Not part of the
   law artifact; the sums are not checked against anything.
   A block takes PT_I weight rows of 2048 bytes (64 terms a row) and one binary32 scale a term and row.
   staged = 1: the 256 threads copy the tile to shared memory in the order the tensor-core
   instruction holds it (word for half h, register reg of lane l at [term][h][reg][l]), every read
   before the first store, then all meet at one barrier. staged = 0: a term's words are read from
   the card's memory when the term comes (PT_I 16 only).
   split = 1: warp wp takes its own PT_C columns (the block PT_C * 8) and all 32 stripes, in the order
   of the tree. split = 8: the 8 warps take the same PT_C columns and 4 stripes each (those with the
   warp's low three bits); the three last levels of the tree are left out.
   Input codes: per group of 32 columns, 64 terms of 32 x 32 bytes; a scale a term and column.
   Both terms of a stripe are read before either is used.
   pack = 1: a lane's code words of a term lie side by side (32 bytes a lane for 32 columns: the same
   bytes in another order), and so do its column scales; it reads them 16 bytes at a time.
   solo = 1 (not staged): every warp has a tile of its own (tile (8 block + warp) mod ntile) and the
   first 32 columns, as an expert's tile has one reader; solo = 2: the same, and the runs are read in
   the file's order instead of the tree's (the sums are then other sums: the time is what is asked);
   solo = 3: tree order, and the warp copies the 8 runs of a part (the runs with the same place in
   their 256) to its own shared memory with cp.async, two parts in a ring: the next part is on its
   way while the current one is multiplied, and no register holds a weight before its use.
   Compiled for sm_80, PTX 7.0, with -DPT_I=16 or 32; -DPT_W=16 gives blocks of 16 warps, each with
   half the columns (PT_I 16 only). */
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64p;
#define KERNEL extern "C" __attribute__((global)) void
#define DEV static inline __attribute__((device, always_inline))
#define P_ALL _Pragma("clang loop unroll(full)")
#define P_OFF _Pragma("clang loop unroll(disable)")
#ifndef PT_I
#define PT_I 16
#endif
#ifndef PT_W
#define PT_W 8                      /* warps a block */
#endif
#define PT_T (32 * PT_W)
#define PT_H (PT_I / 16)            /* halves of 16 rows */
#define PT_O (32 / PT_H / PT_W)     /* groups of 8 columns a warp takes */
#define PT_C (8 * PT_O)
#define PT_V (4 * PT_H * PT_O)      /* sums a thread holds: 16 */
#define NT 64
DEV void mma(int *d, const u32 *a, const u32 *b) {
    int d0, d1, d2, d3;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 %{%0,%1,%2,%3%}, %{%4,%5,%6,%7%}, %{%8,%9%}, %{%10,%11,%12,%13%};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0), "r"(0), "r"(0), "r"(0));
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
}
/* 16 bytes in one read (the compiler splits a vector read into four) */
DEV void ld4u(u32 *d, const void *p) {
    u32 d0, d1, d2, d3;
    asm("ld.global.v4.u32 %{%0,%1,%2,%3%}, [%4];" : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "l"(p));
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
}
DEV void ld4f(float *d, const void *p) {
    float d0, d1, d2, d3;
    asm("ld.global.v4.f32 %{%0,%1,%2,%3%}, [%4];" : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "l"(p));
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
}
/* Asynchronous copies from the card's memory to shared memory (PTX 7.0, sm_80): 16 bytes, 4 bytes;
   a group closes with cp_commit, cp_wait1 returns when all groups but the last one have landed. */
DEV u32 sh_addr(const void *p) { u64p a; asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p)); return (u32)a; }
DEV void cp16(u32 dst, const void *src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(dst), "l"(src)); }
DEV void cp4(u32 dst, const void *src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(dst), "l"(src)); }
DEV void cp_commit(void) { asm volatile("cp.async.commit_group;"); }
DEV void cp_wait1(void) { asm volatile("cp.async.wait_group 1;"); }
DEV void cp_wait0(void) { asm volatile("cp.async.wait_group 0;"); }
/* Part r of the tile into stage `to`: lane l copies half l >> 4 of row l & 15 of the runs r + 8 a
   (to [a][half][row], 16 bytes each: a register of the tensor-core instruction is one word of it,
   32 lanes on 32 banks), and the scales of rows l & 15 (a < 4) or (a >= 4) of those runs. */
#define RING_B (8 * 512 + 8 * 64)   /* bytes a stage */
DEV void ring_load(u32 to, const u8 *w0, const float *ws0, int r, int s) {
    P_ALL for (int a = 0; a < 8; a++) cp16(to + 512 * a + 256 * (s >> 4) + 16 * (s & 15), w0 + (u64p)(s & 15) * 2048 + 32 * (r + 8 * a) + 16 * (s >> 4));
    P_ALL for (int a = 0; a < 4; a++) { const int aa = a + 4 * (s >> 4); cp4(to + 4096 + 64 * aa + 4 * (s & 15), ws0 + (s & 15) * NT + r + 8 * aa); }
    cp_commit();
}
DEV float fma1(float a, float b, float c) { return __builtin_fmaf(a, b, c); }

/* The block's shared memory, sized by the launch (PT_I 32 needs 72 KiB: above 48 KiB a kernel must ask
   for it at the launch, with the function's limit raised first). */
extern __attribute__((shared)) u32 pt_sm[];

KERNEL pt_nop(const u8 *w) { (void)w; }

KERNEL pt_tile(const u8 *w, const float *ws, const u8 *z, const float *zf, float *out, int ntile, int nblkcol, int split, int staged, int pack, int solo) {
    u32 *sa = pt_sm;                                    /* NT * PT_H * 4 * 32 words, then NT * PT_I scales */
    float *sw = (float *)(pt_sm + NT * PT_H * 4 * 32);
    const int blk = (int)__nvvm_read_ptx_sreg_ctaid_x(), t = (int)__nvvm_read_ptx_sreg_tid_x(), wp = t >> 5, s = t & 31, g = s >> 2, c = s & 3;
    const int it = solo ? (blk * PT_W + wp) % ntile : blk / nblkcol, cb = solo ? 0 : blk % nblkcol;
    if (it >= ntile) return;
    int vi = 0, part = 0;
    const u8 *w0 = w + (u64p)it * PT_I * 2048;
    const float *ws0 = ws + (u64p)it * PT_I * NT;
    static const int nextr[8] = {4, 5, 6, 7, 2, 3, 1, 0};      /* the part after part r in the tree's order */
    const u32 *rw = pt_sm + 2 * (RING_B / 4) * wp;
    u32 ring = 0;
    if (solo == 3) { ring = sh_addr(pt_sm) + 2 * RING_B * wp; ring_load(ring, w0, ws0, 0, s); }
    if (staged) {
        P_OFF for (int i0 = 0; i0 < PT_I * 512 / PT_T; i0 += 16) {
            u32 v[16];
            P_ALL for (int i = 0; i < 16; i++) v[i] = ((const u32 *)w0)[t + PT_T * (i0 + i)];
            P_ALL for (int i = 0; i < 16; i++) {
                const int q = t + PT_T * (i0 + i), r = q >> 9, k = (q & 511) >> 3, cw = q & 7;
                sa[(((k * PT_H + (r >> 4)) * 4) + ((r >> 3) & 1) + 2 * (cw >> 2)) * 32 + (r & 7) * 4 + (cw & 3)] = v[i];
            }
        }
        float f[PT_I * 64 / PT_T];
        P_ALL for (int i = 0; i < PT_I * 64 / PT_T; i++) f[i] = ws0[t + PT_T * i];
        P_ALL for (int i = 0; i < PT_I * 64 / PT_T; i++) { const int q = t + PT_T * i; sw[(q & 63) * PT_I + (q >> 6)] = f[i]; }
        __nvvm_barrier_sync(0);
    }
    const int col0 = solo ? 0 : (split == 1 ? cb * PT_W + wp : cb) * PT_C;
    const u8 *zc[PT_O]; const float *zs[PT_O];
    P_ALL for (int o = 0; o < PT_O; o++) {
        const int col = col0 + 8 * o;
        zc[o] = z + (u64p)(col >> 5) * (NT * 1024) + (u64p)((col & 31) + g) * 32 + 4 * c;
        zs[o] = zf + (u64p)(col >> 5) * (NT * 32) + (col & 31) + 2 * c;
    }
    /* packed: the lane's words of its PT_O column groups, 8 bytes a group; its scales, 2 a group */
    const u8 *zp = z + (u64p)(col0 >> 5) * (NT * 1024) + 32 * s + (col0 & 31);
    const float *zq = zf + (u64p)(col0 >> 5) * (NT * 32) + 8 * c + ((col0 & 31) >> 2);
    const int one = split != 1;         /* the warp's three low stripe bits are fixed */
    float l1[PT_V], l2[PT_V], l4[PT_V], l8[PT_V], l16[PT_V];
    P_OFF for (int i1 = one ? (wp & 1) : 0; i1 < (one ? (wp & 1) + 1 : 2); i1++) {
     P_OFF for (int i2 = one ? (wp & 2) : 0; i2 < (one ? (wp & 2) + 1 : 4); i2 += 2) {
      P_OFF for (int i4 = one ? (wp & 4) : 0; i4 < (one ? (wp & 4) + 1 : 8); i4 += 4) {
       const u32 *cur = rw + (part & 1) * (RING_B / 4);
       if (solo == 3) {
           if (part < 7) ring_load(ring + ((part + 1) & 1) * RING_B, w0, ws0, nextr[i1 + i2 + i4], s);
           if (part < 7) cp_wait1(); else cp_wait0();
           __nvvm_bar_warp_sync(0xffffffffu);
       }
       part++;
       P_OFF for (int i8 = 0; i8 < 16; i8 += 8) {
        P_OFF for (int i16 = 0; i16 < 32; i16 += 16) {
            const int st = i1 + i2 + i4 + i8 + i16;
            float p[PT_V];
            u32 A[2][PT_H][4], B[2][PT_O][2];
            float dw[2][PT_H][2], fx[2][PT_O][2];
            P_ALL for (int u = 0; u < 2; u++) {
                const int k = st + 32 * u, kw = solo == 2 ? vi + u : k;
                P_ALL for (int h = 0; h < PT_H; h++) {
                    if (solo == 3) {
                        const int a = (i8 + i16 + 32 * u) >> 3;
                        P_ALL for (int r = 0; r < 4; r++) A[u][h][r] = cur[128 * a + 64 * (r >> 1) + 32 * (r & 1) + s];
                        dw[u][h][0] = ((const float *)cur)[1024 + 16 * a + g]; dw[u][h][1] = ((const float *)cur)[1024 + 16 * a + g + 8];
                    } else if (staged) {
                        P_ALL for (int r = 0; r < 4; r++) A[u][h][r] = sa[((k * PT_H + h) * 4 + r) * 32 + s];
                        dw[u][h][0] = sw[k * PT_I + 16 * h + g]; dw[u][h][1] = sw[k * PT_I + 16 * h + g + 8];
                    } else {
                        P_ALL for (int r = 0; r < 4; r++) A[u][h][r] = *(const u32 *)(w0 + (u64p)(16 * h + g + 8 * (r & 1)) * 2048 + 32 * kw + 4 * c + 16 * (r >> 1));
                        dw[u][h][0] = ws0[(16 * h + g) * NT + kw]; dw[u][h][1] = ws0[(16 * h + g + 8) * NT + kw];
                    }
                }
                if (pack) P_ALL for (int o = 0; o < PT_O; o += 2) {
                    u32 x[4]; float xf[4];
                    ld4u(x, zp + (u64p)k * 1024 + 8 * o); ld4f(xf, zq + (u64p)k * 32 + 2 * o);
                    B[u][o][0] = x[0]; B[u][o][1] = x[1]; B[u][o + 1][0] = x[2]; B[u][o + 1][1] = x[3];
                    fx[u][o][0] = xf[0]; fx[u][o][1] = xf[1]; fx[u][o + 1][0] = xf[2]; fx[u][o + 1][1] = xf[3];
                } else P_ALL for (int o = 0; o < PT_O; o++) {
                    const u8 *x = zc[o] + (u64p)k * 1024;
                    B[u][o][0] = *(const u32 *)x; B[u][o][1] = *(const u32 *)(x + 16);
                    const float *xf = zs[o] + (u64p)k * 32;
                    fx[u][o][0] = xf[0]; fx[u][o][1] = xf[1];
                }
            }
            vi += 2;
            P_ALL for (int i = 0; i < PT_V; i++) p[i] = 0.0f;
            P_ALL for (int u = 0; u < 2; u++) P_ALL for (int h = 0; h < PT_H; h++) P_ALL for (int o = 0; o < PT_O; o++) {
                int d[4];
                mma(d, A[u][h], B[u][o]);
                P_ALL for (int r = 0; r < 2; r++) P_ALL for (int cc = 0; cc < 2; cc++) {
                    const int i = 4 * (PT_O * h + o) + 2 * r + cc;
                    p[i] = fma1((float)d[2 * r + cc], dw[u][h][r] * fx[u][o][cc], p[i]);
                }
            }
            P_ALL for (int i = 0; i < PT_V; i++) l16[i] = i16 ? l16[i] + p[i] : p[i];
        }
        P_ALL for (int i = 0; i < PT_V; i++) l8[i] = i8 ? l8[i] + l16[i] : l16[i];
       }
       P_ALL for (int i = 0; i < PT_V; i++) l4[i] = i4 && !one ? l4[i] + l8[i] : l8[i];
      }
      P_ALL for (int i = 0; i < PT_V; i++) l2[i] = i2 && !one ? l2[i] + l4[i] : l4[i];
     }
     P_ALL for (int i = 0; i < PT_V; i++) l1[i] = i1 && !one ? l1[i] + l2[i] : l2[i];
    }
    float *o = out + ((u64p)blk * PT_T + t) * PT_V;
    P_ALL for (int i = 0; i < PT_V; i++) o[i] = l1[i];
}
