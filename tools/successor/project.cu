/* Isolated decode microbenchmark. The GT2 control calls the runtime lane implementation. */
#include "df_fwd.cu"

DEV float table_lane(const u8 *row, const u8 *x, int width, const u32 *book, int lane) {
    float acc = 0;
    for (int k = lane; k < width/32; k += 32) {
        const u8 *blk = row + 92*(k>>3);
        const int j = k & 7;
        const u8 *low = blk + 12 + 8*j;
        const unsigned high = *(const unsigned short *)(blk+76+2*j);
        const u32 lo = ld32(low), hi = ld32(low+4);
        const v4u a = ld16(x+32*k), b = ld16(x+32*k+16);
        int sa = 0, sb = 0;
        UNROLL_ALL for (int u=0; u<4; ++u) {
            const int i = ((lo>>(8*u))&255) | (((high>>(2*u))&3)<<8);
            const int z = ((hi>>(8*u))&255) | (((high>>(8+2*u))&3)<<8);
            sa = dp4(book[i],a[u],sa);
            sb = dp4(book[z],b[u],sb);
        }
        const float scale = W_HALF(ld32(blk) & 65535) * ((const float *)(x+width))[k];
        acc = FMA((float)((int)(i8)blk[4+j]*(sa+sb)),scale,acc);
    }
    return acc;
}

KERNEL probe9(const u8 *w, const u8 *x, float *out, int width, const u32 *book) {
    (void)book;
    gt_tab_fill();
    const int r=tid()>>5, s=tid()&31;
    const float y=wsum(lane_int(1002,w+r*(width/256)*116,0,0,x,width,s,1),s);
    if (!s) out[r]=y;
}
KERNEL probe10(const u8 *w, const u8 *x, float *out, int width, const u32 *book) {
    const int r=tid()>>5, s=tid()&31;
    const float y=wsum(table_lane(w+r*(width/256)*92,x,width,book,s),s);
    if (!s) out[r]=y;
}
KERNEL probe10s(const u8 *w, const u8 *x, float *out, int width, const u32 *book) {
    static __attribute__((shared)) u32 table[1024] __attribute__((aligned(16)));
    int n = (int)__nvvm_read_ptx_sreg_ntid_x();
    for (int i=(int)__nvvm_read_ptx_sreg_tid_x(); i<256; i+=n)
        ((v4u *)table)[i]=ld16((const u8 *)book+16*i);
    __nvvm_barrier_sync(0);
    const int r=tid()>>5, s=tid()&31;
    const float y=wsum(table_lane(w+r*(width/256)*92,x,width,table,s),s);
    if (!s) out[r]=y;
}
