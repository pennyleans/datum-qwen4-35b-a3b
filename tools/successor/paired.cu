/* Isolated paired expert projections. No changes to production kernels. */
#define DF_SM80
#include "df_fwd.cu"

DEV void load_pair(const u8 *row,int k,int c,const u32 *table,u32 *a,u32 *b) {
    const u8 *p=row+84*(k>>3);
    const int j=k&7;
    const u32 low=*(const unsigned short *)(p+12+j*8+c*2);
    const u32 high=(p[76+j]>>(2*c))&3;
    *a=table[(low&255)|((high&1)<<8)];
    *b=table[(low>>8)|((high&2)<<7)];
}
#include "table_tile.h"

DEV const u32 *cache_table(const u32 *book) {
    static __attribute__((shared)) u32 buf[512] __attribute__((aligned(16)));
    int n=(int)__nvvm_read_ptx_sreg_ntid_x();
    for (int i=(int)__nvvm_read_ptx_sreg_tid_x(); i<128; i+=n)
        ((v4u *)buf)[i]=ld16((const u8 *)book+16*i);
    __nvvm_barrier_sync(0);
    return buf;
}

template<int Width=2048>
DEV float compact_dot(const u8 *row,const u8 *x,const u32 *table,int s) {
    float acc=0;
    UNROLL_ALL for (int k=s;k<Width/32;k+=32) {
        const u8 *blk=row+84*(k>>3);
        const int j=k&7;
        const u8 *p=blk+12+j*8;
        const u32 lo=ld32(p),hi=ld32(p+4);
        const u32 flags=blk[76+j];
        const v4u a=ld16(x+32*k),b=ld16(x+32*k+16);
        int sa=0,sb=0;
        UNROLL_ALL for (int i=0;i<4;i++) {
            sa=dp4(table[((lo>>(8*i))&255)|(((flags>>i)&1)<<8)],a[i],sa);
            sb=dp4(table[((hi>>(8*i))&255)|(((flags>>(4+i))&1)<<8)],b[i],sb);
        }
        const float scale=W_HALF(ld32(blk)&65535)*((const float *)(x+Width))[k];
        acc=FMA((float)((int)(i8)blk[4+j]*(sa+sb)),scale,acc);
    }
    return acc;
}

template<int T,int Prefill>
DEV void bench(const u8 *w,const u8 *x,float *out,const u32 *book,int rows) {
    const int s=tid()&31,warp=tid()>>5;
    const int rb=(T==0?84:T==1001?64:116)*8;
    const u32 *table=T==0?cache_table(book):book;
    if (T && Prefill) sp_tab_fill();
    if (T && !Prefill) gt_tab_fill();
    if (Prefill) {
        const int m0=0;
        df_job j={};
        j.w=(dptr)w;
        j.w2=(dptr)(w+rb*rows/2);
        j.rb=rb;
        j.n_in=2048;
        float v[DF_MV];
        if (T) gt_expert_tile(&j,8*warp,x,0,8,m0,s,T,v);
        else compact_tile(&j,8*warp,x,0,8,m0,s,table,v);
        UNROLL_ALL for (int i=0;i<DF_MV;i++) {
            int r=8*warp+(s>>2)+((i>>1)&1)*(rows/2);
            out[32*r+M_POS(i)]=v[i];
        }
    } else {
        const int r=warp%rows, pos=warp/rows;
        const u8 *row=w+rb*r,*q=x+pos*2560;
        float v=T?lane_int(T,row,0,0,q,2048,s,1):compact_dot(row,q,table,s);
        v=wsum(v,s);
        if (!s) out[pos*rows+r]=v;
    }
}

#define LAUNCH(name,T,P) KERNEL_M name(const u8 *w,const u8 *x,float *out,const u32 *book,int rows) { bench<T,P>(w,x,out,book,rows); }
LAUNCH(prefill3,1001,1)
LAUNCH(prefill9,1002,1)
LAUNCH(prefill_table,0,1)
LAUNCH(decode3,1001,0)
LAUNCH(decode9,1002,0)
LAUNCH(decode_table,0,0)
