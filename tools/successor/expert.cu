/* Complete routed expert, 32 real inputs. Decode and MMA share only the activation code. */
#include "paired.cu"

KERNEL_M project_codes(const float *x,float *tmp,u8 *q,int n) {
    const int pos=tid()/(n/2);
    fwht64_body(tid()%(n/2),x+pos*n,tmp+pos*n,n,q+pos*(n+n/4));
}

KERNEL_M project_pack(const u8 *q,u8 *packed,int n) {
    const int c=tid()&31, k=tid()>>5;
    if(k>=n/64) return;
    const u8 *src=q+c*(n+n/4);
    u8 *dst=packed+(n==512?2560:2304)*k;
    UNROLL_ALL for(int j=0;j<4;j++) {
        const u32 *a=(const u32 *)(src+32*k)+2*j;
        const u32 *b=a+n/8;
        ((v4u *)dst)[4*c+j]=(v4u){a[0],a[1],b[0],b[1]};
    }
    const float *d=(const float *)(src+n);
    float *scale=(float *)(dst+2048)+2*(c&~1)+(c&1);
    scale[0]=d[k];
    scale[2]=d[k+n/64];
}

KERNEL_M mid_one(const u8 *w,const u8 *q,float *mid,const u32 *book) {
    const int s=tid()&31,warp=tid()>>5, pos=warp/512;
    const u32 *table=cache_table(book);
    const u8 *row=w+(warp%512)*672,*x=q+pos*2560;
    const float g=wsum(compact_dot(row,x,table,s),s);
    const float u=wsum(compact_dot(row+512*672,x,table,s),s);
    if(!s) mid[warp]=silu1(g)*u;
}
KERNEL_M mid_batch(const u8 *w,const u8 *packed,float *mid,const u32 *book) {
    const int s=tid()&31,warp=tid()>>5,m0=0;
    const u32 *table=cache_table(book);
    df_job j={};
    j.w=(dptr)w;
    j.w2=(dptr)(w+512*672);
    j.rb=672;
    j.n_in=2048;
    float v[DF_MV];
    compact_tile(&j,8*warp,packed,0,8,m0,s,table,v);
    UNROLL_ALL for(int k=0;k<DF_MV;k+=4) {
        UNROLL_ALL for(int i=0;i<2;i++) {
            mid[M_POS(k+i)*512+8*warp+(s>>2)]=silu1(v[k+i])*v[k+2+i];
        }
    }
}

KERNEL_M down_one(const u8 *w,const u8 *q,float *out,const u32 *book) {
    const int s=tid()&31,warp=tid()>>5, pos=warp/2048;
    const u32 *table=cache_table(book);
    float v=wsum(compact_dot<512>(w+(warp%2048)*168,q+pos*640,table,s),s);
    if(!s) out[warp]=v;
}
KERNEL_M down_batch(const u8 *w,const u8 *packed,float *out,const u32 *book) {
    const int s=tid()&31,warp=tid()>>5,m0=0;
    const u32 *table=cache_table(book);
    const u8 *row[2];
    float dw[2][2];
    u32 ls[2][2][2];
    UNROLL_ALL for(int r=0;r<2;r++) {
        row[r]=w+(warp*16+(s>>2)+8*r)*168;
        UNROLL_ALL for(int h=0;h<2;h++) {
            const u8 *blk=row[r]+84*h;
            dw[r][h]=W_HALF(ld32(blk)&65535u);
            ls[r][h][0]=ld32(blk+4);
            ls[r][h][1]=ld32(blk+8);
        }
    }
    float v[DF_MV];
    compact_down_tile<4>(row,dw,ls,packed,m0,s,table,v);
    UNROLL_ALL for(int i=0;i<DF_MV;i++) out[M_POS(i)*2048+warp*16+M_ROW(i)]=v[i];
}
