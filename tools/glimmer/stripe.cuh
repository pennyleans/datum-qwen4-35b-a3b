#pragma once
#include "attention.cuh"
// Transpose 8 consecutive positions into independent recurrence lanes.
__global__ void stripe_pack(const Block4* src,u32 *dst,int n,int pad){
    int p=blockIdx.x*256+threadIdx.x,g=blockIdx.y;
    if(p>=n)return;
    auto& z=src[16*p+8+g];
    dst+=5*g*pad;
    dst[p]=__half_as_ushort(z.s)|(unsigned(__half_as_ushort(z.o))<<16);
    #pragma unroll
    for(int j=0;j<4;j++){
        u32 v=0;
        #pragma unroll
        for(int k=0;k<4;k++)v|=u32(z.bytes[j*4+k])<<(k*8);
        dst[pad+(p/8)*32+8*j+p%8]=v;
    }
}
template<int H,int C> __global__ void stripe_v(float* __restrict__ out,const float* __restrict__ scores,
 const u32* __restrict__ packed,int start,int stride,int pad){
    int w=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int row=w/(D/(4*C))*H;
    int stripe=threadIdx.x%8,col=(w%(D/(4*C))*4+threadIdx.x/8%4)*C;
    int g=row%32/16*4+col/32,last=start+row/32;
    const u32 *m=packed+5*g*pad;
    float acc[H][C]={};
    #pragma unroll 4
    for(int j=stripe;j<=last;j+=8){
        u32 meta=m[j],word=m[pad+j/8*32+col%32/8*8+stripe];
        float s=__half2float(__ushort_as_half(meta)),o=__half2float(__ushort_as_half(meta>>16));
        float a[H];
        #pragma unroll
        for(int h=0;h<H;h++)a[h]=scores[(row+h)*stride+j];
        word>>=(col%8)*4;
        #pragma unroll
        for(int k=0;k<C;k++){
            float v=(float((word>>(4*k))&15)+o)*s;
            #pragma unroll
            for(int h=0;h<H;h++)acc[h][k]=fmaf(v,a[h],acc[h][k]);
        }
    }
    #pragma unroll
    for(int h=0;h<H;h++){
        #pragma unroll
        for(int k=0;k<C;k++){
            float x=acc[h][k];
            #pragma unroll
            for(int d=4;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d,8);
            if(!stripe)out[(row+h)*D+col+k]=x;
        }
    }
}

inline void striped_values(float *out,const float *scores,const u32 *packed,int start,int stride,int rows,int pad) {
    if(rows>=768)
        stripe_v<8,4><<<rows/4,128>>>(out,scores,packed,start,stride,pad);
    else
        stripe_v<4,2><<<rows,128>>>(out,scores,packed,start,stride,pad);
}
