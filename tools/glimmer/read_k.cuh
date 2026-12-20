#pragma once
#include "attention.cuh"

// Eight lanes split the original 32-column dot. Keep four independent
// partials per lane so the first two reduction steps still pair 16, then 8.
template<int Heads> __global__ void read_global_k(const float* __restrict__ q,
        const Block4* __restrict__ keys,float* __restrict__ scores,int start,int stride){
    constexpr int Positions=32;
    __shared__ float query[Heads][D];
    int t=blockIdx.y/(32/Heads),head=(blockIdx.y*Heads)&31;
    int r0=t*32+head;
    int p=blockIdx.x*Positions+threadIdx.x/8,lane=threadIdx.x%8;
    #pragma unroll
    for(int i=threadIdx.x;i<Heads*D;i+=256)
        query[i/D][i%D]=q[r0*D+i];
    __syncthreads();

    // Each group of eight lanes shares the same causal mask.
    unsigned mask=0xffu<<(threadIdx.x&24);
    if(p>start+t)return;
    float z[Heads][4]={};
    #pragma unroll
    for(int k=0;k<4;k++){
        const Block4 &b=keys[p*16+(head/16)*4+k];
        float scale=__half2float(b.s),offset=__half2float(b.o);
        #pragma unroll
        for(int j=0;j<4;j++){
            int col=8*j+lane;
            unsigned code=(b.bytes[col/2]>>((lane&1)*4))&15;
            float x=(float(code)+offset)*scale;
            #pragma unroll
            for(int h=0;h<Heads;h++)
                z[h][j]=fmaf(query[h][32*k+col],x,z[h][j]);
        }
    }
    #pragma unroll
    for(int h=0;h<Heads;h++){
        float sum=(z[h][0]+z[h][2])+(z[h][1]+z[h][3]);
        #pragma unroll
        for(int d=4;d;d>>=1)sum+=__shfl_down_sync(mask,sum,d,8);
        if(!lane)scores[(r0+h)*stride+p]=sum*0x1.6a09e6p-4f;
    }
}

template<int Heads> __global__ void read_ring_k(const float* __restrict__ q,
        const u16* __restrict__ keys,int slots,float* __restrict__ scores,int start,int stride){
    constexpr int Positions=32;
    __shared__ float query[Heads][D];
    int t=blockIdx.y/(32/Heads),head=(blockIdx.y*Heads)&31;
    int r0=t*32+head;
    int p=blockIdx.x*Positions+threadIdx.x/8,lane=threadIdx.x%8;
    #pragma unroll
    for(int i=threadIdx.x;i<Heads*D;i+=256)
        query[i/D][i%D]=q[r0*D+i];
    __syncthreads();

    // Each group of eight lanes shares the same causal mask.
    unsigned mask=0xffu<<(threadIdx.x&24);
    int first=max(0,start+t-WINDOW+1);
    if(p+first>start+t)return;
    int off=((first+p)%slots)*2*K+head/16*D;
    float z[Heads][4]={};
    #pragma unroll
    for(int k=0;k<4;k++){
        #pragma unroll
        for(int j=0;j<4;j++){
            int col=8*j+lane;
            float x=widen(keys[off+32*k+col]);
            #pragma unroll
            for(int h=0;h<Heads;h++)
                z[h][j]=fmaf(query[h][32*k+col],x,z[h][j]);
        }
    }
    #pragma unroll
    for(int h=0;h<Heads;h++){
        float sum=(z[h][0]+z[h][2])+(z[h][1]+z[h][3]);
        #pragma unroll
        for(int d=4;d;d>>=1)sum+=__shfl_down_sync(mask,sum,d,8);
        if(!lane)scores[(r0+h)*stride+p]=sum*0x1.6a09e6p-4f;
    }
}

// During prefill, adjacent lanes finish different heads. The butterfly
// preserves the dot-product reduction tree. Stage the result so each
// warp writes 32 contiguous positions, including at the causal boundary.
__global__ void tiled_global_k(const float* __restrict__ q,const Block4* __restrict__ keys,
                               float* __restrict__ scores,int start,int stride){
    constexpr int Heads=16,Positions=32;
    __shared__ float4 tile[Heads][32];
    __shared__ float packed[Heads][Positions+1];
    int t=blockIdx.y/2,head=(blockIdx.y&1)*Heads;
    int r0=t*32+head;
    int lane=threadIdx.x%8,loc=threadIdx.x/8;
    int base=blockIdx.x*Positions,p=base+loc;
    int n=min(Positions,start+t+1-base);
    #pragma unroll
    for(int idx=threadIdx.x;idx<Heads*32;idx+=256){
        int col=(idx%32/8)*32+idx%8;
        const float *x=q+(r0+idx/32)*D+col;
        tile[idx/32][idx%32]=make_float4(x[0],x[8],x[16],x[24]);
    }
    __syncthreads();
    if(loc<n){
        float4 sum[Heads]={};
        #pragma unroll
        for(int k=0;k<4;k++){
            const auto &b=keys[p*16+(head/16)*4+k];
            float s=__half2float(b.s),o=__half2float(b.o);
            float v[4];
            #pragma unroll
            for(int j=0;j<4;j++)
                v[j]=(float((b.bytes[j*4+lane/2]>>(4*(lane&1)))&15)+o)*s;
            #pragma unroll
            for(int h=0;h<Heads;h++){
                float4 x=tile[h][8*k+lane];
                sum[h].x=fmaf(x.x,v[0],sum[h].x);
                sum[h].y=fmaf(x.y,v[1],sum[h].y);
                sum[h].z=fmaf(x.z,v[2],sum[h].z);
                sum[h].w=fmaf(x.w,v[3],sum[h].w);
            }
        }
        float z[Heads];
        #pragma unroll
        for(int h=0;h<Heads;h++)
            z[h]=(sum[h].x+sum[h].z)+(sum[h].y+sum[h].w);
        unsigned mask=0xffu<<(threadIdx.x&24);
        #pragma unroll
        for(int d=4;d;d>>=1){
            #pragma unroll
            for(int h=0;h<2*d;h++){
                float u=z[h],w=z[h+2*d];
                z[h]=((lane&d)?w:u)+__shfl_xor_sync(mask,(lane&d)?u:w,d,8);
            }
        }
        #pragma unroll
        for(int h=0;h<2;h++)packed[2*lane+h][loc]=z[h]*0x1.6a09e6p-4f;
    }
    __syncthreads();
    #pragma unroll
    for(int idx=threadIdx.x;idx<Heads*Positions;idx+=256)
        if(idx%Positions<n)
            scores[(r0+idx/Positions)*stride+base+idx%Positions]=packed[idx/Positions][idx%Positions];
}

inline void fast_scores(const float *q,Cache c,float *s,int start,int stride,int rows){
    if(c.local){
        if(rows==32){
            attention_scores<<<dim3((stride+7)/8,rows),256>>>(q,c,s,start,stride);
            return;
        }
        read_ring_k<16><<<dim3((stride+31)/32,rows/16),256>>>(q,c.local,c.slots,s,start,stride);
        return;
    }
    int tiles=(start+rows/32+31)/32;
    if(rows>=256){
        tiled_global_k<<<dim3(tiles,rows/16),256>>>(q,c.global,s,start,stride);
        return;
    }
    read_global_k<16><<<dim3(tiles,rows/16),256>>>(q,c.global,s,start,stride);
}
