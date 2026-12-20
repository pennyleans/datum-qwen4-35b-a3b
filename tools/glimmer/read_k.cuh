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
    read_global_k<16><<<dim3(tiles,rows/16),256>>>(q,c.global,s,start,stride);
}
