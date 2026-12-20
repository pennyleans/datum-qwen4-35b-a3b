#pragma once
#include "projection.cuh"

// A: 16 tokens. B: 8 output channels. Each four-lane group uses the same
// permutation of the 32 inputs on both sides: even codes, then odd codes.
__device__ __forceinline__ void tensor_mma(int4 &z,int2 a,int2 b,u32 word){
    const u32 even=word&0x0f0f0f0fu,odd=(word>>4)&0x0f0f0f0fu;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(z.x),"+r"(z.y),"+r"(z.z),"+r"(z.w)
                 : "r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(even),"r"(odd));
}

__device__ __forceinline__ float tensor_add(float x,float s,int dot,float off,float scale){
    return __fadd_rn(x,__fmul_rn(__fadd_rn(float(dot),__fmul_rn(s,off)),scale));
}

template<int N> __global__ void tensor_project(Matrix w,Activation a,float *y,int count){
    constexpr int M=2;
    __shared__ float4 partial[4][M*N][32];
    int warp=threadIdx.x/32,lane=threadIdx.x%32,r=lane/4,c=lane%4;
    int t0=blockIdx.y*32,n0=blockIdx.x*(8*N),ng=w.k/256;
    float4 acc[M*N]={};
    // Four independent warps follow the same g%4 subsequences as project().
    #pragma unroll 1
    for(int g=warp;g<ng;g+=4){
        int4 dot[M*N]={};
        #pragma unroll
        for(int k=0;k<4;++k){
            int4 x[2*M];
            #pragma unroll
            for(int i=0;i<2*M;++i){
                int t=min(t0+r+8*i,count-1);
                x[i]=reinterpret_cast<const int4*>(a.codes)[(t*ng+g)*16+k*4+c];
            }
            #pragma unroll
            for(int j=0;j<N;++j){
                int row=n0+8*j+r;
                uint2 q=reinterpret_cast<const uint2*>(w.codes)[(row*ng+g)*16+k*4+c];
                #pragma unroll
                for(int m=0;m<M;++m){
                    int4 l=x[2*m],h=x[2*m+1];
                    tensor_mma(dot[m*N+j],make_int2(l.x,l.y),make_int2(h.x,h.y),q.x);
                    tensor_mma(dot[m*N+j],make_int2(l.z,l.w),make_int2(h.z,h.w),q.y);
                }
            }
        }
        float s[2*M];
        #pragma unroll
        for(int i=0;i<2*M;++i)
            s[i]=float(a.sums[min(t0+r+8*i,count-1)*ng+g]);
        #pragma unroll
        for(int j=0;j<N;++j){
            int u=(n0+8*j+2*c)*ng+g;
            float o0=__half2float(w.offset[u]),o1=__half2float(w.offset[u+ng]);
            float f0=__half2float(w.scale[u]),f1=__half2float(w.scale[u+ng]);
            #pragma unroll
            for(int m=0;m<M;++m){
                int4 d=dot[m*N+j];
                float4 &v=acc[m*N+j];
                v.x=tensor_add(v.x,s[2*m],d.x,o0,f0);
                v.y=tensor_add(v.y,s[2*m],d.y,o1,f1);
                v.z=tensor_add(v.z,s[2*m+1],d.z,o0,f0);
                v.w=tensor_add(v.w,s[2*m+1],d.w,o1,f1);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<M*N;++i)partial[warp][i][lane]=acc[i];
    __syncthreads();
    #pragma unroll
    for(int i=0;i<M*N;i+=4){
        int slot=i+warp;
        float4 u=partial[0][slot][lane],v=partial[1][slot][lane];
        float4 z=partial[2][slot][lane],h=partial[3][slot][lane];
        int t=t0+(slot/N)*16+r,row=n0+(slot%N)*8+2*c;
        if(t<count){
            float s=a.scale[t];
            reinterpret_cast<float2*>(y+t*w.n+row)[0]=make_float2(
                ((u.x+z.x)+(v.x+h.x))*s,((u.y+z.y)+(v.y+h.y))*s);
        }
        if(t+8<count){
            float s=a.scale[t+8];
            reinterpret_cast<float2*>(y+(t+8)*w.n+row)[0]=make_float2(
                ((u.z+z.z)+(v.z+h.z))*s,((u.w+z.w)+(v.w+h.w))*s);
        }
    }
}

// Original safetensors layout and grouped INT8 arithmetic only. The caller
// retains responsibility for selecting the direct kernel in other modes.
#include "tensor_tile.cuh"
inline bool tensor_linear(Matrix w,Activation a,float *y,int count){
    if(count<16 || count>65535*32 || w.k<=0 || w.k%256 || w.n<=0 || w.n%16 ||
       int64_t(count)*w.n>INT32_MAX || int64_t(count)*w.k/4>INT32_MAX ||
       int64_t(w.n)*w.k/8>INT32_MAX || (uintptr_t(w.codes)&7) ||
       (uintptr_t(a.codes)&15) || (uintptr_t(y)&7))return false;
    if(count%64==0 && (w.n==F || w.k==F) && w.n%32==0 && !(uintptr_t(w.codes)&15)){
        tensor_tile::project<32><<<dim3(w.n/32,count/64),256>>>(w,a,y,count);
        return true;
    }
    int tiles=(count+31)/32;
    if(w.n%32==0 && w.n*tiles>=12288)
        tensor_project<4><<<dim3(w.n/32,tiles),128>>>(w,a,y,count);
    else tensor_project<2><<<dim3(w.n/16,tiles),128>>>(w,a,y,count);
    return true;
}
