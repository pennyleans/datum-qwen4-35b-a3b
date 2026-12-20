// Two equivalent memory layouts, and two explicitly different accumulation laws.
#pragma once
#include "memory.cuh"
constexpr unsigned FULL=0xffffffffu;
__device__ inline float bf(float x){
    unsigned u=__float_as_uint(x);
    return __uint_as_float((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
}
__device__ inline float widen(u16 x){return __uint_as_float(unsigned(x)<<16);}
__device__ inline u16 packbf(float x){return __float_as_uint(bf(x))>>16;}
template<typename T> __device__ inline T warpAdd(T x){
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(FULL,x,d);
    return x;
}
template<bool MAX> __device__ inline float blockReduce(float x){
    __shared__ float a[32];
    int i=threadIdx.x,lane=i&31;
    for(int d=16;d;d>>=1){
        float other=__shfl_down_sync(FULL,x,d);
        x=MAX?fmaxf(x,other):x+other;
    }
    if(!lane)a[i/32]=x;
    __syncthreads();
    x=i<blockDim.x/32?a[i]:(MAX?-INFINITY:0.f);
    if(i<32){
        for(int d=16;d;d>>=1){
            float other=__shfl_down_sync(FULL,x,d);
            x=MAX?fmaxf(x,other):x+other;
        }
        if(i==0)a[0]=x;
    }
    __syncthreads();
    float y=a[0];__syncthreads();return y;
}
struct Activation {
    int *codes,*sums;
    float *scale;
    __host__ Activation(Pool& pool,int b){
        codes=pool.make<int>(size_t(b)*F/4); sums=pool.make<int>(b*F/256);scale=pool.make<float>(b);
    }
    __host__ Activation at(int row,int k)const{
        Activation r=*this;r.codes+=row*k/4;r.sums+=row*k/256;r.scale+=row;return r;
    }
};
__global__ void a8(const float* x, Activation a,int k,int* error){
    int t=blockIdx.x,i=threadIdx.x;
    x+=t*k;
    float top=0;
    for(int j=i;j<k;j+=blockDim.x){
        if(!isfinite(x[j]))atomicOr(error,1);
        top=fmaxf(top,fabsf(x[j]));
    }
    float s=__half2float(__float2half_rn(fmaxf(blockReduce<true>(top)/127.f,0x1p-24f)));
    if(!i){a.scale[t]=s;if(!isfinite(s))atomicOr(error,2);}
    // One warp owns one 256-input group. Pairs of int32s hold even then odd columns.
    for(int j=i;j<k/8;j+=blockDim.x){
        u32 lo=0,hi=0;int sum=0;
        #pragma unroll
        for(int h=0;h<4;h++){
            int a0=max(-127,min(127,__float2int_rn(x[8*j+2*h]/s)));
            int a1=max(-127,min(127,__float2int_rn(x[8*j+2*h+1]/s)));
            lo|=(u32(a0)&255)<<(8*h);hi|=(u32(a1)&255)<<(8*h);sum+=a0+a1;
        }
        reinterpret_cast<int2*>(a.codes)[t*(k/8)+j]=make_int2(lo,hi);
        sum=warpAdd(sum);
        if(!(i&31))a.sums[t*(k/256)+j/32]=sum;
    }
}
// Lanes 0..7,8..15,... each form a 256-column subtotal. The same lane handles
// the same columns in either layout, including the short final stripe.
template<int B,bool PACK,bool BF> __global__ void project(Matrix w, Activation a,float *y,int count){
    const int lane=threadIdx.x&31;
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(row>=w.n)return;
    const int t0=blockIdx.y*B;
    const int ng=w.k>>8;
    float total[B]={};
    for(int g=lane/8;g<ng;g+=4){
        int group=row*ng+g;
        const u32 *src=w.codes+group*32;
        u32 word[4];
        if(PACK){
            uint4 z=reinterpret_cast<const uint4*>(src)[lane&7];
            word[0]=z.x;word[1]=z.y;word[2]=z.z;word[3]=z.w;
        }else{
            #pragma unroll
            for(int i=0;i<4;i++)word[i]=src[(lane&7)+8*i];
        }
        float off=__half2float(w.offset[group]),scale=__half2float(w.scale[group]);
        int dot[B]={};float ref[B]={};
        #pragma unroll
        for(int i=0;i<4;i++){
            u32 even=word[i]&0x0f0f0f0fu,odd=(word[i]>>4)&0x0f0f0f0fu;
            #pragma unroll
            for(int b=0;b<B;b++){
                int t=min(t0+b,count-1);
                int2 v=reinterpret_cast<const int2*>(a.codes)[(t*ng+g)*32+(lane&7)+8*i];
                if(BF){
                    #pragma unroll
                    for(int h=0;h<4;h++){
                        float m=bf((float((even>>(h*8))&15)+off)*scale);
                        float n=bf((float((odd>>(h*8))&15)+off)*scale);
                        ref[b]+=float((int8_t)(v.x>>(h*8)))*m;
                        ref[b]+=float((int8_t)(v.y>>(h*8)))*n;
                    }
                }else{
                    dot[b]=__dp4a((int)even,v.x,dot[b]);
                    dot[b]=__dp4a((int)odd,v.y,dot[b]);
                }
            }
        }
        unsigned mask=0xffu<<(lane&24);
        #pragma unroll
        for(int b=0;b<B;b++){
            for(int d=4;d;d>>=1){
                if(BF)ref[b]+=__shfl_down_sync(mask,ref[b],d,8);
                else dot[b]+=__shfl_down_sync(mask,dot[b],d,8);
            }
            int t=min(t0+b,count-1);
            total[b]+=BF?ref[b]:(float(dot[b])+float(a.sums[t*ng+g])*off)*scale;
        }
    }
    #pragma unroll
    for(int b=0;b<B;b++){
        total[b]+=__shfl_down_sync(FULL,total[b],16);
        total[b]+=__shfl_down_sync(FULL,total[b],8);
        if(lane==0 && t0+b<count)y[(t0+b)*w.n+row]=total[b]*a.scale[t0+b];
    }
}
template<int B> void dispatch(Matrix w,Activation a,float *y,int count,bool packed,bool exact){
    dim3 grid((w.n+3)/4,(count+B-1)/B);
    if(exact){
        if(packed)project<B,true,true><<<grid,128>>>(w,a,y,count);
        else project<B,false,true><<<grid,128>>>(w,a,y,count);
    }else{
        if(packed)project<B,true,false><<<grid,128>>>(w,a,y,count);
        else project<B,false,false><<<grid,128>>>(w,a,y,count);
    }
}
void linear(Matrix w,Activation a,float *y,int count,bool packed,bool exact){
    if(count==1)dispatch<1>(w,a,y,count,packed,exact);
    else dispatch<8>(w,a,y,count,packed,exact);
}
