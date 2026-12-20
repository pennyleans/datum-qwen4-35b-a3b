#pragma once
#include "projection.cuh"
// L-6 polynomial, evaluated in the same order as Datum's df_exp1.
__device__ inline float ex(float x){
    if(!(x>-104.f))return isnan(x)?x:0.f;
    if(x>=89.f)return INFINITY;
    float f=rintf(x*0x1.715476p+0f);
    float r=fmaf(f,-0x1.63p-1f,x);
    r=fmaf(f,0x1.bd0106p-13f,r);
    float z=0x1.a0d2cep-13f;
    z=fmaf(z,r,0x1.6e879cp-10f);z=fmaf(z,r,0x1.111210p-7f);
    z=fmaf(z,r,0x1.555382p-5f);z=fmaf(z,r,0x1.555554p-3f);
    z=fmaf(z,r,0x1p-1f);z=fmaf(z,r*r,r)+1.f;
    int k=(int)f,hi=((k+256)>>1)-128,lo=k-hi;
    return (z*__uint_as_float((hi+127)<<23))*__uint_as_float((lo+127)<<23);
}
__global__ void norm(const float* in,float* out,const u16* w,float eps,bool centered,bool residual,int *error){
    int t=blockIdx.x*E,i=threadIdx.x;
    float m=0;
    for(int j=i;j<E;j+=blockDim.x)m=fmaf(in[t+j],in[t+j],m);
    float inv=1.f/sqrtf(blockReduce<false>(m)/E+eps);
    if(!isfinite(inv)||!(inv>0))atomicOr(error,4);
    for(int j=i;j<E;j+=blockDim.x){
        float y=in[t+j]*inv;
        if(w)y*=widen(w[j])+(centered?1.f:0.f);
        out[t+j]=residual?(out[t+j]+y):y;
    }
}
__global__ void lookup(Matrix w,const int* ids,float *out){
    int t=blockIdx.y,j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=E)return;
    int a=ids[t]*E+j;
    float code=(w.codes[a>>3]>>((j&7)*4))&15;
    out[t*E+j]=bf((code+__half2float(w.offset[a>>8]))*__half2float(w.scale[a>>8]));
}
__global__ void gate(float *out,const float *g,int n,bool silu){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]*=(silu?g[i]:1.f)/(1.f+ex(-g[i]));
}
__global__ void headcap(float *logits,int n,int* error){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float x=logits[i]*(float)0.19611613513818404/20.f;
    if(!isfinite(x))atomicOr(error,8);
    float e=ex(-2.f*fabsf(x));
    float t=(1.f-e)/(1.f+e);
    logits[i]=20.f*(fabsf(x)<0x1p-12f?x:copysignf(t,x));
}
struct Block4 {__half s,o;u8 bytes[16];};
static_assert(sizeof(Block4)==20);
struct Cache {
    u16 *local;
    Block4 *global;
    int slots;
    __device__ inline float at(int p,int j)const{
        if(local)return widen(local[(p%slots)*2*K+j]);
        const Block4& z=global[p*16+j/32];
        return (float((z.bytes[(j&31)/2]>>((j&1)*4))&15)+__half2float(z.o))*__half2float(z.s);
    }
};
__global__ void qk(float* q,float* k,const float2* angles,bool local){
    int h=blockIdx.x,t=blockIdx.y,i=threadIdx.x;
    float* row=h<32?q+t*Q+h*D:k+t*K+(h-32)*D;
    float x=row[i],scale=h<32?3.87f:1.f;
    float r=1.f/sqrtf(blockReduce<false>(x*x)/D+1e-5f);
    float a=x*r*scale;
    if(local){
        __shared__ float z[D];z[i]=a;
        __syncthreads();
        float2 u=angles[t*64+(i&63)];
        a=a*u.y+(i<64?-z[i+64]:z[i-64])*u.x;
    }
    row[i]=a;
}
__global__ void cache_store(Cache c,const float *k,const float *v,int start,int* error){
    int t=blockIdx.y, i=threadIdx.x, j=blockIdx.x*32+i, p=t+start;
    float x=(j<K?k:v)[t*K+(j%K)];
    if(!isfinite(x))atomicOr(error,16);
    if(c.local){c.local[(p%c.slots)*(K*2)+j]=packbf(x);return;}
    float lo=x,hi=x;
    for(int d=16;d;d>>=1){
        lo=fminf(lo,__shfl_xor_sync(FULL,lo,d));
        hi=fmaxf(hi,__shfl_xor_sync(FULL,hi,d));
    }
    float span=(lo==hi)?fabsf(hi):hi-lo;
    __half s=__float2half_rn(fmaxf(span/15.f,0x1p-24f));
    __half o=__float2half_rn(lo/__half2float(s));
    if(!isfinite(__half2float(s))||!isfinite(__half2float(o)))atomicOr(error,32);
    int code=min(15,max(0,__float2int_rn(x/__half2float(s)-__half2float(o))));
    int odd=__shfl_xor_sync(FULL,code,1);
    Block4& z=c.global[p*16+blockIdx.x];
    if(i==0){z.s=s;z.o=o;}
    if(!(i&1))z.bytes[i/2]=code|(odd<<4);
}
__global__ void attention_scores(const float *q,Cache c,float *s,int start,int stride){
    int r=blockIdx.y,t=r/32,h=r&31;
    int pos=start+t, first=c.local?max(0,pos-WINDOW+1):0;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(first+i>pos)return;
    float sum=0;
    #pragma unroll
    for(int j=threadIdx.x&31;j<D;j+=32)
        sum=fmaf(q[r*D+j],c.at(first+i,(h/16)*D+j),sum);
    sum=warpAdd(sum);
    if(!(threadIdx.x&31))s[r*stride+i]=sum*0x1.6a09e6p-4f;
}
__global__ void normalize_scores(float* scores,int start,int stride,bool local,int *error){
    int r=blockIdx.x,i=threadIdx.x,n=start+r/32+1;
    if(local)n=min(WINDOW,n);
    float *s=scores+r*stride;
    float z=-INFINITY;
    for(int j=i;j<n;j+=blockDim.x)z=fmaxf(z,s[j]);
    float best=blockReduce<true>(z);
    z=0.f;
    for(int j=i;j<n;j+=blockDim.x){float a=ex(s[j]-best);s[j]=a;z+=a;}
    float d=blockReduce<false>(z);
    if(!isfinite(d)||d<1.f)atomicOr(error,64);
    for(int j=i;j<n;j+=blockDim.x)s[j]/=d;
}
// Eight stripes of chronological positions, independent of the physical ring index.
__global__ void attention_values(float* out,const float* scores,Cache c,int start,int stride){
    __shared__ float sums[8][D];
    int r=blockIdx.x,h=r&31,i=threadIdx.x&31,y=threadIdx.x/32;
    int pos=start+r/32,first=c.local?max(0,pos-WINDOW+1):0;
    float a[4]={};
    for(int j=first+y;j<=pos;j+=8){
        float w=scores[r*stride+j-first];
        #pragma unroll
        for(int d=0;d<4;d++){
            int col=32*d+i;
            a[d]=fmaf(c.at(j,K+(h/16)*D+col),w,a[d]);
        }
    }
    for(int d=0;d<4;d++)sums[y][32*d+i]=a[d];
    __syncthreads();
    int col=threadIdx.x;
    if(col<D){
        float l=(sums[0][col]+sums[4][col])+(sums[2][col]+sums[6][col]);
        float g=(sums[1][col]+sums[5][col])+(sums[3][col]+sums[7][col]);
        out[r*D+col]=l+g;
    }
}
