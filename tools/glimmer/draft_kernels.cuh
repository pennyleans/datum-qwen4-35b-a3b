#pragma once
// Muse Glimmer DFlash-2. Only the target commits generated tokens.
namespace draft {
constexpr int B=16, H=1024, R=WINDOW+B, T=E*5, G=E/16, S=16;

// The dynamic kernel and selector weights are native BF16. Each warp
// computes one output column for the whole noise block.
__global__ void dense(const float *x,const u16 *w,float *y,int n){
    int col=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(col>=n)return;
    float a[B]={};
    for(int j=lane;j<E;j+=32){
        float f=widen(w[col*E+j]);
        #pragma unroll
        for(int i=0;i<B;i++)a[i]=fmaf(f,x[i*E+j],a[i]);
    }
    #pragma unroll
    for(int i=0;i<B;i++){
        float z=warpAdd(a[i]);
        if(!lane)y[i*n+col]=z;
    }
}

__global__ void conv(const float *x,const u16 *base,const float *coeff,float *y,int side){
    int i=blockIdx.x*256+threadIdx.x,t=i/E,c=i%E;
    const float *d=coeff+(t*4+2*side)*G+c/16;
    base+=2*side*E+c;
    float v=x[i]*(widen(base[0])+d[0]);
    if(t)v=fmaf(x[i-E],widen(base[E])+d[G],v);
    y[i]=side?y[i]+v:v;
}

// The 2048 committed positions and all 16 temporary slots coexist.
// Injecting the accepted prefix replaces the previous speculative K/V.
__global__ void rotate(float *q,const float *k,const float *v,float2 *angles,
                       const u16 *wq,const u16 *wk,float *cache,int pos){
    int h=blockIdx.x,t=blockIdx.y,i=threadIdx.x;
    bool query=h>=8;
    int idx=query?t*Q+(h-8)*D+i:t*H+h*D+i;
    float x=query?q[idx]:k[idx];
    float r=1.f/sqrtf(blockReduce<false>(x*x)/D+1e-5f);
    __shared__ float z[D];
    z[i]=x*r*widen((query?wq:wk)[i]);
    __syncthreads();
    float2 a=angles[t*64+(i&63)];
    float o=z[i]*a.y+(i<64?-z[i+64]:z[i-64])*a.x;
    if(query) q[idx]=o;
    else{
        float *row=cache+((pos+t)%R)*2*H+h*D+i;
        row[0]=bf(o);row[H]=bf(v[idx]);
    }
}

__global__ void attend(float *out,const float *q,const float *cache,int pos){
    int r=blockIdx.x,i=threadIdx.x,lane=i%32,w=i/32;
    int begin=max(0,pos+r/32-WINDOW+1),n=pos+B-begin;
    __shared__ float scores[R],query[D],sums[8][D];
    if(i<D)query[i]=q[r*D+i];
    __syncthreads();
    for(int j=w;j<n;j+=8){
        const float *row=cache+((begin+j)%R)*2*H+((r%32)/4)*D;
        float s=0;
        #pragma unroll
        for(int k=lane;k<D;k+=32)s=fmaf(query[k],row[k],s);
        s=warpAdd(s);
        if(!lane)scores[j]=s*0x1.6a09e6p-4f;
    }
    __syncthreads();
    float mx=-INFINITY;
    for(int j=i;j<n;j+=256)mx=fmaxf(mx,scores[j]);
    mx=blockReduce<true>(mx);
    float sum=0;
    for(int j=i;j<n;j+=256){scores[j]=ex(scores[j]-mx);sum+=scores[j];}
    sum=blockReduce<false>(sum);
    float a[4]={};
    for(int j=w;j<n;j+=8){
        const float *row=cache+((begin+j)%R)*2*H+H+((r%32)/4)*D;
        #pragma unroll
        for(int k=0;k<4;k++)a[k]=fmaf(scores[j],row[lane+k*32],a[k]);
    }
    for(int k=0;k<4;k++)sums[w][lane+k*32]=a[k];
    __syncthreads();
    if(i<D){
        float z=0;
        for(int j=0;j<8;j++)z+=sums[j][i];
        out[r*D+i]=z/sum;
    }
}

struct Pair {float score;int id;};
__device__ Pair better(Pair a,Pair b){
    return b.score>a.score||(b.score==a.score&&b.id<a.id)?b:a;
}
__device__ Pair reduce(Pair a){
    __shared__ Pair buf[8];
    int i=threadIdx.x;
    for(int d=16;d;d/=2)
        a=better(a,{__shfl_down_sync(FULL,a.score,d),__shfl_down_sync(FULL,a.id,d)});
    if(!(i&31))buf[i/32]=a;
    __syncthreads();
    a=i<8?buf[i]:Pair{-INFINITY,V};
    if(i<32){
        for(int d=4;d;d/=2)
            a=better(a,{__shfl_down_sync(FULL,a.score,d),__shfl_down_sync(FULL,a.id,d)});
        if(!i)buf[0]=a;
    }
    __syncthreads();
    Pair p=buf[0];__syncthreads();return p;
}

constexpr int parts=(V+2047)/2048;
template<int N,bool Raw>
__global__ void top(const float *data,const Pair *partial,Pair *out){
    int r=blockIdx.y,i=threadIdx.x,k=blockIdx.x*2048+i;
    Pair xs[8];
    #pragma unroll
    for(int j=0;j<8;j++){
        int idx=k+j*256;
        if constexpr(Raw) xs[j]=idx<V?Pair{data[r*V+idx],idx}:Pair{-INFINITY,V};
        else xs[j]=idx<parts*N?partial[r*parts*N+idx]:Pair{-INFINITY,V};
    }
    #pragma unroll 1
    for(int s=0;s<N;s++){
        Pair z=xs[0];
        #pragma unroll
        for(int j=1;j<8;j++)z=better(z,xs[j]);
        z=reduce(z);
        if(!i)out[(r*gridDim.x+blockIdx.x)*N+s]=z;
        #pragma unroll
        for(int j=0;j<8;j++)if(xs[j].id==z.id)xs[j]={-INFINITY,V};
    }
}

// One block per position. Each warp scores all successors for one predecessor.
__global__ void edges(const Pair *cand,const float *gate,const u16 *left,const u16 *right,
                      int anchor,float *scores){
    int t=blockIdx.x+1,p=threadIdx.x/32,i=threadIdx.x%32;
    int prev=t==1?anchor:cand[(t-1)*S+p].id;
    float a[8];
    for(int k=0;k<8;k++)a[k]=gate[t*256+k*32+i]*widen(left[prev*256+k*32+i]);
    for(int j=0;j<S;j++){
        Pair next=cand[t*S+j];float z=0;
        for(int k=0;k<8;k++)z=fmaf(a[k],widen(right[next.id*256+k*32+i]),z);
        z=warpAdd(z);
        if(!i)scores[(t*S+p)*S+j]=z+next.score;
    }
}
__global__ void walk(const Pair *cand,const float *scores,int anchor,int *ids){
    int prev=0;
    ids[0]=anchor;
    for(int t=1;t<B;t++){
        int best=0;
        const float *z=scores+(t*S+prev)*S;
        for(int i=1;i<S;i++)if(z[i]>z[best])best=i;
        ids[t]=cand[t*S+best].id;prev=best;
    }
}
} // namespace draft
