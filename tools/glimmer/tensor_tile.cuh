#pragma once
// Included after tensor_mma and tensor_add. Stage groups in their original
// precision. Each warp computes 16 channels for either 16 or 32 tokens.
namespace tensor_tile {
template<int N> struct Stage {
    int4 x[64][16];
    uint4 w[N][8];
};

// A warp reads 16-byte activation vectors and 8-byte packed weight vectors.
// XOR the row into the bank index while keeping each 16-byte copy aligned.
__host__ __device__ constexpr int xs(int row,int vec){return vec^((row&1)*4);}
__host__ __device__ constexpr int ws(int row,int vec){return vec^((row&3)*2);}

__device__ __forceinline__ void copy16(void *dst,const void *src){
    unsigned addr=unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src):"memory");
}

template<int N> __device__ __forceinline__ void stage(Stage<N> &buf,Matrix w,Activation a,
                                                      int t0,int n0,int ng,int g){
    int tid=threadIdx.x;
    #pragma unroll
    for(int i=0;i<64;i+=16){
        int row=tid/16+i,v=tid%16;
        copy16(&buf.x[row][xs(row,v)],
               reinterpret_cast<const int4*>(a.codes)+((t0+row)*ng+g)*16+v);
    }
    #pragma unroll
    for(int i=0;i<N;i+=32){
        int row=tid/8+i,v=tid%8;
        copy16(&buf.w[row][ws(row,v)],
               reinterpret_cast<const uint4*>(w.codes)+((n0+row)*ng+g)*8+v);
    }
    asm volatile("cp.async.commit_group;":::"memory");
}

template<int N> __global__ __launch_bounds__(256,2)
void project(Matrix w,Activation a,float *y,int count){
    static_assert(N==32 || N==64);
    constexpr int M=N/32;
    __shared__ Stage<N> buffer[2];
    const int t0=blockIdx.y*64,n0=blockIdx.x*N,ng=w.k/256;
    const int warp=threadIdx.x/32,r=(threadIdx.x%32)/4,c=threadIdx.x%4;
    const int tm=warp/(N/16)*16*M,rn=warp%(N/16)*16;
    float4 acc[4][M][2]={};
    stage(buffer[0],w,a,t0,n0,ng,0);
    #pragma unroll 1
    for(int base=0;base<ng;base+=4){
        #pragma unroll
        for(int p=0;p<4;p++){
            const int g=base+p;
            if(g>=ng)break;
            // All threads finished using the next buffer before it is reused.
            asm volatile("cp.async.wait_group 0;":::"memory");
            __syncthreads();
            if(g+1<ng)stage(buffer[1-(p&1)],w,a,t0,n0,ng,g+1);
            auto &buf=buffer[p&1];
            int4 dots[M][2]={};
            #pragma unroll
            for(int k=0;k<4;k++){
                int4 x[2*M];
                #pragma unroll
                for(int i=0;i<2*M;i++){
                    int row=tm+r+8*i;
                    x[i]=buf.x[row][xs(row,4*k+c)];
                }
                #pragma unroll
                for(int j=0;j<2;j++){
                    int row=rn+r+8*j;
                    uint2 u=reinterpret_cast<const uint2*>(buf.w[row])[2*ws(row,2*k+c/2)+c%2];
                    #pragma unroll
                    for(int m=0;m<M;m++){
                        int4 l=x[2*m],h=x[2*m+1];
                        tensor_mma(dots[m][j],make_int2(l.x,l.y),make_int2(h.x,h.y),u.x);
                        tensor_mma(dots[m][j],make_int2(l.z,l.w),make_int2(h.z,h.w),u.y);
                    }
                }
            }
            float sum[2*M];
            #pragma unroll
            for(int i=0;i<2*M;i++)sum[i]=float(a.sums[(t0+tm+r+8*i)*ng+g]);
            #pragma unroll
            for(int j=0;j<2;j++){
                int u=(n0+rn+8*j+2*c)*ng+g;
                float o0=__half2float(w.offset[u]),o1=__half2float(w.offset[u+ng]);
                float f0=__half2float(w.scale[u]),f1=__half2float(w.scale[u+ng]);
                #pragma unroll
                for(int m=0;m<M;m++){
                    int4 d=dots[m][j];
                    float4 &v=acc[p][m][j];
                    v.x=tensor_add(v.x,sum[m*2],d.x,o0,f0);
                    v.y=tensor_add(v.y,sum[m*2],d.y,o1,f1);
                    v.z=tensor_add(v.z,sum[m*2+1],d.z,o0,f0);
                    v.w=tensor_add(v.w,sum[m*2+1],d.w,o1,f1);
                }
            }
        }
    }
    #pragma unroll
    for(int m=0;m<M;m++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int t=t0+tm+r+16*m,row=n0+rn+8*j+2*c;
            float4 u=acc[0][m][j],v=acc[1][m][j],z=acc[2][m][j],h=acc[3][m][j];
            float s=a.scale[t],b=a.scale[t+8];
            reinterpret_cast<float2*>(y+t*w.n+row)[0]=make_float2(
                ((u.x+z.x)+(v.x+h.x))*s,((u.y+z.y)+(v.y+h.y))*s);
            reinterpret_cast<float2*>(y+(t+8)*w.n+row)[0]=make_float2(
                ((u.z+z.z)+(v.z+h.z))*b,((u.w+z.w)+(v.w+h.w))*b);
        }
    }
}
} // namespace tensor_tile
