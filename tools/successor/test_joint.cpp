// Compare separate sparse dot and score kernels with warp-local head reduction.
#include "device.hpp"
#include "df_fwd.h"
#include <cstddef>
struct alignas(16) Slot {
    df_dev g;
    int pad[128],step[DF_ST_N];
    float x[512],out[4*32768+8],scores[32768+8]; int flag;
};
static_assert(offsetof(Slot,step)==offsetof(Slot,pad)+512);
static float expected(const float *x,const float *y) {
    float sums[32]={};
    for(int i=0;i<128;i++)sums[i%32]=std::fma(x[i],y[i],sums[i%32]);
    for(int h=16;h;h/=2)for(int i=0;i<h;i++)sums[i]+=sums[i+h];
    return sums[0];
}
int main(int argc,char **argv) {
    if(argc!=3)return 2;
    TRY(cuInit(0)); CUdevice device;CUcontext ctx;
    TRY(cuDeviceGet(&device,0));TRY(cuDevicePrimaryCtxRetain(&ctx,device));TRY(cuCtxSetCurrent(ctx));
    CUmodule module,joint;CUfunction wide,score,both;
    TRY(cuModuleLoad(&module,argv[1]));
    TRY(cuModuleLoad(&joint,argv[2]));
    TRY(cuModuleGetFunction(&score,module,"k_qsa_score_b"));
    TRY(cuModuleGetFunction(&both,joint,"k_qsa_joint_b"));
    TRY(cuModuleGetFunction(&wide,module,"k_qsa_dot_b"));
    std::mt19937 rng(421085);
    auto number=[&](){return std::ldexp(float(int(rng()%4000001)-2000000),-20);};
    std::vector<float> key(32768*128);
    for(auto &x:key)x=number();
    df_dlayer layer={};
    layer.ip=upload(key.data(),key.size()*4);
    auto L=upload(&layer,sizeof(layer));
    CUevent begin,end;
    TRY(cuEventCreate(&begin,0));TRY(cuEventCreate(&end,0));
    constexpr int rows=128;
    std::vector<Slot> inp(rows),a(rows),b(rows);
    CUdeviceptr G;
    TRY(cuMemAlloc(&G,rows*sizeof(Slot)));
    long long outputs=0,cpu=0;
    printf("grid,pools,batch,repeat,joint,us\n");
    auto test=[&](int grid,int nv,int batch,bool measure,bool invalid=false){
        int logical=grid*128;
        dptr stride=sizeof(Slot);
        void *args[]={&G,&L,&logical,&batch,&stride};
        for(int i=0;i<batch;i++){
            auto &s=inp[i];
            s.g.in=G+i*stride+offsetof(Slot,pad);
            s.g.qi=G+i*stride+offsetof(Slot,x);
            s.g.sd=G+i*stride+offsetof(Slot,out);
            s.g.score=G+i*stride+offsetof(Slot,scores);
            s.g.flag=G+i*stride+offsetof(Slot,flag);
            s.flag=0;
            s.g.idx_w=0.0703125f;
            s.g.idx_dim=128;s.g.idx_heads=4;s.g.n_pool=32768;
            s.step[DF_ST_NV]=nv-i/4;
            s.step[DF_ST_IDENT]=nv-i/4<=512;
            std::fill_n(s.out,4*32768+8,-999.0f);
            std::fill_n(s.scores,32768+8,-999.0f);
            for(auto &x:s.x)x=number();
            if(invalid)s.x[(i%4)*128]=i%2?INFINITY:NAN;
        }
        void *scoring[]={&G,&grid,&batch,&stride};
        auto launch=[&](int fused){
            int threads=32*((grid+7)/8)*batch;
            TRY(cuLaunchKernel(fused?both:wide,(threads+255)/256,1,1,256,1,1,0,nullptr,args,nullptr));
            if(!fused)TRY(cuLaunchKernel(score,(grid*batch+255)/256,1,1,256,1,1,0,nullptr,scoring,nullptr));
        };
        for(int mode=0;mode<2;mode++){
            TRY(cuMemcpyHtoD(G,inp.data(),batch*stride));
            launch(mode);
            TRY(cuMemcpyDtoH((mode?b:a).data(),G,batch*stride));
        }
        for(int i=0;i<batch;i++){
            const int n=inp[i].step[DF_ST_IDENT]?0:inp[i].step[DF_ST_NV];
            if(memcmp(a[i].scores,b[i].scores,sizeof(Slot::scores)) ||
               memcmp(inp[i].out,b[i].out,sizeof(Slot::out)) ||
               a[i].flag!=b[i].flag || b[i].flag!=int(invalid && n)){
                fprintf(stderr,"joint mismatch %d %d %d %d flags %d %d\n",grid,nv,batch,i,a[i].flag,b[i].flag);
                exit(3);
            }
            for(int j=n;j<32768+8;j++)if(b[i].scores[j]!=-999.0f)exit(4);
            if(invalid)continue;
            outputs+=n;
            for(int j=0;j<n;j++)if(batch==1||j%251==0||j==n-1){
                float total=0;
                for(int h=0;h<4;h++){
                    float term=expected(inp[i].x+128*h,key.data()+128*j);
                    total=std::fma(term>0.0f?term:0.0f,inp[i].g.idx_w,total);
                }
                if(memcmp(&total,&b[i].scores[j],4))exit(5);
                cpu++;
            }
        }
        if(!measure)return;
        const int rep=batch==1?32:2;
        for(int r=0;r<8;r++)for(int j=0;j<=1;j++){
            int fused=(r+j)%2;
            launch(fused);
            TRY(cuEventRecord(begin,0));
            for(int i=0;i<rep;i++)launch(fused);
            TRY(cuEventRecord(end,0));TRY(cuEventSynchronize(end));
            float ms;TRY(cuEventElapsedTime(&ms,begin,end));
            printf("%d,%d,%d,%d,%d,%.6f\n",grid,nv,batch,r,fused,1000.0*ms/rep);
        }
    };
    for(int j:{513,514,515,516,517,518,519,520,8191,8193,16383,32767}){
        int top=1;while(top<j)top*=2;
        test(top,j,1,false);test(j,j,35,false);test(top,j,9,false,true);
    }
    for(int grid:{4096,8192,16384,24576,32768})
        for(int n:{1,64,128})if(n>1||grid!=24576)test(grid,grid,n,true);
    fprintf(stderr,"matched %lld scores including %lld independent CPU comparisons\n",outputs,cpu);
    TRY(cuDevicePrimaryCtxRelease(device));
}
