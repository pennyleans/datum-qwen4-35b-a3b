// Compare the two packed GT2 step projections with the original digit order.
#include "device.hpp"
#include "df_fwd.h"
#include "df_tier.h"

static void check(bool ok,const char *name){
    if(!ok){fprintf(stderr,"unexpected %s\n",name);exit(3);}
}
static std::mt19937 rng(610311);
static CUdeviceptr weights(int blocks) {
    Vec w(116ull*blocks);
    for(size_t i=0;i<w.size();i+=116) {
        uint16_t scale=0x0c00+(rng()%2048);
        memcpy(&w[i],&scale,2);
        for(int j=4;j<12;j++)w[i+j]=rng()%255-127;
        for(int p:{12,64}){
            for(int j=0;j<51;j++)w[i+p+j]=(rng()%243+7)^128;
            w[i+p+51]=(rng()%3+126)^128;
        }
    }
    return upload(w.data(),w.size());
}
static CUdeviceptr activations(int n,int stride,int count) {
    Vec data(count*stride);
    for(int i=0;i<count;i++){
        byte *d=&data[i*stride];
        for(int j=0;j<n/32;j++){
            int sum=0;
            for(int k=0;k<32;k++){
                int x=int(rng()%255)-127;
                d[32*j+k]=byte(x);sum+=x;
            }
            float scale=(1+rng()%1024)*0x1p-19f;
            memcpy(d+n+j*4,&scale,4);
            memcpy(d+n+n/8+j*4,&sum,4);
        }
    }
    return upload(data.data(),data.size());
}
struct Variant{
    CUmodule module;
    CUfunction f[2];
    explicit Variant(const char *path) {
        TRY(cuModuleLoad(&module,path));
        TRY(cuModuleGetFunction(&f[0],module,"k_tier_gate2"));
        TRY(cuModuleGetFunction(&f[1],module,"k_tier_mix_direct"));
    }
};
int main(int argc,char **argv) {
    if(argc<3)return 2;
    TRY(cuInit(0));CUdevice dev;CUcontext ctx;
    TRY(cuDeviceGet(&dev,0));TRY(cuDevicePrimaryCtxRetain(&ctx,dev));TRY(cuCtxSetCurrent(ctx));
    std::vector<Variant> variants;
    for(int i=1;i<argc;i++)variants.emplace_back(argv[i]);
    constexpr int out=4096,slots=32;
    auto W=weights(slots*512*8),U=weights(slots*512*8),D=weights(slots*2048*2);
    auto Q=activations(2048,2560,1),V=activations(512,768,9);
    std::array<float,out+32> zero={};
    auto Y=upload(zero.data(),sizeof(zero));
    float coeff[]={.02f,.19f,.02f,.045f,.12f,.125f,.08f,.40f};
    auto C=upload(coeff,sizeof(coeff));
    df_dev g={};g.pw=C;g.res=Y;g.E=2048;g.hc=2;g.injw=C;g.sg=C;g.expert_scale=.875f;
    auto G=upload(&g,sizeof(g));
    Vec w(2048*512);
    for(byte &b:w)b=byte(rng()%255-127);
    std::vector<float> scales(2048*16,0x1p-13f);
    df_job jobs[9]={};df_job &z=jobs[8];
    z.rb=512;z.n_in=512;z.w=upload(w.data(),w.size());z.ws=upload(scales.data(),scales.size()*4);
    z.xq=V+8*768;
    auto J=upload(jobs,sizeof(jobs));
    df_tier route[4]={};
    std::array<int,slots> perm={};
    for(int i=0;i<slots;i++)perm[i]=i;
    std::shuffle(perm.begin(),perm.end(),rng);
    CUdeviceptr M[4];
    for(int j=0;j<4;j++){
        for(int i=0;i<8;i++){
            route[j].request[DF_GATE_IDS+i]=perm[j*8+i];
            route[j].request[DF_DOWN_IDS+i]=perm[j*8+7-i];
        }
        M[j]=upload(route+j,sizeof(df_tier));
    }
    CUevent begin,end;TRY(cuEventCreate(&begin,0));TRY(cuEventCreate(&end,0));
    CUstream stream;TRY(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    printf("operation,module,repeat,us,outputs,registers\n");
    for(int op=0;op<2;op++){
        auto launch=[&](int variant,int group){
            void *gate[]={M+group,&W,&U,&Q,&Y};
            void *mix[]={&G,&J,M+group,&D,&V};
            TRY(cuLaunchKernel(variants[variant].f[op],(op?2048:4096)/2,1,1,
                               64,1,1,0,stream,op?mix:gate,nullptr));
        };
        for(int group=0;group<4;group++){
            std::array<float,out+32> ref;
            for(size_t i=0;i<variants.size();i++){
                TRY(cuMemsetD32(Y,0x7fffffff,out+32));
                if(op)TRY(cuMemsetD32(Y,0,out));
                TRY(cuCtxSynchronize());
                launch(i,group);
                TRY(cuStreamSynchronize(stream));
                std::array<float,out+32> result;
                TRY(cuMemcpyDtoH(result.data(),Y,sizeof(result)));
                int nonzero=0;
                for(int j=0;j<out;j++){
                    check(std::isfinite(result[j]),"incomplete result");
                    nonzero+=result[j]!=0.f;
                }
                check(nonzero>out/2,"empty result");
                for(int j=out;j<out+32;j++)check(std::isnan(result[j]),"guard");
                if(!i)ref=result;
                else check(!memcmp(ref.data(),result.data(),sizeof(result)),"changed result");
            }
        }
        std::vector<CUgraphExec> runnable(variants.size());
        for(size_t i=0;i<variants.size();i++){
            CUgraph graph;
            TRY(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
            for(int k=0;k<64;k++)launch(i,k%4);
            TRY(cuStreamEndCapture(stream,&graph));
            TRY(cuGraphInstantiate(&runnable[i],graph,0));
            TRY(cuGraphDestroy(graph));
        }
        // Warm up all modules, then alternate both order and starting kernel.
        for(int r=-18;r<18;r++)for(int j=0;j<int(variants.size());j++){
            int n=int(variants.size());
            int k=((r+18)/2+(r%2?n-1-j:j))%n;
            TRY(cuMemsetD32Async(Y,0,out,stream));
            int regs;
            TRY(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,variants[k].f[op]));
            TRY(cuEventRecord(begin,stream));
            for(int i=0;i<4;i++)TRY(cuGraphLaunch(runnable[k],stream));
            TRY(cuEventRecord(end,stream));TRY(cuEventSynchronize(end));
            float ms;TRY(cuEventElapsedTime(&ms,begin,end));
            if(r>=0)printf("%d,%d,%d,%.5f,%d,%d\n",op,k,r,ms*1000/256,out,regs);
        }
        for(auto f:runnable)TRY(cuGraphExecDestroy(f));
    }
    for(auto p:{W,U,D,Q,V,Y,C,G,z.w,z.ws,J,M[0],M[1],M[2],M[3]})TRY(cuMemFree(p));
    for(auto &v:variants)TRY(cuModuleUnload(v.module));
    TRY(cuStreamDestroy(stream));
    TRY(cuEventDestroy(begin));TRY(cuEventDestroy(end));
    TRY(cuDevicePrimaryCtxRelease(dev));
}
