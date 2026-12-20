// Differential test of packed GT1 projections on every partial group width.
#include "device.hpp"
#include "df_fwd.h"
#include "df_tier.h"
#include <numeric>
#include <cstddef>

static void need(bool ok,const char *name){
    if(!ok){fprintf(stderr,"unexpected %s\n",name);exit(3);}
}
struct Kernels {
    CUmodule m;
    CUfunction pack,gate,hot,late,down;
    explicit Kernels(const char *file) {
        TRY(cuModuleLoad(&m,file));
        TRY(cuModuleGetFunction(&pack,m,"k_ff_pack_gt_m"));
        TRY(cuModuleGetFunction(&gate,m,"k_ffx_gt_packed_m"));
        TRY(cuModuleGetFunction(&hot,m,"k_tier_hot_m"));
        TRY(cuModuleGetFunction(&late,m,"k_tier_late_m"));
        TRY(cuModuleGetFunction(&down,m,"k_ffd_gt_packed_m"));
    }
};
static void launch(CUfunction f,int n,void **args){
    need(n%256==0,"launch geometry");
    TRY(cuLaunchKernel(f,n/256,1,1,256,1,1,0,nullptr,args,nullptr));
}
static CUdeviceptr alloc(size_t n) {
    CUdeviceptr ptr;
    TRY(cuMemAlloc(&ptr,n));
    return ptr;
}
int main(int argc,char **argv){
    if(argc<3)return 2;
    TRY(cuInit(0));CUdevice dev;CUcontext ctx;
    TRY(cuDeviceGet(&dev,0)); TRY(cuDevicePrimaryCtxRetain(&ctx,dev));TRY(cuCtxSetCurrent(ctx));
    std::vector<Kernels> ks;
    for(int i=1;i<argc;i++)ks.emplace_back(argv[i]);
    CUevent evt[2];for(auto &e:evt)TRY(cuEventCreate(&e,0));
    std::mt19937 rng(147801);
    const int experts=32,slots=128,usize=8;
    int groups=experts+8;
    dptr slab=8*2048*sizeof(float),qa0=0,qcap=0;
    size_t total=slots*slab;
    auto X=alloc(total),Y=alloc(total),buffer=alloc(groups*2048*36);
    df_dev g={};g.n_expert=256;g.n_used=usize;g.E=2048;g.F=512;g.dn=Y;g.g=Y;
    auto G=upload(&g,sizeof g);
    df_tier m={};m.slots=32;m.boundary=500;
    for(int i=0;i<experts;i++){
        m.slot[i]=i;m.age[i]=i%5?42:501;
        m.gates[i]=experts-1-i;m.downs[i]=(7*i+5)%experts;
    }
    auto M=upload(&m,sizeof m);
    printf("projection,columns,module,repeat,us,outputs\n");
    for(int mode=0;mode<3;mode++){
        int down=mode==2,ty=mode==0?1001:1002,bs=ty==1001?64:116;
        int n=down?512:2048,u=down?2048:512,rb=n/256*bs,per=u/16*32;
        size_t len=experts*u*rb;
        auto weights=[&](){
            Vec w(len);
            for(size_t i=0;i<len;i+=bs){
                w[i+1]=0x28;
                for(int j=4;j<12;j++) w[i+j]=1+rng()%13;
                for(int j=12;j<bs;j++)w[i+j]=(7+rng()%243)^128;
                for(int j=63;j<bs;j+=52)w[i+j]=(rng()%3+126)^128;
            }
            return upload(w.data(),len);
        };
        auto w=weights(),w2=weights();
        df_job jobs[8]={};
        std::vector<byte> source(total);
        for(int p=0;p<slots;p++)for(int k=0;k<(down?8:1);k++){
            int start=k*768;
            auto &b=jobs[k];b.xq=X+start;b.type=ty;b.rb=rb;b.n_in=n;b.n_out=u;
            b.pick_rows=u;b.w=w;b.w2=w2;
            b.aux=M+(down?offsetof(df_tier,downs):offsetof(df_tier,gates));
            auto *q=source.data()+p*slab+start;
            for(int j=0;j<n;j++)q[j]=rng()%255-127;
            for(int j=0;j<n/32;j++){
                float v=(int(rng()%100)+1)*0.00005f;
                memcpy(q+n+4*j,&v,4);
            }
        }
        TRY(cuMemcpyHtoD(X,source.data(),total));
        auto J=upload(jobs,sizeof jobs);
        for(int width:{0,4,8,12,16,24,32}){
            std::vector<int> desc(groups*3),order;
            for(int e=0;e<experts;e++){
                desc[3*e]=e;desc[3*e+1]=int(order.size());
                int count=width?width:e+1;desc[3*e+2]=count;
                order.resize(order.size()+count);
            }
            std::iota(order.begin(),order.end(),0);std::shuffle(order.begin(),order.end(),rng);
            auto P=upload(order.data(),order.size()*4),D=upload(desc.data(),desc.size()*4);
            void *pa[]={&G,&J,&P,&D,&groups,&slab,&buffer,&down};
            void *args[]={down?&G:&J,down?&J:&G,&P,&D,&per,&groups,&slab,&qa0,&buffer,&qcap};
            auto run=[&](Kernels &k,bool single){
                launch(k.pack,groups*n,pa);
                if(down)launch(k.down,groups*per,args);
                else if(single)launch(k.gate,groups*per,args);
                else{launch(k.hot,groups*per,args);launch(k.late,groups*per,args);}
            };
            auto output=[&](Kernels &k,bool control){
                TRY(cuMemsetD8(Y,255,total));
                TRY(cuMemsetD8(buffer,control?0:0xff,groups*2048*36));
                run(k,control);
                std::vector<float> data(total/4);
                TRY(cuMemcpyDtoH(data.data(),Y,total));
                for(int j:order)for(int i=0;i<u;i++)
                    need(std::isfinite(data[j/8*slab/4+j%8*u+i]),"nonfinite or missing output");
                return data;
            };
            auto ref=output(ks.front(),true);
            for(auto &k:ks){
                auto actual=output(k,false);
                need(!memcmp(actual.data(),ref.data(),total),"changed projection or guard");
            }
            for(int r=0;r<(width?6:1);r++)for(size_t i=0;i<ks.size();i++){
                size_t j=r%2?ks.size()-1-i:i;
                TRY(cuEventRecord(evt[0],nullptr));
                for(int q=0;q<14;++q)run(ks[j],false);
                TRY(cuEventRecord(evt[1],nullptr));TRY(cuEventSynchronize(evt[1]));
                float ms;TRY(cuEventElapsedTime(&ms,evt[0],evt[1]));
                printf("%d,%d,%zu,%d,%.4f,%zu\n",mode,width,j,r,ms*1000/14,order.size()*u);
            }
            fflush(stdout);TRY(cuMemFree(P));TRY(cuMemFree(D));
        }
        for(auto p:{J,w,w2})TRY(cuMemFree(p));
    }
    for(auto p:{X,Y,buffer,G,M})TRY(cuMemFree(p));
    for(auto e:evt)TRY(cuEventDestroy(e));
    for(auto &k:ks)TRY(cuModuleUnload(k.m));
    TRY(cuDevicePrimaryCtxRelease(dev));
}
