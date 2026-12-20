// Synthetic edge cases for the private CUDA router and packed prefill groups.
#include "device.hpp"
#include "df_fwd.h"
#include "df_tier.h"
#include <numeric>

static void require(bool ok,const char *message){
    if (!ok) { std::fprintf(stderr,"failed %s\n",message); std::exit(3); }
}
static CUfunction function(CUmodule mod,const char *name){
    CUfunction f; TRY(cuModuleGetFunction(&f,mod,name)); return f;
}
static CUdeviceptr reserve(size_t n){
    CUdeviceptr p; TRY(cuMemAlloc(&p,n));return p;
}
static void launch(CUfunction f,int n,int bx,void **args){
    TRY(cuLaunchKernel(f,n/bx,1,1,bx,1,1,0,nullptr,args,nullptr));
}

int main(int argc,char **argv){
    if (argc!=3) return 2;
    TRY(cuInit(0)); CUdevice device; CUcontext ctx;
    TRY(cuDeviceGet(&device,0));TRY(cuDevicePrimaryCtxRetain(&ctx,device));TRY(cuCtxSetCurrent(ctx));
    CUmodule d,m;TRY(cuModuleLoad(&d,argv[1]));TRY(cuModuleLoad(&m,argv[2]));
    auto orig=function(d,"k_route_group"),fused=function(d,"k_tier_route");
    auto count=function(m,"k_ffn_cnt_m"),group=function(m,"k_tier_grp_m");
    df_dev g={};g.n_expert=256;g.n_used=8;
    const unsigned long long pitch=64;
    g.pick=reserve(1024*pitch);g.pw=g.pick+32;
    df_tier a={};a.clock=256;
    for(int i=0;i<256;++i){a.slot[i]=i;a.gates[i]=32767-i;a.downs[i]=65535-i;}
    auto G=upload(&g,sizeof g),M=upload(&a,sizeof a),np=upload(&g.n_expert,4),x=reserve(256*4);
    void *args[]={&M,&G,&x,&np};
    std::mt19937 rng(45772);
    for(int r=0;r<768;++r){
        float logits[256];
        for(int j=0;j<256;++j){
            int v=int(rng()%4001)-2000;
            switch(r%6){
                case 0:logits[j]=0;break;
                case 1:logits[j]=(j%16==15?10.f:-10.f);break;
                case 2:logits[j]=float(v%5);break;
                case 3:logits[j]=float(v)*0.0000000001f;break;
                case 4:logits[j]=float(v);break;
                default:logits[j]=v*0.01f;
            }
        }
        TRY(cuMemcpyHtoD(x,logits,sizeof logits));
        int expected[16],actual[16];
        TRY(cuMemsetD8(g.pick,255,64));
        launch(orig,8192,256,args+1);
        TRY(cuMemcpyDtoH(expected,g.pick,64));
        TRY(cuMemsetD8(g.pick,255,64));
        launch(fused,512,512,args);
        TRY(cuMemcpyDtoH(actual,g.pick,64));
        require(!memcmp(expected,actual,64),"choices or probabilities");
        df_tier got;
        TRY(cuMemcpyDtoH(&got,M,sizeof got));
        for(int i=0;i<8;i++){
            int e=actual[i];
            require(e>=0 && e<256 && got.request[DF_GATE_IDS+i]==32767-e &&
                    got.request[DF_DOWN_IDS+i]==65535-e,"chosen physical IDs");
            if(r%6==0) require(e==i,"equal probabilities");
        }
    }
    CUdeviceptr cnt=reserve(256*33*4),perm=reserve(8192*4),grp=reserve(512*12);
    int seen=0,late_total=0,rows=0;
    int sizes[]={1,7,32,33,64,127,128,255,256,512,768,1024};
    for(int n:sizes) for(int round=0;round<4;++round){
        std::array<int,256> order;
        std::iota(order.begin(),order.end(),0);
        std::vector<int> all(16*n);
        std::vector<std::vector<int>> refs(256);
        for(int j=0;j<n;++j){
            if(round)std::shuffle(order.begin(),order.end(),rng);
            for(int i=0;i<8;i++){
                int e=order[i];all[16*j+i]=e;all[16*j+8+i]=0x3e000000;
                refs[e].push_back(j*8+i);
            }
        }
        TRY(cuMemcpyHtoD(g.pick,all.data(),n*pitch));
        a.boundary=800;a.slots=128;
        for(int e=0;e<256;e++){
            a.slot[e]=e%3?e:-1;
            a.age[e]=799+e%3;
            a.gates[e]=round?int(rng()%32768):32767-e;
            a.downs[e]=round?int(rng()%65536):65535-e;
        }
        TRY(cuMemcpyHtoD(M,&a,sizeof a));
        int cap=(8*n+31)/32+256;
        unsigned long long slab=pitch;
        void *p[]={&G,&cnt,&perm,&grp,&n,&slab,&cap,&M};
        launch(count,8192,256,p);
        launch(group,8192,256,p);
        std::vector<int> tags(cap*3),idx(n*8);
        TRY(cuMemcpyDtoH(tags.data(),grp,tags.size()*4));
        TRY(cuMemcpyDtoH(idx.data(),perm,idx.size()*4));
        int nr=0,ng=0;
        for(int e=0;e<256;e++){
            const auto &v=refs[e]; const int s=a.slot[e];
            bool late=s<0 || (s<a.slots && a.age[s]>=a.boundary);
            for(int i=0;i<int(v.size());i++){
                if(i%32==0){
                    const unsigned tag=(unsigned)tags[3*ng];
                    require(((tag>>16)&32767u)==unsigned(a.gates[e]) && (tag&65535u)==unsigned(a.downs[e]),"encoded group");
                    require(bool(tag>>31)==late && tags[3*ng+1]==nr && tags[3*ng+2]==std::min(32,int(v.size())-i),"descriptor");
                    ++ng;++seen;late_total+=late;
                }
                require(idx[nr++]==v[i],"permutation");++rows;
            }
        }
        for(int i=ng;i<cap;i++)require(tags[3*i+2]==0,"nonempty unused group");
    }
    std::printf("route_cases=768 choices=6144 prefill_cases=48 groups=%d late=%d rows=%d\n",seen,late_total,rows);
    TRY(cuModuleUnload(m));TRY(cuModuleUnload(d));
    for(auto p:{G,M,np,x,(CUdeviceptr)g.pick,cnt,perm,grp})TRY(cuMemFree(p));
    TRY(cuDevicePrimaryCtxRelease(device));
}
