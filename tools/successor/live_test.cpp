// Exercise real graph launches with small synthetic records and an independent slot oracle.
#include "device.hpp"
#include "df_tier.h"
#include "tier_layout.h"
#include <deque>
#include <numeric>

static void need(bool ok,const char *message){
    if (!ok) { fprintf(stderr,"mismatch: %s\n",message); exit(3); }
}

int main(int argc,char **argv) {
    if (argc!=2) return 2;
    TRY(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    TRY(cuDeviceGet(&dev,0)); TRY(cuDevicePrimaryCtxRetain(&ctx,dev)); TRY(cuCtxSetCurrent(ctx));
    CUmodule mod;
    CUfunction plan,fill;
    TRY(cuModuleLoad(&mod,argv[1]));
    TRY(cuModuleGetFunction(&plan,mod,"k_tier_plan")); TRY(cuModuleGetFunction(&fill,mod,"k_tier_fill"));
#ifdef DF_TIER_PIPE
#ifdef DF_TIER_STEP
    CUfunction step;
    TRY(cuModuleGetFunction(&step,mod,"k_tier_step"));
#endif
    CUfunction pair,down;
    TRY(cuModuleGetFunction(&pair,mod,"k_tier_pair"));
    TRY(cuModuleGetFunction(&down,mod,"k_tier_down"));
#endif
    CUstream stream;
    TRY(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    unsigned long long slab=128;
    CUdeviceptr picks,meta,buf[3];
    TRY(cuMemAlloc(&picks,1024*slab));
    TRY(cuMemAlloc(&meta,sizeof(df_tier)));
    for (auto &p:buf) TRY(cuMemAlloc(&p,257*464));
    byte *host;
    TRY(cuMemHostAlloc((void **)&host,256*3*464,CU_MEMHOSTALLOC_DEVICEMAP));
    CUdeviceptr from;
    TRY(cuMemHostGetDevicePointer(&from,host,0));
    std::mt19937 rng(32649);
    size_t matches=0,over=0,passes=0,steps=0;
    int graph_n=1;
    void *param[]={&meta,&picks,&slab,&graph_n};
    auto launch=[&](){
#ifdef DF_TIER_STEP
        if (graph_n==1) {
            TRY(cuLaunchKernel(step,1,1,1,512,1,1,0,stream,param,nullptr));
            return;
        }
#endif
        TRY(cuLaunchKernel(plan,1,1,1,256,1,1,0,stream,param,nullptr));
#ifdef DF_TIER_PIPE
        if (graph_n>1) {
            TRY(cuLaunchKernel(pair,12,1,1,256,1,1,0,stream,param,nullptr));
            TRY(cuLaunchKernel(down,12,1,1,256,1,1,0,stream,param,nullptr));
            return;
        }
#endif
        TRY(cuLaunchKernel(fill,128,1,1,256,1,1,0,stream,param,nullptr));
    };
    CUgraph graph;
    CUgraphExec run;
    TRY(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    launch();
    TRY(cuStreamEndCapture(stream,&graph));
    TRY(cuGraphInstantiate(&run,graph,0));
    for (int layer=0;layer<40;layer++) {
        df_tier s={};
        const int cut=df_tier_layout[10240+layer],back=df_tier_layout[10280+layer];
        const int g=layer<10 || layer>=35?256:464,d=464,stride=2*g+d;
        s.host=from; s.gate=buf[0]; s.up=buf[1]; s.down=buf[2];
        s.gstride=g; s.dstride=d; s.gbeg=cut; s.dbeg=cut+1; s.backed=back; s.slots=back-cut; s.clock=256;
        for (int i=0;i<256*stride;i++) host[i]=byte(rng());
        Vec local[3]={Vec(257*g),Vec(257*g),Vec(257*d)};
        std::array<int,256> slot;
        std::deque<int> lru;
        int free_slots=s.slots;
        for (int j=0;j<256;j++) {
            int e=df_tier_layout[layer*256+j];
            s.rank[e]=j; s.owner[j]=-1; s.age[j]=255-j;
            slot[e]=s.slot[e]=j<back?-1:j-cut;
            if (j>=back) {
                s.gates[e]=j; s.downs[e]=j+1;
                for (int k=0;k<3;k++) {
                    int size=k<2?g:d;
                    memcpy(local[k].data()+size*(j+(k==2)),host+stride*j+g*k,size);
                }
            }
        }
        for (int k=0;k<3;k++) TRY(cuMemcpyHtoD(buf[k],local[k].data(),local[k].size()));
        TRY(cuMemcpyHtoD(meta,&s,sizeof s));
        for (int repeat=0;repeat<32;repeat++) {
            static const int batch[]={1,1,2,7,33,128,1,256,1,8,64,1,384,1,1024,1};
            graph_n=batch[repeat%16];
            std::vector<int> words(graph_n*32,-1),keys;
            std::array<bool,256> seen={};
            std::array<int,256> order;
            std::iota(order.begin(),order.end(),0);
            for (int i=0;i<graph_n;i++) {
                if (graph_n!=1024) std::shuffle(order.begin(),order.end(),rng);
                for (int j=0;j<8;j++) {
                    int e=order[(8*i+j)%256];
                    words[32*i+j]=e;
                    if (!seen[e]) { seen[e]=true; keys.push_back(e); }
                }
            }
            TRY(cuMemcpyHtoD(picks,words.data(),words.size()*4));
            if (graph_n==1) { TRY(cuGraphLaunch(run,stream)); steps++; }
            else launch();
            TRY(cuStreamSynchronize(stream));
            df_tier got;
            TRY(cuMemcpyDtoH(&got,meta,sizeof got));
            for (int k=0;k<3;k++) TRY(cuMemcpyDtoH(local[k].data(),buf[k],local[k].size()));
            std::vector<int> missing;
            for (auto e:keys) {
                if (slot[e]<0) missing.push_back(e);
                else if (slot[e]<s.slots) {
                    auto it=std::find(lru.begin(),lru.end(),e);
                    need(it!=lru.end(),"lost cache hit");
                    lru.erase(it);
                    lru.push_back(e);
                }
            }
            need(int(missing.size())==got.count,"transfer count");
            std::array<int,256> spill={};
            int extra=0;
            for (int j=0;j<got.count;j++) {
                int e=missing[j];
                need(e==got.request[j],"unstable ordering");
                if (free_slots) slot[e]=--free_slots;
                else if (seen[lru.front()]) { spill[e]=extra++; continue; }
                else {
                    int old=lru.front(); lru.pop_front();
                    slot[e]=slot[old]; slot[old]=-1;
                }
                lru.push_back(e);
            }
            over+=extra;
            need(extra<=cut,"spill capacity");
            for (int e=0;e<256;e++) {
                need(got.slot[e]==slot[e],"wrong resident");
                if (!seen[e]) continue;
#ifdef DF_TIER_PIPE
                bool late=slot[e]<0 || (slot[e]<s.slots && got.age[slot[e]]>=got.boundary);
                bool fetched=std::find(missing.begin(),missing.end(),e)!=missing.end();
                need(late==fetched,"prefill wave partition");
#endif
                int a=slot[e]<0?spill[e]:s.gbeg+slot[e], b=slot[e]<0?spill[e]:s.dbeg+slot[e];
                need(a==got.gates[e] && b==got.downs[e],"physical index");
#ifdef DF_TIER_RESOLVE
                if (graph_n==1) {
                    int j=int(std::find(keys.begin(),keys.end(),e)-keys.begin());
                    need(j<8 && got.request[DF_GATE_IDS+j]==a && got.request[DF_DOWN_IDS+j]==b,
                         "step row selection");
                }
#endif
                for (int k=0;k<3;k++) {
                    int size=k<2?g:d;
                    need(!memcmp(local[k].data()+size*(k<2?a:b),host+stride*s.rank[e]+g*k,size),"payload");
                    matches++;
                }
            }
            passes++;
        }
    }
    printf("layers=40 passes=%zu graph_steps=%zu overflow=%zu matched_payloads=%zu\n",passes,steps,over,matches);
    TRY(cuGraphExecDestroy(run)); TRY(cuGraphDestroy(graph)); TRY(cuStreamDestroy(stream));
    TRY(cuMemFreeHost(host)); TRY(cuMemFree(meta)); TRY(cuMemFree(picks));
    for(auto p:buf) TRY(cuMemFree(p));
    TRY(cuModuleUnload(mod));
}
