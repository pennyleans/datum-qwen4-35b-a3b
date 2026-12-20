// Compare CUDA pool selection with an independent score/index ordering.
// Inputs include signed zero, exact ties across tiles, ragged rows and open tails.
#include "device.hpp"
#include "df_fwd.h"
#include <cstddef>
#include <numeric>
#include <limits>

struct Kernels {
    CUmodule module;
    CUfunction top[2],cells[2],keep[2]={};
    explicit Kernels(const char *path){
        const bool joined=path[0]=='+';
        TRY(cuModuleLoad(&module,path+joined));
        for(int i=0;i<2;i++){
            if(joined)TRY(cuModuleGetFunction(&keep[i],module,i?"k_qsa_keep_b":"k_qsa_keep"));
            TRY(cuModuleGetFunction(&top[i],module,i?"k_qsa_top_b":"k_qsa_top"));
            TRY(cuModuleGetFunction(&cells[i],module,i?"k_qsa_cells_b":"k_qsa_cells"));
        }
    }
};

constexpr int capacity=32768, rows=128, sentinel=-17;
struct alignas(16) Slot {
    df_dev g;
    int pad[128],step[DF_ST_N];
    float score[capacity];
    int selected[capacity+4],cells[2048+32];
};
static_assert(offsetof(Slot,step)==offsetof(Slot,pad)+128*4);

static void fill(Slot &x,CUdeviceptr p,int n,int want,int pattern,int tail,int width,std::mt19937 &rng){
    x.g={};
    x.g.in=p+offsetof(Slot,pad);
    x.g.score=p+offsetof(Slot,score);
    x.g.sel=p+offsetof(Slot,selected);
    x.g.cells=p+offsetof(Slot,cells);
    x.g.kpool=width;
    x.g.max_sel=(want+1)*width;
    x.step[DF_ST_NV]=n;
    x.step[DF_ST_POS]=n*width+tail-1;
    x.step[DF_ST_IDENT]=n<=want;
    std::fill_n(x.selected,capacity+4,sentinel);
    std::fill_n(x.cells,2048+32,sentinel);
    for(int i=0;i<n;i++){
        float v=float(rng()%10000000)/987654.0f;
        if(pattern==1) v=i%2?-0.0f:0.0f;
        if(pattern==2) v=float(rng()%7);
        if(pattern==3) v=i%9==0?std::numeric_limits<float>::max():std::numeric_limits<float>::denorm_min();
        if(pattern==4) v=i%13==0?v:1.0f;
        if(pattern==5) v=float(n-i);
        if(pattern==6) v=i%3?std::nextafter(1.0f,2.0f):1.0f;
        x.score[i]=v;
    }
}

static void oracle(Slot &x){
    const int n=x.step[DF_ST_NV],w=x.g.kpool,k=x.g.max_sel/w-1;
    if(n<=k)return;
    std::vector<int> rank(n);
    std::iota(rank.begin(),rank.end(),0);
    std::partial_sort(rank.begin(),rank.begin()+k,rank.end(),[&](int a,int b){
        return x.score[a]>x.score[b]||(x.score[a]==x.score[b]&&a<b);
    });
    std::fill_n(x.selected,n,0);
    for(int i=0;i<k;i++) x.selected[rank[i]]=1;
    int j=0;
    for(int i=0;i<n;i++)if(x.selected[i])
        for(int c=0;c<w;c++)x.cells[j++]=i*w+c;
    for(int a=n*w;a<=x.step[DF_ST_POS];a++)x.cells[j++]=a;
}

int main(int argc,char **argv){
    if(argc<3)return 2;
    TRY(cuInit(0)); CUdevice device;CUcontext ctx;
    TRY(cuDeviceGet(&device,0));TRY(cuDevicePrimaryCtxRetain(&ctx,device));TRY(cuCtxSetCurrent(ctx));
    std::vector<Kernels> mods;
    for(int i=1;i<argc;i++)mods.emplace_back(argv[i]);
    CUdeviceptr ptr;TRY(cuMemAlloc(&ptr,sizeof(Slot)*rows));
    CUevent begin,end;TRY(cuEventCreate(&begin,0));TRY(cuEventCreate(&end,0));
    std::vector<Slot> input(rows),answer(rows),got(rows);
    std::mt19937 rng(222217);
    long checks=0;
    auto trial=[&](int n,int batch,int want,int pattern,int w,bool measure){
        int b=batch!=1;
        for(int i=0;i<batch;i++){
            int cur=std::max(1,n-i/w);
            fill(input[i],ptr+i*sizeof(Slot),cur,want,pattern<0?i%7:pattern,
                 (n+i)%w,w,rng);
            answer[i]=input[i];
            oracle(answer[i]);
        }
        int per=1024,per_cell=n*32;
        dptr slab=sizeof(Slot);
        void *top_args[]={&ptr,&per,&batch,&slab};
        void *cell_args[]={&ptr,&per_cell,&batch,&slab};
        auto launch=[&](int id,bool cells){
            if(cells&&mods[id].keep[b]){
                TRY(cuLaunchKernel(mods[id].keep[b],batch,1,1,1024,1,1,0,nullptr,top_args,nullptr));
                return;
            }
            TRY(cuLaunchKernel(mods[id].top[b],batch,1,1,1024,1,1,0,nullptr,top_args,nullptr));
            if(cells)TRY(cuLaunchKernel(mods[id].cells[b],(batch*per_cell+255)/256,1,1,256,1,1,0,nullptr,cell_args,nullptr));
        };
        for(size_t j=0;j<mods.size();j++){
            TRY(cuMemcpyHtoD(ptr,input.data(),sizeof(Slot)*batch));
            launch(j,true);
            TRY(cuMemcpyDtoH(got.data(),ptr,sizeof(Slot)*batch));
            for(int i=0;i<batch;i++){
                if(memcmp(got[i].selected,mods[j].keep[b]?input[i].selected:answer[i].selected,sizeof(Slot::selected))||
                   memcmp(got[i].cells,answer[i].cells,sizeof(Slot::cells))){
                    fprintf(stderr,"mismatch module=%zu row=%d batch=%d nv=%d keep=%d pattern=%d size=%d\n",j,i,batch,n,want,pattern,w);
                    exit(3);
                }
                checks++;
            }
        }
        if(!measure)return;
        const int iterations=batch==1?32:3;
        for(int r=0;r<8;r++)for(size_t a=0;a<mods.size();a++){
            int id=r%2?mods.size()-1-a:a;
            for(int include=0;include<2;include++){
                launch(id,include);
                TRY(cuEventRecord(begin,0));
                for(int i=0;i<iterations;i++)launch(id,include);
                TRY(cuEventRecord(end,0));TRY(cuEventSynchronize(end));
                float ms;TRY(cuEventElapsedTime(&ms,begin,end));
                printf("%d,%d,%d,%d,%d,%.5f\n",n,batch,id,r,include,1000.0*ms/iterations);
            }
        }
    };
    puts("pools,batch,module,repeat,with_cells,us");
    for(int n:{511,512,513,1023,1024,1025,4095,4096,4097,12287,16383,16384,16385,24576,32767,32768}){
        trial(n,17,512,-1,4,false);
        for(int p=0;p<=6;p++)trial(n,1,512,p,4,false);
    }
    for(int k:{1,31,32,33,257,511,512}){
        trial(5000,21,k,-1,2,false);
        trial(5000,1,k,1,4,false);
    }
    trial(1029,21,64,-1,32,false);
    for(int n:{4096,8192,16384,24576,32768})for(int batch:{1,64,128})
        if(batch!=1||n>4096)trial(n,batch,512,0,4,true);
    fprintf(stderr,"verified %ld row selections, cells and output guards\n",checks);
    TRY(cuMemFree(ptr)); TRY(cuDevicePrimaryCtxRelease(device));
}
