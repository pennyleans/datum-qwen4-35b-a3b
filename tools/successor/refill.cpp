// Measure delivery of GT1 expert bytes, one layer at a time. Replay requests are known in advance.
#include "device.hpp"
#include <set>
#include <fcntl.h>
#include <unistd.h>

static void require(bool ok,const char *what){
    if(!ok){fprintf(stderr,"refused: %s\n",what);exit(3);}
}
static void get(void *p,size_t n){
    require(fread(p,1,n,stdin)==n,"short schedule");
}
static unsigned number(){
    unsigned x;
    get(&x,4);
    return x;
}
struct Request {unsigned first,count;};

int main(int argc,char **argv){
    if(argc!=3) return 2;
    int fd=open(argv[2],O_RDONLY);
    require(fd>=0,"model");
    TRY(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    TRY(cuDeviceGet(&dev,0)); TRY(cuDevicePrimaryCtxRetain(&ctx,dev)); TRY(cuCtxSetCurrent(ctx));
    char name[256]={};
    TRY(cuDeviceGetName(name,sizeof name,dev));
    fprintf(stderr,"%s\n",name);
    CUmodule m;
    CUfunction fn;
    TRY(cuModuleLoad(&m,argv[1])); TRY(cuModuleGetFunction(&fn,m,"refill"));
    CUstream stream;
    CUevent t0,t1;
    TRY(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    TRY(cuEventCreate(&t0,0)); TRY(cuEventCreate(&t1,0));
    const size_t max_bytes=192u<<20;
    byte *host=nullptr;
    TRY(cuMemHostAlloc((void **)&host,max_bytes,CU_MEMHOSTALLOC_DEVICEMAP));
    CUdeviceptr from,to;
    TRY(cuMemHostGetDevicePointer(&from,host,0));
    TRY(cuMemAlloc(&to,max_bytes));
    puts("layer,batch,events,copies,bytes,method,repeat,ms,checked_slots");
    for(int l=0;l<40;l++){
        unsigned n=number(),sz[3];
        uint64_t off[3];
        get(sz,sizeof sz);
        get(off,sizeof off);
        require(n>0 && n<=256,"experts");
        Vec ids(n);
        get(ids.data(),n);
        for(int k=0;k<3;k++) require(sz[k]==(k==2 || (10<=l && l<35)?464u:256u)*1024 && off[k]<(1ull<<35),"geometry");
        const size_t stride=sz[0]+sz[1]+sz[2];
        require(n*stride<=max_bytes,"capacity");
        for(unsigned k=0,base=0;k<3;base+=sz[k++]){
            for(unsigned i=0;i<n;i++)
                require(pread(fd,host+stride*i+base,sz[k],off[k]+ids[i]*uint64_t(sz[k]))==ssize_t(sz[k]),"model slice");
        }
        for(unsigned batch:{1u,128u}){
            unsigned nr=number();
            require(nr<=16384,"request count");
            if(!nr) continue;
            std::vector<Request> blocks;
            Vec events;
            std::vector<int> final(n,-1);
            for(unsigned i=0;i<nr;i++){
                unsigned z=number();
                require(z && z<=n,"bad refill");
                blocks.push_back({unsigned(events.size()),z});
                Vec chunk(2*z);
                get(chunk.data(),chunk.size());
                std::set<int> seen;
                for(unsigned j=0;j<z;j++){
                    int src=chunk[2*j],dst=chunk[2*j+1];
                    require(src<int(n) && dst<int(n) && seen.insert(dst).second,"conflicting slot");
                    final[dst]=src;
                }
                events.insert(events.end(),chunk.begin(),chunk.end());
            }
            auto pairs=upload(events.data(),events.size());
            TRY(cuCtxSynchronize());
            int v=int(stride/16);
            auto run=[&](int mode){
                for(const auto &b:blocks){
                    if(!mode){
                        for(unsigned j=b.first;j<b.first+2*b.count;j+=2)
                            TRY(cuMemcpyHtoDAsync(to+events[j+1]*stride,host+events[j]*stride,stride,stream));
                    }else{
                        CUdeviceptr map=pairs+b.first;
                        void *args[]={&from,&to,&map,&v};
                        TRY(cuLaunchKernel(fn,(v+255)/256,b.count,1,256,1,1,0,stream,args,nullptr));
                    }
                }
            };
            for(int rep=-1;rep<5;rep++) for(int half=0;half<2;half++){
                int mode=half^((rep+1)&1);
                if(rep<0) TRY(cuMemsetD8Async(to,0x99,n*stride,stream));
                TRY(cuEventRecord(t0,stream));
                run(mode);
                TRY(cuEventRecord(t1,stream)); TRY(cuEventSynchronize(t1));
                float ms;
                TRY(cuEventElapsedTime(&ms,t0,t1));
                int checked=0;
                if(rep<0){
                    Vec got(stride);
                    for(unsigned dst=0;dst<n;dst++) if(final[dst]>=0){
                        TRY(cuMemcpyDtoH(got.data(),to+dst*stride,stride));
                        require(!memcmp(got.data(),host+stride*final[dst],stride),"wrong slot bytes");
                        checked++;
                    }
                }
                printf("%d,%u,%u,%zu,%zu,%s,%d,%.7f,%d\n",l,batch,nr,events.size()/2,
                        events.size()/2*stride,mode?"mapped":"dma",rep,ms,checked);
            }
            TRY(cuMemFree(pairs));
        }
        fflush(stdout);
    }
    require(fgetc(stdin)==EOF && !ferror(stdin),"trailing data");
    TRY(cuMemFreeHost(host)); TRY(cuMemFree(to)); TRY(cuModuleUnload(m));
    TRY(cuStreamDestroy(stream)); TRY(cuEventDestroy(t0)); TRY(cuEventDestroy(t1));
    close(fd);
    return 0;
}
