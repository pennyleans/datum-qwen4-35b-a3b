// Warm row projection only. Synthetic inputs, one fixed activation vector, weights larger than L2.
#include <cuda.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define TRY(f) do { CUresult rc=(f); if (rc!=CUDA_SUCCESS) { const char *msg=nullptr; cuGetErrorString(rc,&msg); \
    fprintf(stderr, "%s failed: %s\n",#f,msg); exit(2); } } while(0)
using byte = uint8_t;
using Vec = std::vector<byte>;
static CUdeviceptr upload(const void *p, size_t bytes) {
    CUdeviceptr d;
    TRY(cuMemAlloc(&d,bytes)); TRY(cuMemcpyHtoD(d,p,bytes));
    return d;
}
static void test(CUmodule mod, int width, const int8_t *book, CUdeviceptr table) {
    const int nr = (1<<27)/width, blocks=width/256;
    Vec standard(nr*blocks*116), compact(nr*blocks*92);
    Vec activation(width+width/4);
    std::mt19937 rng(647);
    const int8_t *x=(int8_t*)activation.data();
    for(int k=0;k<width/32;k++) {
        int sum=0;
        for(int j=0;j<32;j++) {
            int t=int(rng()%255)-127;
            activation[32*k+j]=byte(t);
            sum+=t;
        }
        float dx=(k+3)*0.0000397f;
        memcpy(&activation[width+4*k],&dx,4);
        memcpy(&activation[width+width/8+4*k],&sum,4);
    }
    std::vector<float> ref(nr);
    for(int r=0;r<nr;r++){
        float stripes[32]={};
        for(int b=0;b<blocks;b++) {
            byte *a=&standard[(r*blocks+b)*116], *v=&compact[(r*blocks+b)*92];
            a[1]=v[1]=0x20; // fp16 2^-7.
            for(int j=0;j<8;j++) a[4+j]=v[4+j]=byte(int(rng()%255)-127);
            for(int j=12;j<116;j++) a[j]=byte(int(rng()%243)-121);
            a[63]=a[115]=byte(int(rng()%3)-1);
            for(int j=12;j<92;j++) v[j]=byte(rng());
            for(int j=0;j<8;j++){
                int k=8*b+j, q=0;
                for(int i=0;i<32;i++){
                    int u=j*8+i/4, id=v[12+u]+256*((v[76+u/4]>>(2*(u%4)))&3);
                    q+=book[4*id+i%4]*x[32*k+i];
                }
                float dx;
                memcpy(&dx,&activation[width+4*k],4);
                stripes[k%32]=std::fma(float(int8_t(v[4+j])*q),0.0078125f*dx,stripes[k%32]);
            }
        }
        for(int h=16;h;h/=2) for(int i=0;i<h;i++) stripes[i]+=stripes[i+h];
        ref[r]=stripes[0];
    }
    CUdeviceptr w[]={upload(standard.data(),standard.size()),upload(compact.data(),compact.size())};
    CUdeviceptr input=upload(x,activation.size()),output;
    TRY(cuMemAlloc(&output,nr*4));
    CUevent start,end;
    TRY(cuEventCreate(&start,0)); TRY(cuEventCreate(&end,0));
    const char *names[]={"probe9","probe10","probe10s"};
    CUfunction f[3];
    for(int i=0;i<3;i++) TRY(cuModuleGetFunction(&f[i],mod,names[i]));
    for(int bs:{64,256}) {
        std::vector<float> runs[3];
        for(int round=0;round<13;round++) for(int slot=0;slot<3;slot++) {
            int mode=(round+slot)%3;
            void *args[]={&w[mode!=0], &input, &output, &width, &table};
            TRY(cuEventRecord(start,0));
            for(int t=0;t<24;t++) TRY(cuLaunchKernel(f[mode],nr*32/bs,1,1,bs,1,1,0,0,args,nullptr));
            TRY(cuEventRecord(end,0)); TRY(cuEventSynchronize(end));
            float ms=0;
            TRY(cuEventElapsedTime(&ms,start,end));
            if(round) runs[mode].push_back(ms*1000/24);
            if(!round && mode){
                std::vector<float> got(nr);
                TRY(cuMemcpyDtoH(got.data(),output,nr*4));
                if(memcmp(ref.data(),got.data(),nr*4)) {
                    for(int j=0;j<nr;j++) if(memcmp(&ref[j], &got[j],4)) {
                        fprintf(stderr,"mismatch at %d: %a %a\n",j,ref[j],got[j]); break;
                    }
                    exit(3);
                }
            }
        }
        for(int i=0;i<3;i++) {
            auto &v=runs[i];
            std::sort(v.begin(),v.end());
            printf("%d,%d,%d,%s,%.3f,%.3f,%.3f,%d\n",width,bs,nr,names[i],v[0],(v[5]+v[6])/2,v[11],i==0?0:nr);
        }
    }
    for(auto p:{w[0],w[1],input,output}) TRY(cuMemFree(p));
    TRY(cuEventDestroy(start));TRY(cuEventDestroy(end));
}
int main(int argc,char **argv){
    if(argc!=3) return 2;
    std::array<int8_t,4096> book;
    auto *in=fopen(argv[2],"rb");
    if(!in || fread(book.data(),1,4096,in)!=4096 || fgetc(in)!=EOF) return 2;
    fclose(in);
    TRY(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    TRY(cuDeviceGet(&dev,0));TRY(cuDevicePrimaryCtxRetain(&ctx,dev));TRY(cuCtxSetCurrent(ctx));
    char name[256]={};
    TRY(cuDeviceGetName(name,sizeof(name),dev));fprintf(stderr,"%s\n",name);
    CUmodule mod;
    TRY(cuModuleLoad(&mod,argv[1]));
    auto table=upload(book.data(),4096);
    puts("width,threads,rows,kernel,min_us,median_us,max_us,exact_rows");
    test(mod,2048,book.data(),table);
    test(mod,512,book.data(),table);
    TRY(cuMemFree(table));TRY(cuModuleUnload(mod));TRY(cuDevicePrimaryCtxRelease(dev));
}
