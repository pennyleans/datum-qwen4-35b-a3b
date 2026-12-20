// Time one input and 32 packed inputs. Compare every MMA output to the matching single-input path.
#include "device.hpp"

static constexpr int W=2048, C=32, R=65536;
static int sizes[]={64,116,84};

static int trit(const byte *a,int i){
    int u=int8_t(a[i/5])+121;
    for(int j=0;j<i%5;j++) u/=3;
    return u%3-1;
}

static float oracle(const byte *row,int mode,const byte *x,const int8_t *table){
    float stripe[32]={};
    for(int k=0;k<64;k++){
        auto p=row+(k/8)*sizes[mode];
        int q=0;
        for(int j=0;j<32;j++){
            int i=(k&7)*32+j,w;
            if(mode==2){
                int id=p[12+i/4]+256*((p[76+i/32]>>((i/4)&7))&1);
                w=table[4*id+(i&3)];
            }else w=trit(p+12,i)+(mode==1?3*trit(p+64,i):0);
            q+=w*int8_t(x[32*k+j]);
        }
        float dx;
        memcpy(&dx,x+W+4*k,4);
        stripe[k&31]=std::fma(float(q*int8_t(p[4+(k&7)])),0.0078125f*dx,stripe[k&31]);
    }
    for(int h=16;h>0;h/=2) for(int i=0;i<h;i++) stripe[i]+=stripe[i+h];
    return stripe[0];
}

int main(int argc,char **argv){
    if(argc!=3) return 2;
    std::array<int8_t,2048> book;
    auto input=fopen(argv[2],"rb");
    if(!input || fread(book.data(),1,2048,input)!=2048 || fgetc(input)!=EOF) return 2;
    fclose(input);
    std::mt19937 rng(647);
    Vec plain(C*2560),packed(32*2304);
    for(int c=0;c<C;c++){
        auto a=plain.data()+2560*c;
        for(int k=0;k<64;k++){
            int sum=0;
            float dx=(3+c+2*k)*0.0000397f;
            for(int j=0;j<32;j++){
                int x=int(rng()%255)-127;
                a[32*k+j]=byte(x);
                sum+=x;
            }
            memcpy(a+W+4*k,&dx,4);
            memcpy(a+W+256+4*k,&sum,4);
            auto dst=packed.data()+2304*(k&31);
            for(int i=0;i<4;i++) memcpy(dst+64*c+16*i+8*(k>>5),a+32*k+8*i,8);
            memcpy(dst+2048+4*(2*(c&~1)+(c&1)+2*(k>>5)),&dx,4);
        }
    }
    TRY(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    TRY(cuDeviceGet(&dev,0)); TRY(cuDevicePrimaryCtxRetain(&ctx,dev)); TRY(cuCtxSetCurrent(ctx));
    char name[256]={};
    TRY(cuDeviceGetName(name,sizeof(name),dev)); fprintf(stderr,"%s\n",name);
    CUmodule module;
    TRY(cuModuleLoad(&module,argv[1]));
    CUdeviceptr x[]={upload(plain.data(),plain.size()),upload(packed.data(),packed.size())};
    CUdeviceptr table=upload(book.data(),book.size()),w[3],output;
    const size_t n=R*C;
    TRY(cuMemAlloc(&output,4*n));
    const char *names[]={"decode3","decode9","decode_table","prefill3","prefill9","prefill_table"};
    CUfunction fn[6];
    for(int i=0;i<6;i++) TRY(cuModuleGetFunction(&fn[i],module,names[i]));
    int rows=R;
    auto launch=[&](int k,int bs,int all){
        int m=k%3,p=k/3;
        void *args[]={&w[m],&x[p],&output,&table,&rows};
        int warps=p?R/16:R*(all?C:1);
        TRY(cuLaunchKernel(fn[k],warps*32/bs,1,1,bs,1,1,0,0,args,nullptr));
    };
    std::vector<float> dec(n),pref(n);
    for(int mode=0;mode<3;mode++){
        int size=sizes[mode];
        Vec data(size*8*R);
        for(int b=0;b<8*R;b++){
            auto a=data.data()+b*size;
            a[1]=0x20;
            for(int j=4;j<12;j++) a[j]=byte(int(rng()%255)-127);
            for(int j=12;j<size;j++) a[j]=mode==2?byte(rng()):byte(int(rng()%243)-121);
            if(mode!=2) a[63]=byte(int(rng()%3)-1);
            if(mode==1) a[115]=byte(int(rng()%3)-1);
        }
        w[mode]=upload(data.data(),data.size());
        for(int bs:{64,256}){
            launch(mode,bs,1);
            TRY(cuMemcpyDtoH(dec.data(),output,4*n));
            TRY(cuMemsetD32(output,0x7fc00000,n));
            launch(mode+3,bs,1);
            TRY(cuMemcpyDtoH(pref.data(),output,4*n));
            for(int r=0;r<R;r++) for(int c=0;c<C;c++){
                float a=dec[c*R+r],b=pref[r*C+c];
                if(!std::isfinite(a) || memcmp(&a,&b,4)){
                    fprintf(stderr,"decode vs prefill %d, %d, %d: %a %a\n",mode,r,c,a,b);
                    return 3;
                }
                if((r&255)==0 && bs==64){
                    float cpu=oracle(data.data()+8*size*r,mode,plain.data()+2560*c,book.data());
                    if(memcmp(&a,&cpu,4)){
                        fprintf(stderr,"CPU vs decode %d, %d, %d: %a %a\n",mode,r,c,cpu,a);
                        return 4;
                    }
                }
            }
        }
    }
    CUevent start,end;
    TRY(cuEventCreate(&start,0)); TRY(cuEventCreate(&end,0));
    puts("threads,kernel,positions,exact_outputs,cpu_checks,median_us,min_us,max_us");
    for(int bs:{64,256}){
        std::vector<float> times[6];
        for(int round=0;round<13;round++) for(int i=0;i<6;i++){
            int k=(round+i)%6,reps=k<3?16:4;
            TRY(cuEventRecord(start,0));
            for(int j=0;j<reps;j++) launch(k,bs,0);
            TRY(cuEventRecord(end,0));TRY(cuEventSynchronize(end));
            float ms=0;
            TRY(cuEventElapsedTime(&ms,start,end));
            if(round) times[k].push_back(ms*1000/reps);
        }
        for(int k=0;k<6;k++){
            auto &v=times[k];
            std::sort(v.begin(),v.end());
            printf("%d,%s,%d,%zu,%zu,%.3f,%.3f,%.3f\n",bs,names[k],k<3?1:C,n,bs==64?n/256:0,(v[5]+v[6])/2,v[0],v[11]);
        }
    }
    for(auto p:{x[0],x[1],w[0],w[1],w[2],output,table}) TRY(cuMemFree(p));
    TRY(cuEventDestroy(start)); TRY(cuEventDestroy(end)); TRY(cuModuleUnload(module));
    TRY(cuDevicePrimaryCtxRelease(dev));
}
