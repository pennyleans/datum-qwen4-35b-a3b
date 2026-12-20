// Stream one group of 32 real examples at a time. No model or prompt files needed on a second card.
#include "device.hpp"
extern "C" {
#include "df.h"
}
using Floats=std::vector<float>;
static constexpr int E=2048,F=512,C=32;
static void read_exact(void *p,size_t n){
    if(fread(p,1,n,stdin)!=n){fprintf(stderr,"incomplete input\n");exit(2);}
}

static df_act32 quantize(const float *input,int n,int8_t *q,float *d,int *sum){
    float tmp[E];
    df_act32 a={n,q,d,sum};
    df_fwht64_f32(tmp,input,n);
    df_act32_quant(tmp,&a);
    return a;
}

static float dot(const byte *row,const df_act32 &a,const int8_t *table){
    float partial[32]={};
    for(int k=0;k<a.n/32;k++){
        const byte *p=row+84*(k/8);
        int sum=0;
        for(int j=0;j<32;j++){
            int i=32*(k&7)+j;
            int id=p[12+i/4]+256*((p[76+i/32]>>((i/4)&7))&1);
            sum+=table[4*id+(i&3)]*a.q[k*32+j];
        }
        const float d=df_half_to_f32(uint16_t(p[0]+256*p[1]));
        partial[k%32]=std::fma(float(sum*p[4+(k&7)]),d*a.d[k],partial[k%32]);
    }
    return df_tree32(partial);
}

static void compare(const char *what,const Floats &ref,const Floats &got){
    for(size_t i=0;i<ref.size();i++) if(!std::isfinite(ref[i]) || memcmp(&ref[i],&got[i],4)){
        fprintf(stderr,"%s mismatch %zu %a %a\n",what,i,ref[i],got[i]);
        exit(4);
    }
}

static void cpu(const Vec &w,const Vec &down,const int8_t *book,const Floats &in,Floats &mid,Floats &out){
    for(int c=0;c<C;c++){
        int8_t q[E];
        float d[E/32];
        int sum[E/32];
        auto a=quantize(&in[c*E],E,q,d,sum);
        for(int r=0;r<F;r++){
            float g=dot(&w[672*r],a,book),u=dot(&w[672*(r+F)],a,book);
            mid[c*F+r]=df_silu1(g)*u;
        }
        a=quantize(&mid[c*F],F,q,d,sum);
        for(int r=0;r<E;r++) out[c*E+r]=dot(&down[168*r],a,book);
    }
}
static void check_capture(int type,const Floats &in,const Floats &mid){
    int n=type==1001?64:116;
    Vec gate(2*F*8*n);
    read_exact(gate.data(),gate.size());
    Floats actual(C*F);
    for(int c=0;c<C;c++){
        int8_t q[E];
        float d[E/32],g[2*F];
        int sum[E/32];
        auto a=quantize(&in[c*E],E,q,d,sum);
        df_int_matvec(type,gate.data(),E,2*F,&a,g);
        for(int r=0;r<F;r++) actual[c*F+r]=df_silu1(g[r])*g[F+r];
    }
    compare("stored GT1 vs tapped SwiGLU",mid,actual);
}
static void launch(CUmodule mod,const char *name,int threads,void **args){
    CUfunction fn;
    TRY(cuModuleGetFunction(&fn,mod,name));
    TRY(cuLaunchKernel(fn,threads/256,1,1,256,1,1,0,0,args,nullptr));
}

int main(int argc,char **argv){
    if(argc!=2) return 2;
    std::array<int8_t,2048> table;
    read_exact(table.data(),table.size());
    TRY(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    TRY(cuDeviceGet(&dev,0)); TRY(cuDevicePrimaryCtxRetain(&ctx,dev)); TRY(cuCtxSetCurrent(ctx));
    char name[256]={}; TRY(cuDeviceGetName(name,sizeof(name),dev));
    fprintf(stderr,"%s\n",name);
    CUmodule mod;
    TRY(cuModuleLoad(&mod,argv[1]));
    CUdeviceptr book=upload(table.data(),table.size()),q,packed,tmp,m,y;
    TRY(cuMemAlloc(&q,C*2560)); TRY(cuMemAlloc(&tmp,C*E*4));
    TRY(cuMemAlloc(&packed,32*2304)); TRY(cuMemAlloc(&m,C*F*4)); TRY(cuMemAlloc(&y,C*E*4));
    int layer=-1,expert,type,count=0;
    while(fread(&layer,sizeof(layer),1,stdin)==1){
        read_exact(&expert,4);
        read_exact(&type,4);
        if(type!=1001 && type!=1002) return 2;
        Floats in(C*E),capture(C*F),mid(C*F),out(C*E),gpu_mid(C*F),gpu_out(C*E);
        read_exact(in.data(),in.size()*4);
        read_exact(capture.data(),capture.size()*4);
        check_capture(type,in,capture);
        Vec gate(F*2*672),down(E*168);
        read_exact(gate.data(),gate.size());
        read_exact(down.data(),down.size());
        cpu(gate,down,table.data(),in,mid,out);
        CUdeviceptr x=upload(in.data(),in.size()*4),w=upload(gate.data(),gate.size()),z=upload(down.data(),down.size());
        for(int batch=0;batch<=1;batch++){
            auto input=batch?packed:q;
            TRY(cuMemsetD32(m,0x7fc00000,C*F)); TRY(cuMemsetD32(y,0x7fc00000,C*E));
            for(int phase=0;phase<=1;phase++){
                int n=phase?F:E;
                auto src=phase?m:x;
                void *args[]={&src,&tmp,&q,&n};
                launch(mod,"project_codes",C*n/2,args);
                if(batch){
                    void *pack[]={&q,&packed,&n};
                    launch(mod,"project_pack",n/2,pack);
                }
                if(!phase){
                    void *mul[]={&w,&input,&m,&book};
                    launch(mod,batch?"mid_batch":"mid_one",batch?F/8*32:C*F*32,mul);
                }else{
                    void *mul[]={&z,&input,&y,&book};
                    launch(mod,batch?"down_batch":"down_one",batch?E/16*32:C*E*32,mul);
                }
            }
            TRY(cuMemcpyDtoH(gpu_mid.data(),m,C*F*4)); TRY(cuMemcpyDtoH(gpu_out.data(),y,C*E*4));
            compare(batch?"mid batch":"mid one",mid,gpu_mid);
            compare(batch?"down batch":"down one",out,gpu_out);
        }
        for(auto p:{x,w,z}) TRY(cuMemFree(p));
        fprintf(stderr,"matched %d/%d\n",layer,expert);
        if(fwrite(out.data(),sizeof(float),out.size(),stdout)!=out.size()) return 5;
        count++;
    }
    for(auto p:{book,q,packed,tmp,m,y}) TRY(cuMemFree(p));
    TRY(cuModuleUnload(mod)); TRY(cuDevicePrimaryCtxRelease(dev));
    return count && !ferror(stdin) && !fflush(stdout)?0:2;
}
