#include "read_k.cuh"

static unsigned rnd(){
    static unsigned state=40531;
    state=1664525u*state+1013904223u;
    return state;
}

static void cpu_mapping(){
    for(int trial=0;trial<256;trial++){
        float full[32]={},part[8][4]={};
        for(int i=0;i<128;i++){
            float a=(int(rnd()>>16)-32768)*0.00017f,b=(int(rnd()>>16)-32768)*0.00023f;
            full[i%32]=fmaf(a,b,full[i%32]);
            float &v=part[i%8][(i/8)%4];v=fmaf(a,b,v);
        }
        for(int d=16;d;d>>=1)for(int i=0;i<d;i++)full[i]+=full[i+d];
        float sub[8];
        for(int i=0;i<8;i++)sub[i]=(part[i][0]+part[i][2])+(part[i][1]+part[i][3]);
        for(int d=4;d;d>>=1)for(int i=0;i<d;i++)sub[i]+=sub[i+d];
        need(!memcmp(full,sub,sizeof(float)),"CPU reduction mismatch");
    }
    cout<<"PASS CPU reduction tree"<<endl;
}

// Check untouched cells as well as finite, causal scores.
__global__ void compare_k(const u32 *ref,const u32 *got,int n,int start,int stride,bool local,int *bad){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int npos=start+(i/stride)/32+1;
    bool valid=i%stride<(local?min(npos,WINDOW):npos);
    if(ref[i]!=got[i] || (valid ? (ref[i]&0x7f800000)==0x7f800000 : ref[i]!=0xffffffffu))
        atomicMin(bad,i);
}

int main(int argc,char **argv)try{
    cpu_mapping();
    if(argc==2 && string(argv[1])=="--cpu")return 0;
    int reps=argc>1?stoi(argv[1]):3;
    need(argc<=2 && reps>=1 && reps<=100,"read_k_test [repetitions|--cpu]");
    cudaDeviceProp dev{};CU(cudaGetDeviceProperties(&dev,0));
    cout<<dev.name<<" repeats="<<reps<<endl;
    constexpr int cap=131072;
    vector<Block4> host(cap*16);
    for(auto &b:host){
        b.s=__float2half_rn(float(1+(rnd()>>16))*0.000011f);
        b.o=__float2half_rn(float(int(rnd()>>16)-65535)*0.00021f);
        for(u8 &byte:b.bytes)byte=rnd()>>24;
    }
    vector<float> query(8*Q);
    for(float &v:query)v=(int(rnd()>>16)-32768)*0.00019f;
    Pool pool;
    Cache c{nullptr,pool.make<Block4>(host.size(),host.data()),cap};
    constexpr int slots=WINDOW+63;
    vector<u16> ring(slots*2*K);
    for(auto &b:ring)b=(rnd()&0x807f)|((115+rnd()%19)<<7);
    auto local=pool.make<u16>(ring.size(),ring.data());
    auto q=pool.make<float>(query.size(),query.data());
    auto ref=pool.make<float>(256*cap),got=pool.make<float>(256*cap);
    auto bad=pool.make<int>(1);
    cudaEvent_t begin,end;
    CU(cudaEventCreate(&begin));CU(cudaEventCreate(&end));
    int checks=0;
    auto test=[&](int tokens,int depth,int pad,bool measure){
        int rows=tokens*32,start=depth-tokens,stride=(c.local?min(WINDOW,depth):depth)+pad,n=rows*stride;
        int bytes=n*sizeof(float);
        auto run=[&](int mode){
            if(!mode)attention_scores<<<dim3((stride+7)/8,rows),256>>>(q,c,ref,start,stride);
            else if(mode==1)fast_scores(q,c,got,start,stride,rows);
            else if(c.local)
                read_ring_k<8><<<dim3((stride+31)/32,rows/8),256>>>(q,c.local,c.slots,got,start,stride);
            else read_global_k<8><<<dim3((depth+31)/32,rows/8),256>>>(q,c.global,got,start,stride);
        };
        CU(cudaMemset(ref,0xff,bytes));run(0);CU(cudaGetLastError());
        for(int mode:{1,2}){
            int i=n;
            CU(cudaMemset(got,0xff,bytes));run(mode);CU(cudaGetLastError());
            CU(cudaMemcpy(bad,&i,sizeof(i),cudaMemcpyHostToDevice));
            compare_k<<<(n+255)/256,256>>>((const u32*)ref,(const u32*)got,n,start,stride,c.local!=nullptr,bad);
            CU(cudaMemcpy(&i,bad,sizeof(i),cudaMemcpyDeviceToHost));
            if(i!=n){
                u32 a,b;
                CU(cudaMemcpy(&a,ref+i,4,cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(&b,got+i,4,cudaMemcpyDeviceToHost));
                cerr<<"B="<<tokens<<" depth="<<depth<<" mode="<<mode<<" row="<<i/stride
                    <<" pos="<<i%stride<<" direct=0x"<<hex<<a<<" tiled=0x"<<b<<dec<<endl;
                throw runtime_error("score or guard mismatch");
            }
            ++checks;
        }
        if(!measure)return;
        double us[3]={};
        for(int mode:{0,1,2,2,1,0}){
            run(mode);
            CU(cudaEventRecord(begin));
            for(int i=0;i<reps;i++)run(mode);
            CU(cudaEventRecord(end));CU(cudaEventSynchronize(end));
            float ms;CU(cudaEventElapsedTime(&ms,begin,end));
            us[mode]+=500.*ms/reps;
        }
        cout<<fixed<<setprecision(2)<<(c.local?"ring ":"global ")<<"PASS B="<<tokens<<" depth="<<depth
            <<" baseline_us="<<us[0]<<" fast_us="<<us[1]<<" speedup="<<us[0]/us[1]
            <<" alt8_us="<<us[2]<<endl;
    };
    for(int depth:{8,31,32,33,39,127,128,129})test(8,depth,7,false);
    for(int t=1;t<=8;t++)test(t,991+t,77-t,false);
    for(int depth:{1024,4096,16384,32768,65536,131072})
        for(int t:{1,8})test(t,depth,0,true);
    c={local,nullptr,slots};
    for(int t=1;t<=8;t++)test(t,991+t,77-t,false);
    for(int depth:{1024,2048,2051,slots+5,16384,131072})
        for(int t:{1,8})test(t,depth,0,true);
    CU(cudaEventDestroy(begin));CU(cudaEventDestroy(end));
    cout<<"PASS "<<checks<<" bitwise score and guard comparisons"<<endl;
    return 0;
}catch(const exception &e){cerr<<e.what()<<endl;return 1;}
