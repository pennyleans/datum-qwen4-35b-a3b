#include "tensor.cuh"

// Exercise the PTX fragment mapping on the CPU without initializing a device.
static void mapping(){
    unsigned seed=41;
    auto next=[&](){seed=1664525u*seed+1013904223u;return seed>>16;};
    int x[32][256],w[32][256];
    int4 act[32][16]={}; uint2 codes[32][16]={};
    for(int i=0;i<32;i++)for(int k=0;k<256;k++){
        x[i][k]=int(next()%255)-127;w[i][k]=next()%16;
        int4 &a=act[i][k/16];uint2 &b=codes[i][k/16];
        unsigned v=unsigned(x[i][k]&255)<<(8*(k%8/2));
        if(k%16<8){if(k%2)a.y|=v;else a.x|=v;b.x|=unsigned(w[i][k])<<(4*(k%8));}
        else{if(k%2)a.w|=v;else a.z|=v;b.y|=unsigned(w[i][k])<<(4*(k%8));}
    }
    for(int width:{2,4}){
        int seen[32][32]={};
        for(int slot=0;slot<2*width;slot++)for(int lane=0;lane<32;lane++)for(int d=0;d<4;d++){
            int t=16*(slot/width)+lane/4+8*(d/2);
            int row=8*(slot%width)+2*(lane%4)+d%2;
            int ref=0,got=0;
            for(int k=0;k<256;k++)ref+=x[t][k]*w[row][k];
            for(int k=0;k<4;k++)for(int c=0;c<4;c++){
                int4 a=act[t][4*k+c];uint2 q=codes[row][4*k+c];
                for(int pair=0;pair<2;pair++){
                    unsigned word=pair?q.y:q.x;
                    unsigned even=pair?a.z:a.x,odd=pair?a.w:a.y;
                    for(int h=0;h<4;h++){
                        got+=int(int8_t(even>>(8*h)))*int((word>>(8*h))&15);
                        got+=int(int8_t(odd>>(8*h)))*int((word>>(8*h+4))&15);
                    }
                }
            }
            need(ref==got && ++seen[t][row]==1,"CPU fragment mapping");
        }
        for(int i=0;i<32;i++)for(int j=0;j<width*8;j++)need(seen[i][j]==1,"missing output");
    }
    cout<<"PASS CPU fragment mapping (no CUDA execution)"<<endl;
}

static void compare(const Source &src,string name,int n,int k,int repeats){
    Pool p;
    Matrix w=upload(p,readmat(src,"model.language_model.layers.0."+name,n,k),false);
    constexpr int B=128;
    Activation a(p,B);
    vector<float> in(B*k);
    unsigned seed=9399;
    for(int t=0;t<B;t++)for(int c=0;c<k;c++){
        seed=1664525u*seed+1013904223u;
        float v=(int(seed>>16)-32768)*0x1p-15f;
        if(t==0)v=0;
        if(t==1)v=1;
        if(t==2)v=-1;
        in[t*k+c]=v*(1+t%7);
    }
    auto x=p.make<float>(in.size(),in.data());
    int zero=0;
    auto err=p.make<int>(1,&zero);
    a8<<<B,256>>>(x,a,k,err);
    auto y=p.make<float>(n*B);
    CU(cudaMemcpy(&zero,err,sizeof(zero),cudaMemcpyDeviceToHost));
    need(!zero,"a8 failed");
    need(!tensor_linear(w,a,y,1),"decode must fall back");
    cudaEvent_t start,stop;
    CU(cudaEventCreate(&start));CU(cudaEventCreate(&stop));
    for(int b:{16,31,32,33,64,128}){
        size_t bytes=size_t(b)*n*sizeof(float);
        auto run=[&](bool mma){
            if(!mma)linear(w,a,y,b,false,false);
            else if(!tensor_linear(w,a,y,b))throw runtime_error("unexpected fallback");
        };
        auto result=[&](bool mma){
            CU(cudaMemset(y,0xff,n*B*sizeof(float)));
            run(mma);CU(cudaGetLastError());
            vector<u32> out(n*B);
            CU(cudaMemcpy(out.data(),y,n*B*sizeof(float),cudaMemcpyDeviceToHost));
            for(size_t i=size_t(b)*n;i<out.size();++i)need(out[i]==0xffffffffu,"tail overwritten");
            out.resize(size_t(b)*n);
            return out;
        };
        auto ref=result(false),got=result(true);
        for(size_t i=0;i<ref.size();++i){
            if(ref[i]!=got[i]){
                cerr<<name<<" B="<<b<<" token="<<i/n<<" row="<<i%n<<" direct=0x"
                    <<hex<<ref[i]<<" tensor=0x"<<got[i]<<dec<<endl;
                throw runtime_error("tensor mismatch");
            }
            if((ref[i]&0x7f800000u)==0x7f800000u)throw runtime_error("nonfinite output");
        }
        cout<<name<<" B="<<b<<" PASS sha256="<<sha(ref.data(),bytes);
        if(b%32==0){
            double us[2]={};
            for(bool mma:{false,true,true,false}){
                run(mma);
                CU(cudaEventRecord(start));
                for(int i=0;i<repeats;i++)run(mma);
                CU(cudaEventRecord(stop));CU(cudaEventSynchronize(stop));
                float ms;CU(cudaEventElapsedTime(&ms,start,stop));
                us[mma]+=500.*ms/repeats;
            }
            cout<<fixed<<setprecision(2)<<" direct_us="<<us[0]<<" tensor_us="<<us[1]
                <<" speedup="<<us[0]/us[1];
        }
        cout<<endl;
    }
    CU(cudaEventDestroy(start));CU(cudaEventDestroy(stop));
}

int main(int argc,char **argv)try{
    need(argc==2||argc==3,"tensor_test --cpu | WEIGHTS [repeats]");
    mapping();
    if(string(argv[1])=="--cpu")return 0;
    int repeats=argc==3?stoi(argv[2]):8;
    need(repeats>0 && repeats<=1000,"expected repeats 1..1000");
    cudaDeviceProp prop{};CU(cudaGetDeviceProperties(&prop,0));
    cout<<prop.name<<" sm_"<<prop.major<<prop.minor<<" repeats="<<repeats<<endl;
    Source src(argv[1]);
    compare(src,"mlp.down_proj",E,F,repeats);
    compare(src,"mlp.gate_proj",F,E,repeats);
    compare(src,"self_attn.o_proj",E,Q,repeats);
    compare(src,"self_attn.k_proj",K,E,repeats);
    return 0;
}catch(const exception &e){cerr<<e.what()<<endl;return 1;}
