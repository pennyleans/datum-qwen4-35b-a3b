#include "projection.cuh"
int main(int argc,char **argv)try{
    need(argc==2,"bench WEIGHTS");
    Source src(argv[1]);
    Matrix host=readmat(src,"model.language_model.layers.0.mlp.down_proj",E,F);
    Pool p;
    auto w=upload(p,host,false);
    auto wp=upload(p,host,true);
    const int batch=32;
    auto x=p.make<float>(F*batch);
    vector<float> in(F*batch);
    for(size_t i=0;i<in.size();i++)in[i]=((int)((i*0x9e3779b9u+(i>>5)*91u)%255)-127)*0.00390625f;
    CU(cudaMemcpy(x,in.data(),in.size()*4,cudaMemcpyHostToDevice));
    auto err=p.make<int>(1);CU(cudaMemset(err,0,4));
    Activation a(p,batch);
    a8<<<batch,256>>>(x,a,F,err);
    float* out=p.make<float>(E*batch);
    for(int b:{1,8,32}){
        for(bool bf16:{false,true}){
            string ref;
            for(int run=0;run<4;run++){
                bool pack=run==1||run==2;
                auto mat=pack?wp:w;
                auto go=[&]{linear(mat,a,out,b,pack,bf16);};
                go();CU(cudaDeviceSynchronize());
                auto start=now();int n=bf16?6:48;
                for(int i=0;i<n;i++)go();
                CU(cudaDeviceSynchronize());double us=(now()-start)*1e6/n;
                vector<float> y(b*E);CU(cudaMemcpy(y.data(),out,b*E*4,cudaMemcpyDeviceToHost));
                auto dig=sha(y.data(),b*E*4);
                if(run==0)ref=dig;
                need(dig==ref,"layout mismatch");
                cout<<b<<" "<<(bf16?"bf16":"a8")<<" "<<(pack?"interleave":"plain")<<" "<<us<<" "<<dig<<endl;
            }
        }
    }
    int code;CU(cudaMemcpy(&code,err,4,cudaMemcpyDeviceToHost));need(!code,"bad values");
    return 0;
}catch(exception& e){cerr<<e.what()<<endl;return 1;}
