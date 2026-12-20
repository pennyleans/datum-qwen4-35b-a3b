// Time only the target forward pass. There is no drafter in this test.
#define GLIMMER_PREFIX_TEST
#include "prefix.cu"
#include <algorithm>

static vector<int> row_ids(const string& file,int index){
    ifstream f(file);string line;
    for(int i=0;i<=index;i++)need(bool(getline(f,line)),"missing row");
    istringstream stream(line);vector<int> ids;string word;
    while(stream>>word)ids.push_back(number(word,0,V-1));
    need(!ids.empty(),"empty row");
    return ids;
}

static void probe(Net &net,const string& file,const vector<int>& input,const vector<int>& answer){
    using namespace prefix;
    constexpr int count=32;
    int n=input.size();
    need(answer.size()>count && n+count<=net.opt.ctx,"probe length");
    need(restore(net,input,file)==n,"wrong boundary");
    vector<float> ref(V*count),out(V*count);
    auto next=[](const float *p){return int(max_element(p,p+V)-p);};
    CU(cudaMemcpy(out.data(),net.logits,V*4,cudaMemcpyDeviceToHost));
    need(next(out.data())==answer.front(),"initial choice");
    // We rewrite the same 32 slots. The local ring holds the preceding
    // WINDOW-1 entries and the entire tile, so no reset is needed.
    for(int i=0;i<count;i++){
        net.step(answer.data()+i,n+i,1,true);
        status(net);
        CU(cudaMemcpy(ref.data()+i*V,net.logits,V*4,cudaMemcpyDeviceToHost));
        need(next(ref.data()+i*V)==answer[i+1],"changed choice");
    }
    vector<int> widths{1,2,4,8,16,32};
    vector<vector<double>> times(count+1);
    for(int round=0;round<6;round++){
        for(int b:widths){
            double start=now();
            net.step(answer.data(),n,b,true);
            status(net);
            double ms=(now()-start)*1e3;
            CU(cudaMemcpy(out.data(),net.logits,b*V*4,cudaMemcpyDeviceToHost));
            need(!memcmp(ref.data(),out.data(),b*V*4),"changed target logits");
            if(round)times[b].push_back(ms);
        }
        reverse(widths.begin(),widths.end());
    }
    for(int b:widths){
        auto &t=times[b];
        sort(t.begin(),t.end());
        cout<<setprecision(8)<<"prefix="<<n<<" width="<<b<<" median_ms="<<t[2]
            <<" min_ms="<<t.front()<<" max_ms="<<t.back()<<" break_even_tokens="<<t[2]/times[1][2]
            <<" target_only_tps="<<b*1e3/t[2]<<" exact=1"<<endl;
    }
}

int main(int argc,char **argv)try{
    need(argc==6,"verify_cost MODEL PROMPTS ANSWERS 4K.gkv 128K.gkv");
    Options opt;opt.root=argv[1];opt.batch=32;opt.ctx=131072;opt.all=true;
    Net net(opt);
    for(int i:{1,3})probe(net,argv[i==1?4:5],row_ids(argv[2],i),row_ids(argv[3],i));
    return 0;
}catch(const exception& e){cerr<<"verify_cost: "<<e.what()<<endl;return 1;}
