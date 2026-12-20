// Offline only. The normal build has no dispatcher, timing or tuning state.
#include "tensor.cuh"
struct Choice {
    int batch,up,down;
    string label()const{return to_string(batch)+"/"+to_string(up)+"/"+to_string(down);}
};
static Choice active{};
static bool sweep_project(Matrix w,Activation a,float *y,int count){
    if(count%64 || (w.n!=F && w.k!=F))
        return tensor_linear(w,a,y,count);
    int tile=w.n==F?active.up:active.down;
    need(count<=128 && w.n%64==0 && !(uintptr_t(w.codes)&15),"sweep shape");
    if(tile<0)return false; // direct DP4A control
    if(tile==0)tensor_project<4><<<dim3(w.n/32,count/32),128>>>(w,a,y,count);
    else if(tile==32)tensor_tile::project<32><<<dim3(w.n/32,count/64),256>>>(w,a,y,count);
    else if(tile==64)tensor_tile::project<64><<<dim3(w.n/64,count/64),256>>>(w,a,y,count);
    else throw runtime_error("unknown tile");
    return true;
}
// Compile a separate driver against the same forward pass. Only redirect the
// projection call inside Net. Never change the production executable on disk.
#define main glimmer_cli
#define tensor_linear sweep_project
#include "main.cu"
#undef tensor_linear
#undef main

static vector<int> prompt(int n,const string& expected){
    string line;
    need(bool(getline(cin,line)),"missing input");
    istringstream src(line);
    string id;vector<int> ids;
    while(src>>id){need(int(ids.size())<n,"prompt too long");ids.push_back(number(id,0,V-1));}
    need(int(ids.size())==n && sha(ids.data(),n*4)==expected,"prompt pin");
    return ids;
}

struct Result { string digest; int top; double seconds; };
static Result probe(Net &net,const vector<int>& ids,Choice c,bool all){
    active=c;
    net.opt.all=all;
    CU(cudaMemset(net.err,0,4));
    vector<float> out(size_t(all?ids.size():1)*V);
    CU(cudaDeviceSynchronize());
    double start=now();
    for(int i=0;i<int(ids.size());i+=c.batch){
        int b=min(c.batch,int(ids.size())-i);
        bool last=i+b==int(ids.size());
        net.step(ids.data()+i,i,b,last);
        if(all||last)CU(cudaMemcpy(out.data()+(all?i*V:0),net.logits,
                                   size_t(all?b:1)*V*4,cudaMemcpyDeviceToHost));
    }
    int error;
    CU(cudaMemcpy(&error,net.err,4,cudaMemcpyDeviceToHost));
    need(!error,"nonfinite");
    auto it=out.end()-V;
    int top=int(max_element(it,out.end())-it);
    auto digest=sha(out.data(),out.size()*4);
    return {digest,top,now()-start};
}
static bool match(const Result &a,const Result &b){
    return a.digest==b.digest && a.top==b.top;
}

int main(int argc,char**argv)try{
    need(argc==2,"sweep MODEL < fixed.ids");
    auto bus=prompt(177,"965999a878dfb4b16b3c8fd4be5d0a883b1e7dc3fad300ae2803e6660354329d");
    auto archive=prompt(3841,"74d1ff1a063a0a64ba3f3f79501de62d8c5638d3f5918b92f661a256a774a572");
    vector<int> short_run(archive.begin(),archive.begin()+512);
    cudaDeviceProp prop{};CU(cudaGetDeviceProperties(&prop,0));
    cout<<"device="<<prop.name<<"  batch/up/down  0=unstaged  negative=DP4A"<<endl;
    Options opt;opt.root=argv[1];opt.batch=128;opt.ctx=4096;opt.all=true;
    Net net(opt);
    Choice control={64,-1,-1};
    auto gold=probe(net,bus,control,true);
    auto timing_gold=probe(net,short_run,control,false);
    Result mutated=gold;
    mutated.digest[0]=mutated.digest[0]=='0'?'1':'0';
    need(!match(gold,mutated),"digest rejection broken");
    cout<<"control words="<<177*V<<" sha="<<gold.digest<<" short_sha="<<timing_gold.digest<<endl;
    struct Record{Choice c;vector<double> times;bool ok=true;};
    vector<Record> list;
    for(int b:{64,128}){
        for(auto [u,d]:{pair{0,0},pair{32,32},pair{64,64},pair{32,64},pair{64,32}}){
            Choice c{b,u,d};
            auto r=probe(net,bus,c,true);
            if(!match(gold,r)){cout<<"REJECT "<<c.label()<<" bus "<<r.digest<<endl;continue;}
            auto check=probe(net,short_run,c,false);
            if(!match(timing_gold,check)){cout<<"REJECT "<<c.label()<<" short "<<check.digest<<endl;continue;}
            cout<<"eligible "<<c.label()<<endl;
            list.push_back({c,{}});
        }
    }
    // Rotate the starting point and reverse each paired pass.
    for(int pass=0;pass<6;pass++){
        for(int i=0;i<int(list.size());i++){
            auto &row=list[((pass/2)*3+(pass%2?list.size()-1-i:i))%list.size()];
            if(!row.ok)continue;
            auto r=probe(net,short_run,row.c,false);
            if(!match(timing_gold,r)){
                row.ok=false;cout<<"REJECT "<<row.c.label()<<" timed "<<r.digest<<endl;continue;
            }
            row.times.push_back(r.seconds);
            cout<<"sample "<<pass<<" "<<row.c.label()<<" "<<r.seconds<<endl;
        }
    }
    vector<pair<double,Choice>> ranked;
    for(auto &row:list){
        if(!row.ok||row.times.size()!=6)continue;
        auto t=row.times;
        sort(t.begin(),t.end());
        double median=(t[2]+t[3])*0.5;
        cout<<"median "<<row.c.label()<<" tps="<<512/median<<" min="<<512/t.back()
            <<" max="<<512/t.front()<<endl;
        ranked.push_back({median,row.c});
    }
    sort(ranked.begin(),ranked.end(),[](auto a,auto b){return a.first<b.first;});
    for(auto [seconds,c]:ranked){
        auto check=probe(net,archive,c,false);
        if(check.digest!="8c40c3ab4d13c490b1755a35133e48e1c75b881053224cc21fe0c89016f9da1b"){
            cout<<"REJECT "<<c.label()<<" archive "<<check.digest<<endl;continue;
        }
        cout<<"screened "<<c.label()<<" archive_sha="<<check.digest<<" archive_tps="<<3841/check.seconds<<endl;
        return 0;
    }
    throw runtime_error("no candidate passed");
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
