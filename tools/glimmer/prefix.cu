// Standalone prefix verification driver. No diagnostic work in the ordinary executable.
#define main glimmer_cli
#include "main.cu"
#undef main
#include <cerrno>
#include <cstdio>
#include <cstddef>
#include <cmath>

namespace prefix {
namespace fs=std::filesystem;
static_assert(sizeof(int)==4 && sizeof(float)==4 && numeric_limits<float>::is_iec559);
static_assert(offsetof(Block4,s)==0 && offsetof(Block4,o)==2 && offsetof(Block4,bytes)==4);
static constexpr int cap=131072;
static constexpr size_t record=16*sizeof(Block4);
static string header(const vector<int>& ids,int n){
    need(n>0 && n<=cap && size_t(n)<=ids.size(),"prefix length");
    string h="GLIMKV01 A8-F32 G4-32 LBF16-2048 LE 52\n";
    for(const auto& f:files)h+=string(f.digest)+"\n";
    u32 k=n;
    h.append(reinterpret_cast<const char*>(&k),4);
    h+=sha(ids.data(),4*n);
    return h;
}

static size_t bytes(int n){
    return size_t(min(n,WINDOW))*39*2*K*sizeof(u16)+size_t(n)*13*record+V*sizeof(float);
}

// Serialize the live local window oldest first. Rebuild physical ring offsets
// from the destination batch size. Never persist untouched or stale slots.
template<class Copy> void blocks(Net& net,int n,Copy copy){
    for(auto& layer:net.layers){
        auto& c=layer.kv;
        if(c.local){
            int live=min(n,WINDOW),i=(n-live)%c.slots,a=min(live,c.slots-i);
            copy(c.local+i*2*K,size_t(a)*2*K*sizeof(u16));
            if(live>a)copy(c.local,size_t(live-a)*2*K*sizeof(u16));
        }else copy(c.global,size_t(n)*record);
    }
    copy(net.logits,V*sizeof(float));
}

static void status(Net& net){
    int error=0;
    CU(cudaMemcpy(&error,net.err,4,cudaMemcpyDeviceToHost));
    need(!error,"non-finite intermediate");
}

static void save(Net& net,const vector<int>& ids,const fs::path& dir){
    double begin=now();
    int n=ids.size();
    string h=header(ids,n);
    vector<u8> buffer(h.size()+bytes(n));
    memcpy(buffer.data(),h.data(),h.size());
    size_t cur=h.size();
    blocks(net,n,[&](void *p,size_t z){
        need(z<=buffer.size()-cur,"save size");
        CU(cudaMemcpy(buffer.data()+cur,p,z,cudaMemcpyDeviceToHost));cur+=z;
    });
    need(cur==buffer.size(),"save length");
    string digest=sha(buffer.data(),cur);
    fs::path path=dir/(digest+".gkv");
    // Exclusive create. A partial file is rejected by the length and hash checks.
    int fd=open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    need(fd>=0,"new snapshot file required");
    size_t i=0;
    while(i<cur){
        auto wrote=write(fd,buffer.data()+i,cur-i);
        if(wrote<0&&errno==EINTR)continue;
        if(wrote<=0)break;
        i+=size_t(wrote);
    }
    int rc=close(fd);
    if(i!=cur || rc){unlink(path.c_str());throw runtime_error("write snapshot");}
    cerr<<"saved="<<digest<<" bytes="<<cur<<" save_s="<<now()-begin<<"\n";
}

static int verify(const vector<u8>& buffer,const vector<int>& ids,const string& expected){
    size_t len=buffer.size(),hs=header(ids,1).size();
    need(len>=hs+bytes(1),"short header or empty prefix");
    need(expected==sha(buffer.data(),len),"snapshot digest");
    u32 n=0;memcpy(&n,buffer.data()+hs-sizeof(n)-64,4);
    need(n>0&&n<=ids.size()&&n<=cap&&len==hs+bytes(n),"snapshot bounds");
    auto h=header(ids,n);
    need(h.size()==hs&&!memcmp(buffer.data(),h.data(),hs),"wrong edition, model or prefix");
    return int(n);
}

static int restore(Net& net,const vector<int>& ids,const fs::path& path){
    ifstream f(path,ios::binary|ios::ate);
    need(f.good() && path.extension()==".gkv","expected .gkv file");
    size_t len=f.tellg(),hs=header(ids,1).size();
    need(len>=hs+bytes(1)&&len<=hs+bytes(min(int(ids.size()),cap)),"snapshot size");
    vector<u8> buffer(len);
    f.seekg(0);f.read((char*)buffer.data(),len);
    need(f.good()&&f.peek()==EOF,"truncated or trailing data");
    int n=verify(buffer,ids,path.stem().string());
    size_t cur=hs;
    blocks(net,n,[&](void *p,size_t z){
        need(z<=len-cur,"restore size");
        CU(cudaMemcpy(p,buffer.data()+cur,z,cudaMemcpyHostToDevice));cur+=z;
    });
    need(cur==len,"restore length");
    return n;
}

struct Pick { int first,second; float margin; };
static Pick rank2(const vector<float>& y){
    int a=-1,b=-1;
    for(int i=0;i<int(y.size());i++){
        if(!isfinite(y[i]))throw runtime_error("non-finite logit");
        if(a<0 || y[i]>y[a]){b=a;a=i;}
        else if(b<0 || y[i]>y[b])b=i;
    }
    need(b>=0,"no runner up");
    return {a,b,y[a]-y[b]};
}

static void one(Net &net,const vector<int>& in,const string& mode,const string& path){
    need(!in.empty() && in.size()+net.opt.limit-1<=size_t(net.opt.ctx),"context overflow");
    CU(cudaMemset(net.err,0,4));
    vector<float> last(V);
    vector<int> out;
    vector<Pick> picks;
    const double t0=now();
    int offset=mode=="restore"?restore(net,in,path):0,pos=offset;
    double loaded=now();
    while(pos<int(in.size())){
        int b=min(net.opt.batch,int(in.size())-pos);
        net.step(in.data()+pos,pos,b,pos+b==int(in.size()));
        pos+=b;
        if(pos%8192==0 || pos==int(in.size())){
            status(net);cerr<<"read="<<pos<<" elapsed="<<now()-loaded<<endl;
        }
    }
    status(net);
    double start=now();
    if(mode=="save")save(net,in,path);
    double generated=now(),first=0;
    string digest;
    for(int j=0;j<net.opt.limit;j++){
        if(j){net.step(&out.back(),pos++,1,true);status(net);}
        CU(cudaMemcpy(last.data(),net.logits,V*4,cudaMemcpyDeviceToHost));
        auto pick=rank2(last);
        picks.push_back(pick);out.push_back(pick.first);
        if(!j){digest=sha(last.data(),V*4);first=now();}
        if(!net.opt.force&&(pick.first==200001||pick.first==200008))break;
    }
    double end=now();
    int best=0;
    for(int j=0;j<int(out.size());j++){
        if(picks[j].margin<picks[best].margin)best=j;
        cout<<(j?" ":"")<<out[j];
    }
    cout<<endl;
    auto m=picks[best];
    cerr<<setprecision(9)<<"input="<<in.size()<<" restored="<<offset<<" suffix="<<in.size()-offset
        <<" restore_s="<<(offset?loaded-t0:0)<<" suffix_s="<<start-loaded<<" first_s="<<first-t0
        <<" generated="<<out.size()<<" decode_s="<<end-first<<" audit_s="<<end-generated
        <<" prompt_sha="<<sha(in.data(),in.size()*4)<<" logits_sha="<<digest<<" output_sha="<<sha(out.data(),out.size()*4)
        <<" min_step="<<best<<" top="<<m.first<<" runner="<<m.second<<" margin="<<m.margin<<"\n";
    cerr<<"margins";
    for(auto p:picks)cerr<<" "<<p.margin;
    cerr<<endl;
}
}

#ifndef GLIMMER_PREFIX_TEST
int main(int argc,char**argv)try{
    using namespace prefix;
    u32 endian=1;need(*(u8*)&endian==1,"little-endian runtime required");
    need(argc>=3,"prefix save DIR | restore HASH.gkv | cold - [options]");
    string mode=argv[1],path=argv[2];
    need(mode=="save"||mode=="restore"||mode=="cold","mode");
    auto opt=parse(argc-2,argv+2);
    need(opt.ctx<=cap && opt.layers==L && opt.trace.empty()&&!opt.all&&!opt.exact&&!opt.packed,"requires grouped A8 and plain weights");
    cudaDeviceProp gpu{};CU(cudaGetDeviceProperties(&gpu,0));
    cerr<<"device="<<gpu.name<<" ctx="<<opt.ctx<<" batch="<<opt.batch<<" mode="<<mode<<endl;
    string line;unique_ptr<Net> net;
    while(getline(cin,line)){
        istringstream stream(line);
        string word;vector<int> ids;
        while(stream>>word){need(ids.size()<size_t(opt.ctx),"input length");ids.push_back(number(word,0,V-1));}
        need(!ids.empty()&&ids.size()+opt.limit-1<=size_t(opt.ctx),"empty input or context overflow");
        if(!net)net=make_unique<Net>(opt);
        one(*net,ids,mode,path);
    }
    need(net!=nullptr,"request required");
    return 0;
}catch(const exception &e){cerr<<"prefix: "<<e.what()<<endl;return 1;}
#endif
