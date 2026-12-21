// Resident, serialized token driver. The only reusable boundaries are fully
// ingested input prefixes. Generated rows never enter a saved checkpoint.
#define GLIMMER_WORKER
#include "draft.cu"
#include <poll.h>

namespace draft {
struct Saved {
    unique_ptr<Pool> pool;
    vector<int> prefix;
    u8 *storage=nullptr;
    size_t capacity=0;
    unsigned age=0;
    void reserve(Net& net,size_t n){
        // Round only the growing global cache. Never reserve a long conversation
        // for the short system prompt or the transient title request.
        size_t bytes=V*sizeof(float)+5*min(n,size_t(R))*2*H*sizeof(float);
        for(auto &l:net.layers){
            auto &c=l.kv;
            bytes+=c.local?min(n,size_t(c.slots))*2*K*sizeof(u16):n*16*sizeof(Block4);
        }
        if(bytes<=capacity)return;
        capacity=(bytes+(8<<20)-1)&~size_t((8<<20)-1);
        pool=make_unique<Pool>();
        storage=pool->make<u8>(capacity);
    }
    bool fits(const vector<int>& x)const{
        return prefix.size() && prefix.size()<=x.size() && equal(prefix.begin(),prefix.end(),x.begin());
    }
    void transfer(Net& net,Assistant& a,bool save){
        size_t p=0,n=prefix.size();
        if(save)reserve(net,n);
        auto region=[&](void *live,size_t bytes){
            need(p+bytes<=capacity,"prefix storage");
            void *copy=storage+p;
            CU(cudaMemcpyAsync(save?copy:live,save?live:copy,bytes,cudaMemcpyDeviceToDevice));
            p+=bytes;
        };
        for(auto& l:net.layers){
            auto &c=l.kv;
            if(c.local)region(c.local,min(n,size_t(c.slots))*2*K*sizeof(u16));
            else region(c.global,n*16*sizeof(Block4));
        }
        for(auto& l:a.layers)region(l.cache,min(n,size_t(R))*2*H*sizeof(float));
        region(net.logits,V*sizeof(float));
        if(!save)a.seen=net.first_feature=net.feature_start=int(n);
    }
};

bool interrupted(){
    // The controller never pipelines requests. A queued line cancels this one.
    pollfd fd{STDIN_FILENO,POLLIN,0};
    return poll(&fd,1,0)>0;
}
// Opt-in for branch_pilot.py only: the first position's top logits and the
// log-sum-exp of the full row, read from the same host copy that is hashed.
const int branch_topk=[]{const char* s=getenv("DATUM_BRANCH_TOPK");return s?max(0,min(64,atoi(s))):0;}();
void branch_top(const vector<float>& row){
    vector<int> id(row.size());
    for(int i=0;i<int(id.size());i++)id[i]=i;
    partial_sort(id.begin(),id.begin()+branch_topk,id.end(),[&](int a,int b){
        return row[a]>row[b]||(row[a]==row[b]&&a<b);});
    double m=row[id[0]],s=0;
    for(float x:row)s+=exp(double(x)-m);
    cout<<"top "<<setprecision(17)<<m+log(s);
    for(int i=0;i<branch_topk;i++)cout<<' '<<id[i]<<':'<<setprecision(9)<<row[id[i]];
    cout<<endl;
}
struct Engine {
    Net net;
    Assistant a;
    vector<unique_ptr<Saved>> slots;
    unsigned tick=0;
    Engine(Options opt,const char* root):net(opt),a(net,root){
        for(int i=0;i<3;i++)slots.push_back(make_unique<Saved>());
        size_t free,total;CU(cudaMemGetInfo(&free,&total));
        cerr<<"slots=3 free="<<free<<" dynamic=1"<<endl;
    }
    void run(const vector<int>& in,int limit,bool ordinary,bool cold){
        const int n=in.size();
        need(n && n+limit-1<=net.opt.ctx,"context limit");
        CU(cudaMemset(net.err,0,4));
        double start=now();
        net.opt.all=false;
        Saved *best=nullptr;
        if(!cold)for(auto &s:slots)if(s->fits(in)&&(!best||s->prefix.size()>best->prefix.size()))best=s.get();
        int reused=best?best->prefix.size():0,at=reused;
        if(best){best->transfer(net,a,false);best->age=++tick;}
        else a.begin(0);
        int sys=int(find(in.begin(),in.end(),200008)-in.begin())+1;
        // Keep the largest system/tool prefix through short auxiliary requests.
        bool keep=!cold&&!at&&sys<n&&sys>=int(slots[0]->prefix.size());
        while(at<n){
            int end=keep?sys:n;
            if(end-at>=WINDOW)a.begin(end);
            while(at<end){
                if(interrupted()){cout<<"cancel"<<endl;return;}
                int b=min(net.opt.batch,end-at);
                net.step(in.data()+at,at,b,at+b==end);
                at+=b;
                if(at>a.seen)a.inject(at);
                if(at<end)cout<<"progress"<<endl;
            }
            status(net);
            if(!cold){
                int index=0;
                if(!keep){
                    index=slots[1]->age<=slots[2]->age?1:2;
                    if(best&&best!=slots[0].get())index=best==slots[1].get()?1:2;
                }
                auto &s=*slots[index];
                s.prefix.assign(in.begin(),in.begin()+end);
                s.transfer(net,a,true);s.age=++tick;
            }
            keep=false;
        }
        vector<float> row(V);
        CU(cudaMemcpy(row.data(),net.logits,V*4,cudaMemcpyDeviceToHost));
        status(net);
        vector<int> out{int(max_element(row.begin(),row.end())-row.begin())};
        string digest=sha(row.data(),V*4);
        if(branch_topk)branch_top(row);
        double first=now();
        cout<<"ids "<<out[0]<<endl;
        int rounds=0,accepted=0,tried=0;
        double draft_s=0,verify_s=0;
        net.opt.all=true;
        while(int(out.size())<limit&&!terminal(out.back())){
            if(interrupted()){cout<<"cancel"<<endl;return;}
            int pos=n+int(out.size())-1,b=ordinary?1:min(B,limit-int(out.size()));
            need(b<=B,"verification rows");
            int block[B]={out.back()};
            Pair preds[B];
            double t=now();
            if(!ordinary)a.propose(pos,out.back(),block);
            else net.first_feature=net.opt.ctx;
            double v=now();
            net.step(block,pos,b,true);
            a.rank<1>(net.logits,b);
            CU(cudaMemcpy(preds,a.choices,b*sizeof(Pair),cudaMemcpyDeviceToHost));
            status(net);
            draft_s+=v-t;verify_s+=now()-v;rounds++;
            cout<<"ids";
            for(int i=0;i<b;i++){
                int id=preds[i].id;
                need(id>=0&&id<V,"target id");
                out.push_back(id);cout<<' '<<id;
                if(ordinary||i==B-1)break;
                tried++;
                if(id!=block[i+1])break;
                accepted++;
                if(terminal(id))break;
            }
            cout<<endl;
        }
        double end=now();
        cout<<setprecision(10)<<"done "<<reused<<" "<<first-start<<" "<<end-first
            <<" "<<rounds<<" "<<accepted<<" "<<tried<<" "<<(ordinary?0:rounds*(B-1))
            <<" "<<draft_s<<" "<<verify_s<<" "<<digest<<" "<<sha(out.data(),4*out.size())<<endl;
    }
};
}
int main(int argc,char** argv)try{
    need(argc==4,"worker MODEL ASSISTANT CONTEXT");
    Options opt;opt.root=argv[1];opt.ctx=number(argv[3],4096,131072);
    opt.batch=128;opt.all=true;
    draft::Engine engine(opt,argv[2]);
    cout<<"ready"<<endl;
    string line;
    while(getline(cin,line)){
        if(line=="!")continue;
        istringstream words(line);int limit,plain,cold;
        need(bool(words>>limit>>plain>>cold)&&limit>0&&limit<=opt.ctx,"worker options");
        vector<int> tokens;string word;
        while(words>>word)tokens.push_back(number(word,0,V-1));
        engine.run(tokens,limit,plain,cold);
    }
    return 0;
}catch(const exception& e){cerr<<"worker: "<<e.what()<<endl;return 1;}
