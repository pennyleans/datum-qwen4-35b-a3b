// Private, greedy DFlash-2 driver for Glimmer. Meta's trained INT4 proposal
// weights run with Datum A8 projections. Only the target chooses output IDs.
#define GLIMMER_DRAFT
#define main glimmer_cli
#include "main.cu"
#undef main
#include "draft_kernels.cuh"

namespace draft {
struct Weights {
    u8 *data;
    unordered_map<string,Entry> tensors;
    Weights(Pool &pool,const string &root){
        static const Entry layout[]={
#include "draft_layout.inc"
        };
        static_assert(size(layout)==153);
        constexpr size_t bytes=1750416504;
        string file=root+"/model.safetensors";
        ifstream f(file,ios::binary|ios::ate);
        need(f&&f.tellg()==streamoff(bytes),"assistant size");
        f.seekg(0);
        size_t pad=(128-layout[0].off%128)%128;
        data=pool.make<u8>(bytes+pad)+pad;
        unique_ptr<evp_md_ctx_st,decltype(&EVP_MD_CTX_free)> h(EVP_MD_CTX_new(),EVP_MD_CTX_free);
        need(h&&EVP_DigestInit_ex(h.get(),EVP_sha256(),nullptr)==1,"assistant init");
        vector<u8> part(16<<20);
        for(size_t i=0;i<bytes;i+=part.size()){
            size_t n=min(bytes-i,part.size());
            need(bool(f.read((char*)part.data(),n)),"short assistant");
            need(EVP_DigestUpdate(h.get(),part.data(),n)==1,"assistant digest");
            CU(cudaMemcpy(data+i,part.data(),n,cudaMemcpyHostToDevice));
        }
        u8 digest[32];unsigned len=0;
        need(EVP_DigestFinal_ex(h.get(),digest,&len)==1&&len==32&&
             hex_digest(digest)=="65247c973f2469b9766c89d3792a57f58977aef0231b0509dab86810ba5d962e",
             "wrong DFlash-2 model");
        for(auto &t:layout){
            need(t.off<=bytes&&t.bytes<=bytes-t.off&&!(uintptr_t(data+t.off)&127),"assistant offset");
            need(tensors.emplace(t.name,t).second,"assistant duplicate");
        }
    }
    template<class T>const T* tensor(const string& name,int n,int k=1)const{
        auto &t=tensors.at(name);
        need(t.n==n&&t.k==k&&t.bytes==size_t(n)*k*sizeof(T),"assistant shape "+name);
        return (const T*)(data+t.off);
    }
};
struct Mix {const u16 *base,*delta;};
struct Block {
    Matrix q,k,v,o,gate,up,down;
    const u16 *pre,*post,*wq,*wk;
    Mix att,ff;
    float *cache;
};

struct Assistant {
    Net &target;
    Pool pool;
    Weights w;
    int batch;
    Activation act;
    Matrix fc;
    const u16 *hidden,*last,*pred,*succ,*proj;
    vector<Block> layers;
    float *x,*m,*z,*q,*k,*v,*coef,*up,*g,*logits,*ctx,*scores,*gates;
    Pair *partial,*choices;
    int *ids;
    float2 *angles;
    vector<float2> host;
    int seen=0;
    Assistant(Net& net,const string& root):target(net),w(pool,root),batch(net.opt.batch),act(pool,batch*2){
        auto buf=[&](int n){return pool.make<float>(n);};
        auto weight=[&](string name,int n=E,int k=1){return w.tensor<u16>(name+".weight",n,k);};
        fc=readmat(w,"fc",E,T);
        hidden=weight("hidden_norm");last=weight("norm");
        pred=w.tensor<u16>("candidate_selector.predecessor_codebook",V,256);
        succ=w.tensor<u16>("candidate_selector.successor_codebook",V,256);
        proj=weight("candidate_selector.hidden_projection",256,E);
        for(int i=0;i<5;i++){
            string base="layers."+to_string(i)+".",sa=base+"self_attn.",ff=base+"mlp.";
            auto mix=[&](string name){return Mix{w.tensor<u16>(name+".base_kernel",2,2*E),
                                                weight(name+".kernel_projection",4*G,E)};};
            layers.push_back({readmat(w,sa+"q_proj",Q,E),readmat(w,sa+"k_proj",H,E),
                readmat(w,sa+"v_proj",H,E),readmat(w,sa+"o_proj",E,Q),
                readmat(w,ff+"gate_proj",F,E),readmat(w,ff+"up_proj",F,E),readmat(w,ff+"down_proj",E,F),
                weight(base+"input_layernorm"),weight(base+"post_attention_layernorm"),
                weight(sa+"q_norm",D),weight(sa+"k_norm",D),mix(base+"attention_conv"),
                mix(base+"mlp_conv"),buf(R*2*H)});
        }
#ifdef GLIMMER_WORKER
        // The resident worker injects each tile before reusing this buffer.
        target.features=buf(batch*T);
#else
        target.features=buf(WINDOW*T);
#endif
        x=buf(B*E);m=buf(B*E);z=buf(B*E);q=buf(B*Q);k=buf(batch*H);v=buf(batch*H);
        ctx=buf(batch*E);coef=buf(B*4*G);up=buf(B*F);g=buf(B*F);
        logits=buf(B*V);scores=buf(B*S*S);gates=buf(B*256);
        partial=pool.make<Pair>(B*parts*S);choices=pool.make<Pair>(B*S);
        ids=pool.make<int>(B);angles=pool.make<float2>(batch*64);host.resize(batch*64);
    }
    ~Assistant(){target.features=nullptr;}
    void begin(int n){
        seen=target.first_feature=target.feature_start=max(0,n-WINDOW);
    }
    void trig(int start,int b){
        static const float freqs[64]={
#include "freq.inc"
        };
        for(int i=0;i<b*64;i++)
            need(!df_sincos((start+i/64)*freqs[i%64],&host[i].x,&host[i].y),"draft rotation");
        CU(cudaMemcpy(angles,host.data(),size_t(b)*64*sizeof(float2),cudaMemcpyHostToDevice));
    }
    void pack(const float *p,int n,int width=E){a8<<<n,256>>>(p,act,width,target.err);}
    void mat(Matrix a,float *p,int b=B){
        if(!tensor_linear(a,act,p,b))linear(a,act,p,b,false,false);
    }
    void inject(int end){
        while(seen<end){
            int count=min(batch,end-seen);
            need(seen>=target.feature_start && seen+count<=target.feature_start+WINDOW,"feature bounds");
            pack(target.features+(seen-target.feature_start)*T,count,T);
            mat(fc,ctx,count);norm<<<count,256>>>(ctx,ctx,hidden,1e-5f,false,false,target.err);
            pack(ctx,count);
            trig(seen,count);
            for(auto &l:layers){
                mat(l.k,k,count);mat(l.v,v,count);
                rotate<<<dim3(8,count),D>>>(nullptr,k,v,angles,nullptr,l.wk,l.cache,seen);
            }
            seen+=count;
        }
        target.feature_start=end;
    }
    template<int N>void rank(const float *p,int b){
        top<N,true><<<dim3(parts,b),256>>>(p,nullptr,partial);
        top<N,false><<<dim3(1,b),256>>>(nullptr,partial,choices);
    }
    void prep(const u16 *weight,Mix a){
        norm<<<B,256>>>(x,m,weight,1e-5f,false,false,target.err);
        dense<<<4*G/8,256>>>(m,a.delta,coef,4*G);
        conv<<<B*E/256,256>>>(m,a.base,coef,z,0);
        pack(z,B);
    }
    void finish(Mix a){conv<<<B*E/256,256>>>(m,a.base,coef,x,1);}
    void propose(int pos,int anchor,int *block){
        inject(pos);
        fill(block,block+B,201818);block[0]=anchor;
        CU(cudaMemcpy(ids,block,B*4,cudaMemcpyHostToDevice));
        lookup<<<dim3(E/256,B),256>>>(target.embed,ids,x);
        trig(pos,B);
        for(auto &l:layers){
            prep(l.pre,l.att);
            mat(l.q,q);mat(l.k,k);mat(l.v,v);
            rotate<<<dim3(40,B),D>>>(q,k,v,angles,l.wq,l.wk,l.cache,pos);
            attend<<<32*B,256>>>(m,q,l.cache,pos);
            pack(m,B,Q);mat(l.o,m);finish(l.att);
            prep(l.post,l.ff);
            mat(l.gate,g);mat(l.up,up);
            gate<<<B*F/256,256>>>(up,g,B*F,true);
            pack(up,B,F);mat(l.down,m);finish(l.ff);
        }
        norm<<<B,256>>>(x,m,last,1e-5f,false,false,target.err);
        pack(m,B);mat(target.head,logits);
        dense<<<32,256>>>(m,proj,gates,256);
        rank<S>(logits,B);
        edges<<<B-1,S*32>>>(choices,gates,pred,succ,anchor,scores);
        walk<<<1,1>>>(choices,scores,anchor,ids);
        CU(cudaMemcpy(block,ids,B*4,cudaMemcpyDeviceToHost));
        CU(cudaGetLastError());
    }
};
} // namespace draft

namespace draft {
static void status(Net& net){
    int err=0;CU(cudaMemcpy(&err,net.err,4,cudaMemcpyDeviceToHost));
    need(!err,"nonfinite computation "+to_string(err));
}

struct Checkpoint {
    Net& net;
    Pool pool;
    struct Region {void *ptr,*copy;size_t size;};
    vector<Region> regions;
    void capture(void *p,size_t bytes){
        auto tmp=pool.make<u8>(bytes);
        CU(cudaMemcpy(tmp,p,bytes,cudaMemcpyDeviceToDevice));
        regions.push_back({p,tmp,bytes});
    }
    Checkpoint(Net &net,int n):net(net){
        for(auto &layer:net.layers){
            auto &c=layer.kv;
            if(c.local)capture(c.local,size_t(min(n,c.slots))*2*K*sizeof(u16));
        }
        capture(net.features,size_t(min(WINDOW,n))*T*sizeof(float));
        CU(cudaDeviceSynchronize());
    }
    void restore(){
        // Global rows before the boundary are never overwritten.
        for(auto r:regions)CU(cudaMemcpy(r.ptr,r.copy,r.size,cudaMemcpyDeviceToDevice));
        CU(cudaMemset(net.err,0,4));
        CU(cudaDeviceSynchronize());
    }
};

static bool terminal(int t){return t==200001||t==200008;}

static void test(Net& net, Assistant& draft,const vector<int>& in,bool audit,bool paired){
    const int n=in.size(),limit=net.opt.limit;
    draft.begin(n);
    CU(cudaMemset(net.err,0,4));net.opt.all=false;
    vector<float> row(V),ref(audit?B*V:0);
    vector<int> out;
    double start=now();
    for(int i=0;i<n;i+=net.opt.batch){
        int b=min(net.opt.batch,n-i);
        net.step(in.data()+i,i,b,i+b==n);
        if(net.opt.progress&&((i+b)%8192==0||i+b==n)){
            status(net);cerr<<"read="<<i+b<<" elapsed="<<now()-start<<endl;
        }
    }
    CU(cudaMemcpy(row.data(),net.logits,V*4,cudaMemcpyDeviceToHost));status(net);
    int anchor=max_element(row.begin(),row.end())-row.begin();
    string digest=sha(row.data(),V*4);
    out.push_back(anchor);
    double first=now();
    double prefill=first-start;
    unique_ptr<Checkpoint> snapshot;
    if(paired)snapshot=make_unique<Checkpoint>(net,n);
    vector<int> control;
    for(int trial=0;trial<(paired?5:1);trial++){
    if(paired){
        snapshot->restore();draft.begin(n);out.resize(1);
        if(trial==1||trial==2){
            float *capture=net.features;net.features=nullptr;
            double t0=now(),until=0;
            int stop_at=0;
            for(int j=1;j<limit;j++){
                net.step(&out.back(),n+j-1,1,true);
                CU(cudaMemcpy(row.data(),net.logits,V*4,cudaMemcpyDeviceToHost));status(net);
                out.push_back(max_element(row.begin(),row.end())-row.begin());
                if(!stop_at&&terminal(out.back())){until=now()-t0;stop_at=j+1;}
            }
            double elapsed=now()-t0;
            net.features=capture;
            need(out==control,"single-step ID mismatch");
            cerr<<"ordinary input="<<n<<" decode_s="<<elapsed<<" stop="<<stop_at<<" stop_s="<<until
                <<" output_sha="<<sha(out.data(),4*out.size())<<endl;
            continue;
        }
        audit=trial==4;
        if(audit)ref.resize(B*V);
        first=now();
    }
    net.opt.all=true;
    draft.inject(n);status(net);
    double ready=now();
    auto stop=[&](int id){return !net.opt.force&&(id==200001||id==200008);};
    int issued=0,accepted=0,tried=0,rounds=0,checked=0,dist[B]={};
    double proposal=0,verify=0,until=0;
    int stop_at=terminal(anchor)?1:0,stop_rounds=0,stop_hits=0,stop_tried=0;
    while(int(out.size())<limit&&!stop(out.back())){
        int pos=n+int(out.size())-1,b=min(B,limit-int(out.size()));
        int block[B];Pair preds[B];
        double t=now();
        draft.propose(pos,out.back(),block);
        double t1=now();
        net.step(block,pos,b,true);
        draft.rank<1>(net.logits,b);
        CU(cudaMemcpy(preds,draft.choices,b*sizeof(Pair),cudaMemcpyDeviceToHost));
        status(net);
        proposal+=t1-t;verify+=now()-t1;
        int used=0,ok=0;
        issued+=B-1;rounds++;
        for(int i=0;i<b;i++){
            need(preds[i].id>=0&&preds[i].id<V,"bad target");
            ++used;
            out.push_back(preds[i].id);
            bool hit=i<B-1&&preds[i].id==block[i+1];
            tried+=i<B-1;
            ok+=hit;
            if(!stop_at&&terminal(preds[i].id)){
                stop_at=out.size();until=now()-first;
                stop_rounds=rounds;stop_hits=accepted+ok;stop_tried=tried;
            }
            if(!hit)break;
            if(stop(preds[i].id))break;
        }
        accepted+=ok;++dist[ok];
        if(audit){
            CU(cudaMemcpy(ref.data(),net.logits,size_t(used)*V*4,cudaMemcpyDeviceToHost));
            for(int j=0;j<used;j++){
                net.step(block+j,pos+j,1,true);
                CU(cudaMemcpy(row.data(),net.logits,V*4,cudaMemcpyDeviceToHost));
                need(!memcmp(row.data(),ref.data()+j*V,V*4),"changed logits at position "+to_string(pos+j));
                need(max_element(row.begin(),row.end())-row.begin()==preds[j].id,"changed greedy choice");
                ++checked;
            }
            status(net);
        }
    }
    double end=now();
    if(paired){
        if(!trial)control=out;
        else need(control==out,"draft replay mismatch");
        if(audit)need(checked==limit-1,"incomplete audit");
    }
    cerr<<setprecision(9)<<(trial==4?"audit ":trial?"repeat ":"")<<"input="<<n<<" generated="<<out.size()<<" prefill_s="<<prefill
        <<" decode_s="<<end-first<<" prompt_tps="<<n/prefill
        <<" decode_tps="<<(out.size()-1)/(end-first)<<" prompt_sha="<<sha(in.data(),n*4)
        <<" logits_sha="<<digest<<" output_sha="<<sha(out.data(),out.size()*4)
        <<" rounds="<<rounds<<" issued="<<issued<<" tried="<<tried<<" accepted="<<accepted
        <<" init_s="<<ready-first<<" draft_s="<<proposal<<" verify_s="<<verify<<" checked="<<checked
        <<" stop="<<stop_at<<" stop_s="<<until<<" stop_rounds="<<stop_rounds
        <<" stop_hits="<<stop_hits<<" stop_tried="<<stop_tried<<endl;
    cerr<<"accepted_per_block";for(int x:dist)cerr<<" "<<x;cerr<<endl;
    if(trial)continue;
    for(size_t j=0;j<out.size();j++)cout<<(j?" ":"")<<out[j];
    cout<<endl;
    }
}
}
#ifndef GLIMMER_WORKER
int main(int argc,char **argv)try{
    need(argc>=3,"draft ASSISTANT_DIR [--audit] --model MODEL_DIR [options]");
    bool audit=string(argv[2])=="--audit",paired=string(argv[2])=="--paired";
    auto opt=parse(argc-1-audit-paired,argv+1+audit+paired);
    need(opt.batch>=draft::B&&opt.layers==L&&!opt.packed&&!opt.exact&&opt.tensor&&!opt.all&&
         opt.trace.empty()&&opt.ctx<=131072,"use default A8, full model, batch >= 16, ctx <= 131072");
    need(!paired||(opt.force&&opt.limit>1),"paired tests require --force --tokens N with N>1");
    opt.all=true;
    cudaDeviceProp dev{};CU(cudaGetDeviceProperties(&dev,0));
    cerr<<"device="<<dev.name<<" layers="<<L<<" batch="<<opt.batch<<" ctx="<<opt.ctx<<" tensor=1 layout=plain math=a8"<<endl;
    unique_ptr<Net> net;unique_ptr<draft::Assistant> assistant;
    string line;
    while(getline(cin,line)){
        vector<int> in;istringstream stream(line);string word;
        while(stream>>word){need(in.size()<size_t(opt.ctx),"prompt length");in.push_back(number(word,0,V-1));}
        need(!in.empty()&&in.size()+opt.limit-1<=size_t(opt.ctx),"request length");
        if(!net){
            net=make_unique<Net>(opt);
            assistant=make_unique<draft::Assistant>(*net,argv[1]);
            size_t avail,total;CU(cudaMemGetInfo(&avail,&total));
            cerr<<"assistant="<<assistant->pool.bytes<<" free="<<avail<<" audit="<<audit<<endl;
        }
        draft::test(*net,*assistant,in,audit,paired);
    }
    need(net!=nullptr,"missing prompt");
    return 0;
}catch(const exception& e){cerr<<"draft: "<<e.what()<<endl;return 1;}
#endif
