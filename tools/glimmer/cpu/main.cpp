#include "law.hpp"

struct Options{
    string root,trace;
    int limit=64,ctx=4096,batch=tile,layers=L;
    bool all=false,force=false,progress=false;
};
int number(const string& x,int lo,int hi){
    size_t p=0;int v=stoi(x,&p);
    need(p==x.size()&&v>=lo&&v<=hi,"value out of range: "+x);return v;
}
Options parse(int argc,char** argv){
    Options o;
    for(int i=1;i<argc;i++){
        string k=argv[i];
        if(k=="--no-tensor")continue;
        if(k=="--progress"){o.progress=true;continue;}
        if(k=="--all-logits"){o.all=true;continue;}
        if(k=="--force"){o.force=true;continue;}
        need(++i<argc,"missing value for "+k);string v=argv[i];
        if(k=="--model")o.root=v;
        else if(k=="--tokens")o.limit=number(v,1,1048576);
        else if(k=="--ctx")o.ctx=number(v,1,1048576);
        else if(k=="--batch")o.batch=number(v,1,128);
        else if(k=="--layers")o.layers=number(v,1,L);
        else if(k=="--trace")o.trace=v;
        else if(k=="--layout"){need(v=="plain","CPU supports plain layout");}
        else if(k=="--arithmetic"){need(v=="a8","CPU supports A8 arithmetic");}
        else throw runtime_error("unknown argument "+k);
    }
    need(!o.root.empty(),"specify --model DIR");
    need(o.layers==L||(!o.trace.empty()&&o.limit==1),"partial depth is diagnostic only");
    o.batch=min(tile,o.batch);
    return o;
}
struct Layer {
    Matrix q,k,v,g,o,gate,up,down;
    const u16 *pre,*post,*preff,*postff;
    Cache kv;
};

struct Net {
    Options opt;
    Source source;
    Matrix embed,head;
    const u16 *final_norm;
    vector<Layer> layers;
    Activation act[tile];
    Angles angles[tile];
    float x[tile*E], n[tile*E], q[tile*Q], k[tile*K], v[tile*K], a[tile*Q], o[tile*E];
    float up[tile*F], g[tile*F], logits[tile*V];
    vector<float> scores;

    explicit Net(const Options& options):opt(options),source(opt.root) {
        const string root="model.language_model.";
        auto m=[&](const string &name, int rows, int cols) {return matrix(source,name,rows,cols);};
        auto w=[&](const string &name) {return source.tensor<u16>(name+".weight",E);};
        embed=m(root+"embed_tokens",V,E);
        head=m("lm_head",V,E);
        final_norm=w(root+"norm");
        layers.reserve(opt.layers);
        for (int i=0;i<opt.layers;i++) {
            string base=root+"layers."+to_string(i)+".",sa=base+"self_attn.",ff=base+"mlp.";
            layers.push_back({
                m(sa+"q_proj",Q,E),m(sa+"k_proj",K,E),m(sa+"v_proj",K,E),
                m(sa+"gate_proj",Q,E),m(sa+"o_proj",E,Q),m(ff+"gate_proj",F,E),
                m(ff+"up_proj",F,E),m(ff+"down_proj",E,F),
                w(base+"input_layernorm"),w(base+"post_attention_layernorm"),
                w(base+"pre_feedforward_layernorm"),w(base+"post_feedforward_layernorm"),
                Cache(i%4!=3,opt.ctx)
            });
        }
    }
    void tap(const string &name, const float *p, int count) {
        if (opt.trace.empty()) return;
        ofstream out(opt.trace+"/"+name+".bin",ios::binary|ios::app);
        out.write((const char*)p,count*4);out.close();need(out.good(),"cannot save "+name);
    }
    void encode(const float *p,int width,int count) {
        for (int j=0;j<count;j++) act[j].encode(p+j*width,width);
    }
    void step(const int *input,int start,int b,bool last) {
        need(b>0&&b<=opt.batch&&start>=0&&start+b<=opt.ctx,"invalid tile");
        for (int t=0;t<b;t++) {
            lookup(embed,input[t],x+t*E);
            angles[t].set(start+t);
        }
        tap("raw_embedding",x,b*E);
        norm(x,x,nullptr,1e-5f,false,false,b);tap("embedding",x,b*E);
        for (int i=0;i<opt.layers;i++) {
            auto &l=layers[i];
            auto save=[&](const char *name,const float *buf,int width) {
                if (!opt.trace.empty()) tap("L"+to_string(i)+"."+name,buf,b*width);
            };
            norm(x,n,l.pre,1e-5f,true,false,b);save("input_norm",n,E);
            encode(n,E,b);
            project(l.q,act,q,b);project(l.k,act,k,b);
            project(l.v,act,v,b);project(l.g,act,g,b);
            save("q_proj",q,Q);save("k_proj",k,K);save("v_proj",v,K);save("gate_proj",g,Q);
            for (int t=0;t<b;t++) {
                angles[t].rotate(q+t*Q,32,3.87f,l.kv.local);
                angles[t].rotate(k+t*K,2,1.f,l.kv.local);
                // Consume each position before advancing the ring.
                l.kv.store(start+t,k+t*K,v+t*K);
                l.kv.attend(start+t,q+t*Q,a+t*Q,scores);
            }
            save("q",q,Q);save("attn",a,Q);
            gate(a,g,b*Q,false);save("gated",a,Q);
            encode(a,Q,b);project(l.o,act,o,b);save("o",o,E);
            norm(o,x,l.post,1e-8f,true,true,b);save("post_attn",x,E);
            norm(x,n,l.preff,1e-5f,true,false,b);save("ffn_norm",n,E);
            encode(n,E,b);project(l.gate,act,g,b);project(l.up,act,up,b);
            save("ffn_gate",g,F);save("ffn_up",up,F);
            gate(up,g,b*F,true);save("swiglu",up,F);
            encode(up,F,b);project(l.down,act,o,b);save("down",o,E);
            norm(o,x,l.postff,1e-8f,true,true,b);save("out",x,E);
        }
        if (!last&&!opt.all) return;
        int count=opt.all?b:1;
        norm(x+(b-count)*E,n,final_norm,1e-5f,false,false,count);tap("norm",n,count*E);
        encode(n,E,count);project(head,act,logits,count);tap("raw_logits",logits,count*V);
        headcap(logits,count*V);tap("logits",logits,count*V);
    }
    vector<int> generate(const vector<int>& input) {
        int p=0,nin=int(input.size());
        double t0=now(),first=0;
        string digest;
        vector<int> out;
        for (int j=0;j<opt.limit;j++) {
            int count=1;
            if (!j) {
                while (p<nin) {
                    count=min(opt.batch,nin-p);
                    step(input.data()+p,p,count,p+count==nin);
                    p+=count;
                    if(opt.progress) cerr<<"prefilled "<<p<<" in "<<now()-t0<<" s\n";
                }
            } else step(&out.back(),p++,1,true);
            const float *z=logits+(opt.all?count-1:0)*V;
            int choice=int(max_element(z,z+V)-z);
            if (!j) {digest=sha(z,V*4);first=now();}
            out.push_back(choice);
            if (!opt.force&&(choice==200001||choice==200008)) break;
        }
        double end=now();
        cerr<<setprecision(8)<<"input="<<nin<<" generated="<<out.size()<<" prefill_s="<<first-t0
            <<" decode_s="<<end-first<<" prompt_tps="<<nin/(first-t0)
            <<" decode_tps="<<(out.size()>1?(out.size()-1)/(end-first):0)
            <<" prompt_sha="<<sha(input.data(),input.size()*4)
            <<" logits_sha="<<digest<<" output_sha="<<sha(out.data(),out.size()*4)<<"\n";
        return out;
    }
};

int main(int argc,char** argv) try {
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(min(6,omp_get_max_threads()));
    need(fesetround(FE_TONEAREST)==0,"rounding mode");
    Options opt=parse(argc,argv);
    if (!opt.trace.empty()) need(filesystem::create_directory(opt.trace),"new trace directory required");
    cerr<<"device=CPU layers="<<opt.layers<<" batch="<<opt.batch<<" ctx="<<opt.ctx
        <<" layout=plain math=a8 threads="<<omp_get_max_threads()<<"\n";
    unique_ptr<Net> net;
    string line;
    while (getline(cin,line)) {
        istringstream in(line);vector<int> input;
        string t;
        while (in>>t) {input.push_back(number(t,0,V-1));need(input.size()<=size_t(opt.ctx),"prompt too long");}
        need(!input.empty()&&input.size()+opt.limit-1<=size_t(opt.ctx),"prompt plus generation exceeds context");
        if (!net) {
            double start=now();
            net=make_unique<Net>(opt);
            cerr<<"weights verified, load_s="<<now()-start<<"\n";
        } else need(opt.trace.empty(),"one request per trace");
        auto result=net->generate(input);
        for (size_t j=0;j<result.size();j++) cout<<(j?" ":"")<<result[j];
        cout<<endl;
    }
    need(net!=nullptr,"provide a line of space-separated IDs");
    return 0;
} catch (const exception &e) {cerr<<"glimmer_cpu: "<<e.what()<<endl;return 1;}
