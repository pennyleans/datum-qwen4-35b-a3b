// Native text-only prototype for Meta Muse Glimmer 1.5. See README for the arithmetic contract.
#include "attention.cuh"
#include "tensor.cuh"
#include "read_k.cuh"
#include "read_v.cuh"
#include "stripe.cuh"
#include <filesystem>
#include <limits>

struct Options{
    string root,trace;
    int limit=64,ctx=4096,batch=64,layers=L;
    bool packed=false,exact=false,all=false,force=false,tensor=true,progress=false;
};
int number(const string& x,int lo,int hi){
    size_t p=0;int v=stoi(x,&p);
    need(p==x.size()&&v>=lo&&v<=hi,"value out of range: "+x);return v;
}
Options parse(int argc,char** argv){
    Options o;
    for(int i=1;i<argc;i++){
        string k=argv[i];
        if(k=="--no-tensor"){o.tensor=false;continue;}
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
        else if(k=="--layout"){need(v=="plain"||v=="interleave","unknown layout");o.packed=v=="interleave";}
        else if(k=="--arithmetic"){need(v=="a8"||v=="bf16","unknown arithmetic");o.exact=v=="bf16";}
        else throw runtime_error("unknown argument "+k);
    }
    need(!o.root.empty(),"specify --model DIR");
    need(o.layers==L||(!o.trace.empty()&&o.limit==1),"partial depth is diagnostic only");
    return o;
}
struct Layer {
    Matrix q,k,v,g,o,gate,up,down;
    u16 *pre,*post,*preff,*postff;
    Cache kv;
};
struct Net {
#ifdef GLIMMER_DRAFT
    float *features=nullptr;
    int first_feature=0,feature_start=0,layer_shift=0;
#endif
    Options opt;
    Pool data;
    Matrix embed,head;
    vector<Layer> layers;
    u16 *final_norm;
    int *ids,*err;
    float *x,*n,*q,*k,*v,*a,*o,*up,*g,*scores,*logits;
    float2 *trig;
    Activation act;
    size_t kvbytes=0;
    int stride,query_tile=8;
    u32 *transposed=nullptr;
    vector<float2> angles;
    explicit Net(const Options& opt_):opt(opt_),act(data,opt.batch){
        int b=opt.batch;
        double start=now();
        {
            Resident f(data,opt.root);
            cerr<<"weights verified in "<<now()-start<<" s\n";
            const string root="model.language_model.";
            auto m=[&](string name,int rows,int cols){return f.mat(name,rows,cols,opt.packed);};
            auto weight=[&](string name){return f.tensor<u16>(name+".weight",E);};
            embed=f.mat(root+"embed_tokens",V,E,false);
            head=m("lm_head",V,E);
            final_norm=weight(root+"norm");
            for(int i=0;i<opt.layers;i++){
                string base=root+"layers."+to_string(i)+".",sa=base+"self_attn.",ff=base+"mlp.";
                Layer l{};
                l.q=m(sa+"q_proj",Q,E);l.k=m(sa+"k_proj",K,E);l.v=m(sa+"v_proj",K,E);
                l.g=m(sa+"gate_proj",Q,E);l.o=m(sa+"o_proj",E,Q);
                l.gate=m(ff+"gate_proj",F,E);l.up=m(ff+"up_proj",F,E);l.down=m(ff+"down_proj",E,F);
                l.pre=weight(base+"input_layernorm");l.post=weight(base+"post_attention_layernorm");
                l.preff=weight(base+"pre_feedforward_layernorm");l.postff=weight(base+"post_feedforward_layernorm");
                size_t before=data.bytes;
                // A tile writes its full K/V before it attends. Preserve the preceding 2047 entries.
                if(i%4==3){
                    l.kv.global=data.make<Block4>(opt.ctx*16);
                    l.kv.slots=opt.ctx;
                }else{
                    l.kv.slots=min(opt.ctx,WINDOW+b-1);
                    l.kv.local=data.make<u16>(l.kv.slots*2*K);
                }
                kvbytes+=data.bytes-before;
                layers.push_back(l);
            }
            CU(cudaDeviceSynchronize());
        }
        ids=data.make<int>(b);err=data.make<int>(1);
        x=data.make<float>(b*E);n=data.make<float>(b*E);
        q=data.make<float>(b*Q);k=data.make<float>(b*K);v=data.make<float>(b*K);
        a=data.make<float>(b*Q);o=data.make<float>(b*E);
        up=data.make<float>(b*F);g=data.make<float>(b*F);
        // Wider score tiles expose more independent attention rows. Bound
        // the extra workspace and retain the original route under pressure.
        size_t avail,total_bytes;CU(cudaMemGetInfo(&avail,&total_bytes));
        size_t scratch_limit=min(size_t(532)<<20,avail>size_t(384)<<20?avail-(size_t(384)<<20):0);
        for(int width:{32,16}){
            if(b<width)continue;
            size_t need_bytes=size_t(width)*32*opt.ctx*4+size_t((opt.ctx+7)&-8)*160;
            if(need_bytes<=scratch_limit){
                query_tile=width;
                transposed=data.make<u32>(size_t((opt.ctx+7)&-8)*40);
                break;
            }
        }
        size_t maxscores=size_t(min(b,query_tile))*32*opt.ctx;
        need(maxscores<=size_t(INT32_MAX),"reduce batch for this context");
        scores=data.make<float>(maxscores);trig=data.make<float2>(b*64);
#ifdef GLIMMER_WORKER
        // Only the verifier needs every row. Prefill consumes the last row.
        logits=data.make<float>(16*V);
#else
        logits=data.make<float>(opt.all?b*V:V);
#endif
        CU(cudaMemset(err,0,4));
        size_t free,total;CU(cudaMemGetInfo(&free,&total));
        cerr<<"load_s="<<now()-start<<" allocated="<<data.bytes<<" tile="<<query_tile<<" cache="<<kvbytes<<" free="<<free<<" total="<<total<<"\n";
    }
    void tap(const string& name,float *ptr,size_t count){
        if(opt.trace.empty())return;
        vector<float> z(count);CU(cudaMemcpy(z.data(),ptr,z.size()*4,cudaMemcpyDeviceToHost));
        ofstream out(opt.trace+"/"+name+".bin",ios::binary|ios::app);
        out.write((char*)z.data(),count*4);out.close();need(out.good(),"cannot save "+name);
    }
    void mat(Matrix w,float *y,int count){
        if(opt.tensor&&!opt.packed&&!opt.exact&&tensor_linear(w,act,y,count))return;
        linear(w,act,y,count,opt.packed,opt.exact);
    }
    void setAngles(int start,int count){
        static const float frequency[64]={
#include "freq.inc"
        };
        angles.resize(count*64);
        for(int t=0;t<count;t++)for(int j=0;j<64;j++){
            auto& z=angles[64*t+j];
            if(df_sincos((start+t)*frequency[j],&z.x,&z.y))throw runtime_error("rotary angle");
        }
        CU(cudaMemcpy(trig,angles.data(),angles.size()*sizeof(float2),cudaMemcpyHostToDevice));
    }
    void step(const int *input,int start,int b,bool last){
        need(b>0&&b<=opt.batch&&start>=0&&start+b<=opt.ctx,"invalid tile");
        CU(cudaMemcpy(ids,input,b*sizeof(int),cudaMemcpyHostToDevice));
        lookup<<<dim3(E/256,b),256>>>(embed,ids,x);
        tap("raw_embedding",x,b*E);
        norm<<<b,256>>>(x,x,nullptr,1e-5f,false,false,err);tap("embedding",x,b*E);
        setAngles(start,b);
        for(int i=0;i<opt.layers;i++){
            auto& l=layers[i];
            auto save=[&](const char* name,float *p,int w){if(!opt.trace.empty())tap("L"+to_string(i)+"."+name,p,b*w);};
            norm<<<b,256>>>(x,n,l.pre,1e-5f,true,false,err);
            save("input_norm",n,E);
            a8<<<b,256>>>(n,act,E,err);
            mat(l.q,q,b);mat(l.k,k,b);mat(l.v,v,b);mat(l.g,g,b);
            save("q_proj",q,Q);save("k_proj",k,K);save("v_proj",v,K);save("gate_proj",g,Q);
            bool local=l.kv.local!=nullptr;
            qk<<<dim3(34,b),D>>>(q,k,trig,local);
            save("q",q,Q);
            cache_store<<<dim3(16,b),32>>>(l.kv,k,v,start,err);
            stride=local?min(WINDOW,start+b):start+b;
            bool transpose=transposed&&!local&&b>=16&&stride>=2048;
            int pad=(stride+7)&-8;
            if(transpose)stripe_pack<<<dim3((stride+255)/256,8),256>>>(l.kv.global,transposed,stride,pad);
            for(int at=0;at<b;at+=query_tile){
                int rows=min(query_tile,b-at)*32;
                fast_scores(q+at*Q,l.kv,scores,start+at,stride,rows);
                normalize_scores<<<rows,256>>>(scores,start+at,stride,local,err);
                if(transpose&&rows>=256)striped_values(a+at*Q,scores,transposed,start+at,stride,rows,pad);
                else fast_values(a+at*Q,scores,l.kv,start+at,stride,rows);
            }
            save("attn",a,Q);
            gate<<<(b*Q+255)/256,256>>>(a,g,b*Q,false);save("gated",a,Q);
            a8<<<b,256>>>(a,act,Q,err);mat(l.o,o,b);save("o",o,E);
            norm<<<b,256>>>(o,x,l.post,1e-8f,true,true,err);save("post_attn",x,E);
            norm<<<b,256>>>(x,n,l.preff,1e-5f,true,false,err);save("ffn_norm",n,E);
            a8<<<b,256>>>(n,act,E,err);
            mat(l.gate,g,b);mat(l.up,up,b);
            save("ffn_gate",g,F);save("ffn_up",up,F);
            gate<<<(b*F+255)/256,256>>>(up,g,b*F,true);save("swiglu",up,F);
            a8<<<b,256>>>(up,act,F,err);mat(l.down,o,b);save("down",o,E);
            norm<<<b,256>>>(o,x,l.postff,1e-8f,true,true,err);save("out",x,E);
#ifdef GLIMMER_DRAFT
            // Only the final sliding window feeds the assistant. Later target
            // blocks overwrite any rejected rows at the same logical position.
            int layer=i-layer_shift;
            if(features && start+b>first_feature && layer>=1 && (layer-1)%12==0){
                int skip=max(0,first_feature-start);
#ifdef GLIMMER_WORKER
                need(start+skip>=feature_start&&start+b-feature_start<=opt.batch,"feature tile bounds");
#endif
                CU(cudaMemcpy2DAsync(features+((start+skip-feature_start)*5+layer/12)*E,
                    5*E*sizeof(float),x+skip*E,E*sizeof(float),E*sizeof(float),b-skip,cudaMemcpyDeviceToDevice));
            }
#endif
            CU(cudaPeekAtLastError());
        }
        if(!last&&!opt.all)return;
        int count=opt.all?b:1;
#ifdef GLIMMER_WORKER
        need(count<=16,"too many output rows");
#endif
        norm<<<count,256>>>(x+(b-count)*E,n,final_norm,1e-5f,false,false,err);
        tap("norm",n,count*E);
        a8<<<count,256>>>(n,act,E,err);
        mat(head,logits,count);tap("raw_logits",logits,count*V);
        headcap<<<(count*V+255)/256,256>>>(logits,count*V,err);
        tap("logits",logits,count*V);
        CU(cudaPeekAtLastError());
    }
    vector<int> generate(const vector<int>& input){
        need(!input.empty()&&input.size()+opt.limit-1<=size_t(opt.ctx),"context overflow or empty prompt");
        CU(cudaMemset(err,0,4));
        vector<float> last(V);
        vector<int> out;
        int p=0,nin=(int)input.size();
        double t0=now(),first=0;
        string digest;
        for(int j=0;j<opt.limit;j++){
            int n=1;
            if(j==0){
                while(p<nin){
                    n=min(opt.batch,nin-p);
                    step(&input[p],p,n,p+n==nin);
                    p+=n;
                    if(opt.progress&&(p%1024==0||p==nin)){
                        CU(cudaDeviceSynchronize());
                        cerr<<"prefilled "<<p<<" in "<<now()-t0<<" s\n";
                    }
                }
            }else{step(&out.back(),p++,1,true);}
            CU(cudaMemcpy(last.data(),logits+(opt.all?n-1:0)*V,V*4,cudaMemcpyDeviceToHost));
            int status=0;CU(cudaMemcpy(&status,err,4,cudaMemcpyDeviceToHost));
            need(!status,"non-finite computation "+to_string(status));
            int choice=int(max_element(last.begin(),last.end())-last.begin());
            if(j==0){digest=sha(last.data(),V*4);first=now();}
            out.push_back(choice);
            if(!opt.force&&(choice==200001||choice==200008))break;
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
int main(int argc,char** argv)try{
    Options opt=parse(argc,argv);
    if(!opt.trace.empty())need(filesystem::create_directory(opt.trace),"new trace directory required");
    cudaDeviceProp device{};CU(cudaGetDeviceProperties(&device,0));
    cerr<<"device="<<device.name<<" layers="<<opt.layers<<" batch="<<opt.batch<<" ctx="<<opt.ctx
        <<" tensor="<<(opt.tensor&&!opt.packed&&!opt.exact)<<" layout="<<(opt.packed?"interleave":"plain")<<" math="<<(opt.exact?"bf16":"a8")<<"\n";
    unique_ptr<Net> net;
    string line;
    while(getline(cin,line)){
        istringstream in(line);vector<int> input;
        string t;while(in>>t){input.push_back(number(t,0,V-1));need(input.size()<=size_t(opt.ctx),"prompt too long");}
        need(!input.empty()&&input.size()+opt.limit-1<=size_t(opt.ctx),"prompt plus generation exceeds context");
        if(!net)net=make_unique<Net>(opt);
        else need(opt.trace.empty(),"one request per trace");
        auto result=net->generate(input);
        for(size_t j=0;j<result.size();j++)cout<<(j?" ":"")<<result[j];
        cout<<endl;
    }
    need(net!=nullptr,"provide a line of space-separated IDs");
    return 0;
}catch(exception& e){cerr<<"glimmer: "<<e.what()<<endl;return 1;}
