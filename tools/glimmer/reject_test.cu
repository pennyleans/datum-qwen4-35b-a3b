// Replay already measured IDs as synthetic drafts. No draft model, no speed claim.
#define GLIMMER_PREFIX_TEST
#include "prefix.cu"

static vector<int> sequence(const string& path,int row){
    ifstream f(path);string line,token;
    for(int j=0;j<=row;j++)need(bool(getline(f,line)),"missing row");
    istringstream s(line);vector<int> ids;
    while(s>>token)ids.push_back(number(token,0,V-1));
    need(!ids.empty(),"empty row");
    return ids;
}

static void test(Net& net,const string& snapshot,const vector<int>& x,const vector<int>& gold){
    using namespace prefix;
    const int n=x.size(),count=64;
    need(n+count<=net.opt.ctx && gold.size()>count,"probe length");
    auto reset=[&](){
        need(restore(net,x,snapshot)==n,"prefix boundary");
        CU(cudaMemset(net.err,0,4));
    };
    vector<float> reference(size_t(count+1)*V),scratch(size_t(16)*V);
    auto top=[](float* row){return int(max_element(row,row+V)-row);};
    reset();
    CU(cudaMemcpy(reference.data(),net.logits,V*4,cudaMemcpyDeviceToHost));
    for(int i=0;i<count;i++){
        need(top(reference.data()+i*V)==gold[i],"unexpected control token");
        net.step(&gold[i],n+i,1,true);status(net);
        CU(cudaMemcpy(reference.data()+(i+1)*V,net.logits,V*4,cudaMemcpyDeviceToHost));
    }
    need(top(reference.data()+count*V)==gold[count],"control tail");
    cout<<"n="<<n<<" control_sha="<<sha(reference.data(),reference.size()*4)<<endl;
    for(int width:{8,16}){
        reset();
        int committed=0,rejected=0,checked=0;
        CU(cudaMemcpy(scratch.data(),net.logits,V*4,cudaMemcpyDeviceToHost));
        need(!memcmp(scratch.data(),reference.data(),V*4),"changed initial logits");
        int next=top(scratch.data());
        // First proposal fails immediately, then in the middle, then at
        // the last token. Continue from the accepted prefix without reloading.
        for(int round=0;committed<count;round++){
            int size=min(width,count-committed);
            vector<int> draft(gold.begin()+committed,gold.begin()+committed+size);
            int bad=round==0?0:round==1?size/2:round==2?size-1:-1;
            if(bad>=0)draft[bad]=(draft[bad]+1)%V;
            net.step(draft.data(),n+committed,size,true);status(net);
            CU(cudaMemcpy(scratch.data(),net.logits,size_t(size)*V*4,cudaMemcpyDeviceToHost));
            int accepted=0;
            for(;accepted<size;accepted++){
                int predicted=accepted?top(scratch.data()+(accepted-1)*V):next;
                if(predicted!=draft[accepted])break;
                need(!memcmp(scratch.data()+accepted*V,reference.data()+(committed+accepted+1)*V,V*4),
                     "accepted logits changed");
                ++checked;
            }
            need(accepted==(bad<0?size:bad),"incorrect rejection point");
            committed+=accepted;
            if(accepted<size){
                int correction=accepted?top(scratch.data()+(accepted-1)*V):next;
                need(correction==gold[committed],"wrong correction");
                net.step(&correction,n+committed,1,true);status(net);
                CU(cudaMemcpy(scratch.data(),net.logits,V*4,cudaMemcpyDeviceToHost));
                need(!memcmp(scratch.data(),reference.data()+(committed+1)*V,V*4),
                     "logits changed after rejection");
                next=top(scratch.data());
                ++rejected;++checked;++committed;
            }else next=top(scratch.data()+(size-1)*V);
            need(next==gold[committed],"changed next choice");
        }
        need(checked==count && rejected==3,"missing cases");
        cout<<"width="<<width<<" rejected="<<rejected<<" exact_vectors="<<checked<<endl;
    }
}
int main(int argc,char**argv)try{
    need(argc==6,"reject_test MODEL PROMPTS ANSWERS 4K.gkv 128K.gkv");
    Options opt;opt.root=argv[1];opt.batch=16;opt.ctx=131072;opt.all=true;
    Net net(opt);
    test(net,argv[4],sequence(argv[2],1),sequence(argv[3],1));
    test(net,argv[5],sequence(argv[2],3),sequence(argv[3],3));
    return 0;
}catch(const exception& e){cerr<<"reject_test: "<<e.what()<<endl;return 1;}
