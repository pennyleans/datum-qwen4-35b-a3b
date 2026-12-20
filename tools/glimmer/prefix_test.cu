// No device or model required. Exercise the actual loader checks and rank ties.
#define GLIMMER_PREFIX_TEST
#include "prefix.cu"

int main()try{
    using namespace prefix;
    const vector<int> ids={1,42,343};
    string h=header(ids,2);
    vector<u8> data(h.begin(),h.end());data.resize(h.size()+bytes(2));
    auto hash=[&](){return sha(data.data(),data.size());};
    auto digest=hash();
    need(verify(data,ids,digest)==2,"suffix not accepted");
    need(verify(data,{1,42},digest)==2,"exact prefix not accepted");
    int rejected=0;
    auto reject=[&](const vector<int>& p,string pin,const string& why){
        try{verify(data,p,pin);}
        catch(const runtime_error& e){
            need(string(e.what())==why,"unexpected rejection: "+string(e.what()));
            ++rejected;return;
        }
        throw runtime_error("invalid image accepted");
    };
    reject({1,41},digest,"wrong edition, model or prefix");
    reject({1},digest,"snapshot bounds");
    data.back()^=1;reject(ids,digest,"snapshot digest");data.back()^=1;
    data[0]^=1;reject(ids,hash(),"wrong edition, model or prefix");data[0]^=1;
    data[h.size()-70]^=1;reject(ids,hash(),"wrong edition, model or prefix");data[h.size()-70]^=1;
    data[h.size()-68]=0;reject(ids,hash(),"snapshot bounds");data[h.size()-68]=2;
    data.push_back(1);reject(ids,hash(),"snapshot bounds");data.pop_back();
    data.pop_back();reject(ids,hash(),"snapshot bounds");
    data.resize(2);reject(ids,hash(),"short header or empty prefix");
    auto tie=rank2({2,3,3,1});
    need(tie.first==1&&tie.second==2&&tie.margin==0,"tie");
    auto m=rank2({-2,-1,3,-20,2.875f});
    need(m.first==2&&m.second==4&&m.margin==0.125f,"near miss");
    try{rank2({1,NAN,0});return 1;}catch(const runtime_error&){++rejected;}
    cout<<"PASS prefix and suffix acceptance, rank order, "<<rejected<<" rejections"<<endl;
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
