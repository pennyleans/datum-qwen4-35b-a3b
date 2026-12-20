// Private Muse Glimmer text backend. Offsets are fixed to one verified checkpoint.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <memory>
#include <array>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

using namespace std;
using u8=uint8_t;
using u16=uint16_t;
using u32=uint32_t;
constexpr int E=6656,F=19968,V=202048,D=128,Q=4096,K=256,L=52,WINDOW=2048;
static void need(bool ok, string what){if(!ok)throw runtime_error(what);}
static void check(cudaError_t e,const char* op,int line){
    if(e!=cudaSuccess)throw runtime_error(string(op)+" at "+to_string(line)+": "+cudaGetErrorString(e));
}
#define CU(op) check((op),#op,__LINE__)
static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);
extern "C" {
    struct evp_md_ctx_st;
    struct evp_md_st;
    evp_md_ctx_st* EVP_MD_CTX_new(void);
    void EVP_MD_CTX_free(evp_md_ctx_st*);
    const evp_md_st* EVP_sha256(void);
    int EVP_DigestInit_ex(evp_md_ctx_st*,const evp_md_st*,void*);
    int EVP_DigestUpdate(evp_md_ctx_st*,const void*,size_t);
    int EVP_DigestFinal_ex(evp_md_ctx_st*,unsigned char*,unsigned int*);
}
extern "C" int df_sincos(float,float*,float*);
static string hex_digest(const u8 (&dig)[32]){
    ostringstream out;
    for(auto a:dig)out<<hex<<setw(2)<<setfill('0')<<(int)a;
    return out.str();
}
static string sha(const void *p,size_t n){
    u8 dig[32];need(SHA256((const u8*)p,n,dig)!=nullptr,"digest failed");
    return hex_digest(dig);
}
struct Entry {const char* name;int shard;size_t off,bytes;int n,k;};
static const Entry fields[]={
#include "layout.inc"
};
static_assert(sizeof(fields)/sizeof(*fields)==1463);
struct File {const char* name;size_t n;const char* digest;};
static const File files[]={
#include "files.inc"
};
struct HostMap {
    const u8 *p=nullptr; size_t size=0;
    void load(string path,const File& f){
        int fd=open(path.c_str(),O_RDONLY);
        need(fd>=0,"open "+path);
        struct stat info{};
        bool ok=fstat(fd,&info)==0 && S_ISREG(info.st_mode) && (size_t)info.st_size==f.n;
        if(!ok){close(fd);throw runtime_error("wrong file size: "+path);}
        auto q=mmap(nullptr,f.n,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        need(q!=MAP_FAILED,"map "+path);
        p=(const u8*)q;size=f.n;
        madvise(q,f.n,MADV_SEQUENTIAL);
        need(sha(p,size)==f.digest,"weight digest mismatch: "+path);
    }
    ~HostMap(){if(p)munmap((void*)p,size);}
};
struct Source {
    HostMap host[3];
    unordered_map<string,Entry> index;
    explicit Source(const string& root){
        for(int i=0;i<3;i++)host[i].load(root+"/"+files[i].name,files[i]);
        for(const auto& t:fields){
            need(t.shard>0 && t.shard<=3 && t.bytes<=host[t.shard-1].size &&
                 t.off<=host[t.shard-1].size-t.bytes,"layout");
            need(index.emplace(t.name,t).second,"duplicate tensor");
        }
    }
    template<class T> const T* tensor(const string&name,int n,int k=1)const{
        const auto& t=index.at(name);
        need(t.n==n&&t.k==k&&t.bytes==sizeof(T)*n*k,"shape "+name);
        return (const T*)(host[t.shard-1].p+t.off);
    }
};
struct Pool {
    vector<void*> alloc;
    size_t bytes=0;
    template<class T>T *make(size_t n, const T *src=nullptr){
        T *p=nullptr;
        CU(cudaMalloc(&p,sizeof(T)*n));alloc.push_back(p);
        if(src)CU(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));
        bytes+=sizeof(T)*n;
        return p;
    }
    ~Pool(){for(auto p:alloc)cudaFree(p);}
};
struct Matrix {
    const u32* codes;
    const __half *scale,*offset;
    int n,k;
};
template<class T> static Matrix readmat(const T& s,const string& name,int n,int k){
    need(k%256==0&&n%8==0,"matrix alignment");
    return {(const u32*)s.template tensor<u8>(name+".weight_packed",n,k/2),
            s.template tensor<__half>(name+".weight_scale",n,k/256),
            s.template tensor<__half>(name+".weight_offset",n,k/256),n,k};
}
// Four 32-bit words per lane. Adjacent lanes then load a contiguous 128-byte group.
__global__ void interleave(u32 *p,size_t groups){
    size_t g=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(g>=groups)return;
    int lane=threadIdx.x&31;
    u32 x=p[g*32+lane];
    __syncwarp();
    p[g*32+(lane%8)*4+lane/8]=x;
}
static Matrix upload(Pool& pool,Matrix m,bool packed){
    size_t groups=(size_t)m.n*(m.k/256);
    auto p=pool.make<u32>(32*groups,m.codes);
    if(packed)interleave<<<(groups+7)/8,256>>>(p,groups);
    return {p,pool.make<__half>(groups,m.scale),pool.make<__half>(groups,m.offset),m.n,m.k};
}

// Stage the exact bytes under the digest. Never expand the checkpoint in system RAM.
struct Resident {
    u8 *base[3]{};
    unordered_map<string,Entry> index;
    Resident(Pool& pool,const string& root){
        vector<u8> part(16<<20);
        for(int i=0;i<3;i++){
            const auto& f=files[i];
            ifstream file(root+"/"+f.name,ios::binary|ios::ate);
            need(file&&file.tellg()==streamoff(f.n),string("missing/wrong size ")+f.name);
            file.seekg(0);
            size_t pad=0;
            for(auto& row:fields)if(row.shard==i+1){pad=(128-row.off%128)%128;break;}
            base[i]=pool.make<u8>(f.n+pad)+pad;
            unique_ptr<evp_md_ctx_st,decltype(&EVP_MD_CTX_free)> h(EVP_MD_CTX_new(),EVP_MD_CTX_free);
            need(h&&EVP_DigestInit_ex(h.get(),EVP_sha256(),nullptr)==1,"digest init");
            for(size_t j=0;j<f.n;j+=part.size()){
                size_t n=min(f.n-j,part.size());
                need(bool(file.read((char*)part.data(),n)),"short shard");
                need(EVP_DigestUpdate(h.get(),part.data(),n)==1,"digest update");
                CU(cudaMemcpy(base[i]+j,part.data(),n,cudaMemcpyHostToDevice));
            }
            u8 digest[32]; unsigned len=0;
            need(EVP_DigestFinal_ex(h.get(),digest,&len)==1&&len==32&&hex_digest(digest)==f.digest,
                 string("weight digest mismatch ")+f.name);
        }
        for(const auto& t:fields){
            need(t.shard>=1&&t.shard<=3&&t.bytes<=files[t.shard-1].n&&
                t.off<=files[t.shard-1].n-t.bytes,"layout outside shard");
            need((uintptr_t(base[t.shard-1]+t.off)&127)==0,"layout alignment");
            need(index.emplace(t.name,t).second,"duplicate key");
        }
    }
    template<class T>T *tensor(const string& name,int n,int k=1)const{
        const Entry& t=index.at(name);
        need(t.n==n&&t.k==k&&t.bytes==sizeof(T)*n*k,"shape "+name);
        return reinterpret_cast<T*>(base[t.shard-1]+t.off);
    }
    Matrix mat(const string& name,int n,int k,bool packed){
        Matrix m=readmat(*this,name,n,k);
        if(packed){
            size_t groups=size_t(n)*(k/256);
            interleave<<<(groups+7)/8,256>>>(const_cast<u32*>(m.codes),groups);
        }
        return m;
    }
};
