// Host-only reader for the pinned Glimmer text release.
#pragma once
#include <filesystem>
#include <cfenv>
#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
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
static inline double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);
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
#include "../layout.inc"
};
static_assert(sizeof(fields)/sizeof(*fields)==1463);
struct File {const char* name;size_t n;const char* digest;};
static const File files[]={
#include "../files.inc"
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

struct Matrix {
    const u8 *codes;
    const u16 *scale, *offset;
    int n, k;
};
static inline Matrix matrix(const Source &src, const string &name, int n, int k) {
    return {src.tensor<u8>(name + ".weight_packed", n, k/2),
            src.tensor<u16>(name + ".weight_scale", n, k/256),
            src.tensor<u16>(name + ".weight_offset", n, k/256), n, k};
}
