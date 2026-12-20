// Replay complete passes. Requested hits always precede admissions in the LRU.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr int seq=2048,layers=40,experts=256,used=8;
using Id=unsigned char;
using Table=std::array<int,experts+1>;

struct Pass {
    int pos;
    std::vector<Id> ids;
};

struct Queue {
    static constexpr int end=experts;
    Table prev{},next{},stamp{};
    Queue() {
        prev.fill(-1);
        prev[end]=next[end]=end;
    }
    void unlink(int e) {
        next[prev[e]]=next[e];
        prev[next[e]]=prev[e];
        prev[e]=-1;
    }
    void touch(int e,int tick) {
        if (prev[e]!=-1) unlink(e);
        prev[e]=prev[end];
        next[prev[e]]=e;
        prev[end]=e;
        next[e]=end;
        stamp[e]=tick;
    }
};

int misses(const std::vector<Pass> &trace,int slots,int warm) {
    Queue q;
    int count=0;
    for (auto &p:trace) {
        int n=0;
        Id missing[experts];
        int tick=p.pos+1;
        for (auto e:p.ids) {
            if (q.prev[e]!=-1) q.touch(e,tick);
            else missing[n++]=e;
        }
        if (p.pos>=warm) count+=n;
        for (int j=0;j<n;j++) {
            if (slots) slots--;
            else {
                int head=q.next[Queue::end];
                if (q.stamp[head]==tick) break;
                q.unlink(head);
            }
            q.touch(missing[j],tick);
        }
    }
    return count;
}
}

// Input is exactly the calibration or evaluation partition, never both together.
int main() {
    int docs;
    if (std::scanf("%d",&docs)!=1 || (docs!=8 && docs!=20) || std::getchar()!='\n') return 2;
    std::array<Id,layers*(experts+2)> map;
    std::vector<Id> stream(docs*seq*layers*used);
    if (std::fread(map.data(),1,map.size(),stdin)!=map.size() ||
        std::fread(stream.data(),1,stream.size(),stdin)!=stream.size() || std::getchar()!=EOF) return 2;
    for (int l=0;l<layers;l++) {
        int back=map[layers*(experts+1)+l];
        Table rank{};
        for(int j=0;j<experts;j++) rank[map[l*experts+j]]=j;
        for(int b:{1,64,128,256}) {
            Table totals{};
            for(int d=0;d<docs;d++) {
                std::vector<Pass> trace;
                Table seen{};
                for (int start=0;start<seq;start+=b) {
                    Pass p{start,{}};
                    for(int pos=start;pos<start+b;pos++) for(int k=0;k<used;k++) {
                        Id e=stream[((d*seq+pos)*layers+l)*used+k];
                        if (rank[e]<back && seen[e]!=start+1) {
                            seen[e]=start+1;
                            p.ids.push_back(e);
                        }
                    }
                    if (!p.ids.empty()) trace.push_back(p);
                }
                for(int n=1;n<back;n++) totals[n]+=misses(trace,back-n,512);
            }
            for(int n=1;n<back;n++) std::printf("%d %d %d %d\n",l,b,n,totals[n]);
        }
    }
}
