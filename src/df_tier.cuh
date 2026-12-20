/* Queued after the router on its stream, including during graph replay.
 * A request is the set of all positions in the current pass. */
#include "df_tier.h"

KERNEL k_tier_plan(df_tier *m,const int *pick,u64 slab,int n) {
    static __attribute__((shared)) int first[256],victim[256],misses,available;
    static __attribute__((shared)) u64 ages[256];
    const int t=tid(),none=1<<28;
    const int slots=m->slots;
    const u64 now=m->clock;
    if (!t) { misses=0; available=0; }
    first[t]=none;
    __nvvm_barrier_sync(0);
    if (n==1) {
        /* The top eight are distinct and in probability order. */
        if (t<8) first[pick[t]]=t;
    } else for (int i=t;i<n*8;i+=256) {
        const int e=((const int *)((const u8 *)pick+(u64)(i/8)*slab))[i%8];
        __nvvm_atom_min_gen_i(first+e,i);
    }
    __nvvm_barrier_sync(0);
    const int at=first[t];
    if (at!=none) {
        const int slot=m->slot[t];
        if (slot<0) __nvvm_atom_add_gen_i(&misses,1);
        else {
            first[t]=none;
            if (slot<slots) m->age[slot]=now+at;
        }
    }
    __nvvm_barrier_sync(0);
    if (!t) { m->clock=now+(u64)n*16; m->count=misses; }
#ifdef DF_TIER_PIPE
    /* Ages of new entries occupy the upper half of this pass's time interval. */
    if (!t) m->boundary=now+(u64)n*8;
#endif
    if (!misses) return;
    /* Hits are protected until both products finish. Free slots sort before
       occupied ones. Ages and first positions are unique within their groups. */
    if (t<slots) {
        const u64 a=m->age[t];
        ages[t]=a;
        if (a<now) __nvvm_atom_add_gen_i(&available,1);
    }
    __nvvm_barrier_sync(0);
    if (t<slots && ages[t]<now) {
        int r=0;
        for (int i=0;i<slots;i++) r+=ages[i]<ages[t];
        victim[r]=t;
    }
    if (first[t]!=none) {
        int r=0;
        for (int i=0;i<256;i++) r+=first[i]<at;
        m->request[r]=t;
    }
    __nvvm_barrier_sync(0);
    if (t>=misses) return;
    const int e=m->request[t];
    if (t<available) {
        const int slot=victim[t],old=m->owner[slot];
        if (old>=0) m->slot[old]=-1;
        m->owner[slot]=e;
        m->slot[e]=slot;
        m->age[slot]=now+8*n+first[e];
        m->gates[e]=m->gbeg+slot;
        m->downs[e]=m->dbeg+slot;
    } else {
        /* Shared scratch at the start of each arena. These never become hits. */
        m->gates[e]=m->downs[e]=t-available;
    }
}

#ifndef DF_TIER_PIPE
KERNEL k_tier_fill(const df_tier *m) {
    const int part=0;
#else
DEV void tier_copy(const df_tier *m,int part) {
#endif
    const int count=m->count;
    if (!count) return;
    const int t=tid(),step=__nvvm_read_ptx_sreg_nctaid_x()*__nvvm_read_ptx_sreg_ntid_x();
    const int g=m->gstride/16,d=m->dstride/16,span=2*g+d;
    const int width=part==1?2*g:part==2?d:span;
    for (int i=t;i<count*width;i+=step) {
        const int q=i/width,e=m->request[q],offset=i-q*width+(part==2?2*g:0);
        const v4u *src=(const v4u *)m->host+(u64)m->rank[e]*span;
        if (offset<g) ((v4u *)m->gate)[(u64)m->gates[e]*g+offset]=src[offset];
        else if (offset<2*g) ((v4u *)m->up)[(u64)m->gates[e]*g+offset-g]=src[offset];
        else ((v4u *)m->down)[(u64)m->downs[e]*d+offset-2*g]=src[offset];
    }
}

#ifdef DF_TIER_PIPE
KERNEL k_tier_fill(const df_tier *m) { tier_copy(m,0); }
KERNEL k_tier_pair(const df_tier *m) { tier_copy(m,1); }
KERNEL k_tier_down(const df_tier *m) { tier_copy(m,2); }
#endif

#ifdef DF_TIER_STEP
/* A step has eight distinct picks. A single block can protect hits, rank the
   oldest slots and fetch a miss without a second launch on the all-hit path. */
DEV void tier_span(v4u *dst,const v4u *src,int count) {
    const int t=tid(),block=__nvvm_read_ptx_sreg_ntid_x();
    for (int i=t;i<count;i+=4*block) {
        v4u a=src[i],b={},c={},d={};
        if (i+block<count) b=src[i+block];
        if (i+2*block<count) c=src[i+2*block];
        if (i+3*block<count) d=src[i+3*block];
        dst[i]=a;
        if (i+block<count) dst[i+block]=b;
        if (i+2*block<count) dst[i+2*block]=c;
        if (i+3*block<count) dst[i+3*block]=d;
    }
}
#ifdef DF_TIER_RESOLVE
DEV void tier_resolve(df_tier *m,const int *pick,int t) {
    if (t>=8) return;
    int e=pick[t];
    m->request[DF_GATE_IDS+t]=m->gates[e];
    m->request[DF_DOWN_IDS+t]=m->downs[e];
}
#endif
#ifdef DF_TIER_ROUTE
DEV void tier_step_body(df_tier *m,const int *pick) {
#else
KERNEL k_tier_step(df_tier *m,const int *pick) {
#endif
#ifndef DF_TIER_HIT
    static __attribute__((shared)) int need[8];
#endif
    static __attribute__((shared)) int victim[8],n,order[8],available;
    static __attribute__((shared)) u64 age[256],now;
    const int t=tid(),slots=m->slots;
#ifdef DF_TIER_HIT
    /* The first eight lanes rank misses in pick order. A hit needs no scan
       of victim ages. Publish its physical addresses before the block joins. */
    if (t<8) {
        const int e=pick[t],slot=m->slot[e];
        const u64 stamp=m->clock;
        unsigned misses=__nvvm_vote_ballot_sync(255u,slot<0)&255u;
        if (slot<0) {
            int j=__builtin_popcount(misses&((1u<<t)-1u));
            m->request[j]=e;
            order[j]=t;
        } else {
            if (slot<slots) m->age[slot]=stamp+t;
            m->request[DF_GATE_IDS+t]=m->gates[e];
            m->request[DF_DOWN_IDS+t]=m->downs[e];
        }
        if (!t) { now=stamp; available=0; n=__builtin_popcount(misses); }
    }
    __nvvm_barrier_sync(0);
    if (!t) { m->count=n; m->clock=now+16; m->boundary=now+8; }
    if (!n) return;
    if (t<slots) age[t]=m->age[t];
    __nvvm_barrier_sync(0);
#else
    if (t<8) {
        const int e=pick[t],slot=m->slot[e];
        const u64 stamp=m->clock;
        need[t]=slot<0?e:-1;
        if (slot>=0 && slot<slots) m->age[slot]=stamp+t;
        if (!t) { now=stamp; available=0; }
    }
    __nvvm_barrier_sync(0);
    if (!t) {
        int j=0;
        for (int a=0;a<8;a++) if (need[a]>=0) {
            m->request[j]=need[a];
            order[j++]=a;
        }
        n=j; m->count=j; m->clock=now+16;
        m->boundary=now+8;
    }
    if (t<slots) age[t]=m->age[t];
    __nvvm_barrier_sync(0);
    if (!n) {
#ifdef DF_TIER_RESOLVE
        tier_resolve(m,pick,t);
#endif
        return;
    }
#endif
    if (t<slots && age[t]<now) {
        int r=0;
        for (int i=0;i<slots;i++) r+=age[i]<age[t];
        if (r<n) { victim[r]=t; __nvvm_atom_add_gen_i(&available,1); }
    }
    __nvvm_barrier_sync(0);
    if (t<n) {
        const int e=m->request[t];
        if (t<available) {
            int slot=victim[t],old=m->owner[slot];
            if (old>=0) m->slot[old]=-1;
            m->owner[slot]=e;
            m->slot[e]=slot;
            m->age[slot]=now+8+order[t];
            m->gates[e]=m->gbeg+slot;
            m->downs[e]=m->dbeg+slot;
        } else m->gates[e]=m->downs[e]=t-available;
    }
    __nvvm_barrier_sync(0);
#ifdef DF_TIER_HIT
    if (t<n) tier_resolve(m,pick,order[t]);
#elif defined(DF_TIER_RESOLVE)
    tier_resolve(m,pick,t);
#endif
    for (int i=0;i<n;i++) {
        int e=m->request[i],g=m->gstride/16,d=m->dstride/16;
        const v4u *src=(const v4u *)m->host+(u64)m->rank[e]*(2*g+d);
        tier_span((v4u *)m->gate+(u64)m->gates[e]*g,src,g);
        tier_span((v4u *)m->up+(u64)m->gates[e]*g,src+g,g);
        tier_span((v4u *)m->down+(u64)m->downs[e]*d,src+2*g,d);
    }
}
#ifdef DF_TIER_ROUTE
KERNEL k_tier_step(df_tier *m,const int *pick) { tier_step_body(m,pick); }
#endif
#endif
