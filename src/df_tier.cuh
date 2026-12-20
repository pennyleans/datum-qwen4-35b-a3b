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
