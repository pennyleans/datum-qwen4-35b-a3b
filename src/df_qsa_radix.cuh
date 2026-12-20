/* One 1024-thread block per position. Find the exact cutoff a byte at a
 * time. The rank is one-based within the current prefix. Descending key
 * order is ascending bin order, so the first inclusive count >= rank wins.
 * At the last byte rank is how many equal keys to keep, in input order.
 * This path changes neither the score computation nor the key mapping. */
DEV int qsa_prefix(int v, int lane) {
    UNROLL_ALL for (int d=1;d<32;d*=2) {
        const int earlier = __builtin_bit_cast(int, wget(bits_f32((u32)v),lane,(lane-d)&31));
        if (lane>=d) v+=earlier;
    }
    return v;
}

/* The exclusive sum of 1024 counts. A word owns 32 consecutive pools. */
DEV int qsa_before(int n,int lane,int warp,int *totals) {
    int end=qsa_prefix(n,lane);
    if (lane==31) totals[warp]=end;
    BSYNC();
    int sum=qsa_prefix(totals[lane],lane);
    int earlier=__builtin_bit_cast(int,wget(bits_f32((u32)sum),lane,(warp-1)&31));
    BSYNC();
    return (warp?earlier:0)+end-n;
}

template<bool emit>
DEV void qsa_radix_body(int t,const df_dev *g) {
    if (DF_STEP(g)[DF_ST_IDENT]) return;
    const int nv=DF_STEP(g)[DF_ST_NV],lane=t&31,warp=t>>5;
    const float *sc=CF(g->score);
    int *sel=MI(g->sel);
    /* Adjacent lanes update different banks even for one repeated score. */
    static __attribute__((shared)) int hist[16*257],totals[32],take,count;
    static __attribute__((shared)) u32 cutoff;
    int need=(g->max_sel-g->kpool)/g->kpool;
    if (need<=0 || need>=nv) {
        for (int j=t;j<nv;j+=1024) sel[j]=need>=nv;
        return;
    }
    u32 prefix=0,mask=0;
    LOOP1 for (int b=24;b>=0;b-=8) {
        UNROLL_ALL for (int r=0;r<16;r+=4)
            hist[257*(r+warp/8)+(t&255)]=0;
        BSYNC();
        for (int j=t;j<nv;j+=1024) {
            const u32 k=qsa_key(sc[j]);
            if ((k&mask)==prefix) {
                const unsigned bucket=(~k>>b)&255u;
                __nvvm_atom_add_gen_i(hist+257*(lane&15)+bucket,1);
            }
        }
        BSYNC();
        int value=0,end=0;
        if (t<256) {
            UNROLL_ALL for (int r=0;r<16;r++) value+=hist[257*r+t];
            end=qsa_prefix(value,lane);
            if (lane==31) totals[warp]=end;
        }
        BSYNC();
        if (t<256) {
            UNROLL_ALL for (int w=0;w<7;w++) end+=w<warp?totals[w]:0;
            if (end-value<need && need<=end) {
                cutoff=prefix|((255u-(u32)t)<<b);
                take=need-(end-value);
                count=value;
            }
        }
        BSYNC();
        prefix=cutoff;
        need=take;
        mask|=255u<<b;
    }
    if (emit) {
        /* Reuse the idle histogram as two arrays of warp ballots. Keep only
         * the earliest equal keys up to the cutoff rank. No atomic ordering
         * determines the choice of a pool or its output position. */
        u32 *gt=(u32 *)hist,*eq=gt+1024;
        int words=(nv+31)/32;
        for (int i=0;i<nv;i+=1024) {
            int j=i+t;
            u32 key=j<nv?qsa_key(sc[j]):0;
            u32 high=__nvvm_vote_ballot_sync(0xffffffffu,j<nv && key>prefix);
            u32 same=__nvvm_vote_ballot_sync(0xffffffffu,j<nv && key==prefix);
            if (!lane) {
                gt[i/32+warp]=high;
                eq[i/32+warp]=same;
            }
        }
        BSYNC();
        u32 picked=t<words?gt[t]:0,ties=t<words?eq[t]:0;
        if (count!=need) {
            int available=need-qsa_before(__builtin_popcount(ties),lane,warp,totals);
            if (available<=0) ties=0;
            else if (available<__builtin_popcount(ties)) {
                u32 rest=ties;
                for (int j=0;j<available;j++) rest&=rest-1;
                ties^=rest;
            }
        }
        picked|=ties;
        int *cells=MI(g->cells);
        int width=g->kpool,p=DF_STEP(g)[DF_ST_POS],tail=(p+1)%width;
        int out=qsa_before(__builtin_popcount(picked),lane,warp,totals)*width;
        while (picked) {
            int start=(32*t+__builtin_ctz(picked))*width;
            for (int i=0;i<width;i++) cells[out++]=start+i;
            picked&=picked-1;
        }
        if (t<tail) cells[g->max_sel-width+t]=p+1-tail+t;
        return;
    }
    if (count==need) {
        for (int j=t;j<nv;j+=1024) sel[j]=qsa_key(sc[j])>=prefix;
        return;
    }
    /* Only a cutoff tie can require this scan. Include the lowest indices
     * first, even if their equal scores span more than one tile. */
    int before=0;
    for (int i=0;i<nv;i+=1024) {
        const int j=i+t;
        const u32 k=j<nv?qsa_key(sc[j]):0;
        const unsigned ties=__nvvm_vote_ballot_sync(0xffffffffu,j<nv && k==prefix);
        if (!lane) totals[warp]=__builtin_popcount(ties);
        BSYNC();
        const int all=qsa_prefix(totals[lane],lane);
        const int up=__builtin_bit_cast(int,wget(bits_f32((u32)all),lane,warp));
        const int seen=before+up-__builtin_popcount(ties&(0xffffffffu<<lane));
        before+=__builtin_bit_cast(int,wget(bits_f32((u32)all),lane,31));
        BSYNC();
        if (j<nv) sel[j]=k>prefix || (k==prefix && seen<need);
    }
}
