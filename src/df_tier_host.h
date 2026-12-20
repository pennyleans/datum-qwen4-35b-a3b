/* GT1-only, experimental. The backing bank is a private copy, so the file
 * mappings can be released normally. Physical indices fit in 32 bits. */
#include "df_tier.h"
#include "tier_layout.h"

static void tier_open(df_card *c) {
    const df_model *m=c->m;
    if (!m->gt || m->n_layer!=40 || m->n_expert!=256 || m->n_used!=8 ||
        m->n_embd!=2048 || m->n_ff_exp!=512) refuse("GT1 placement needs the 40-layer GT1 trunk",0);
    c->tier_plan=kfn("k_tier_plan");
    c->tier_fill=kfn("k_tier_fill");
#ifdef DF_TIER_STEP
#ifdef DF_TIER_ROUTE
    c->tier_step=kfn("k_tier_route");
#else
    c->tier_step=kfn("k_tier_step");
#endif
#ifdef DF_TIER_RESOLVE
#ifdef DF_TIER_DIRECT
    c->tier_mix=kfn("k_tier_mix_direct");
#else
    c->tier_mix=kfn("k_tier_mix_picked");
#endif
    c->tier_gate[0]=kfn("k_tier_gate1");
    c->tier_gate[1]=kfn("k_tier_gate2");
#else
    c->tier_mix=kfn("k_tier_mix");
#endif
#endif
#ifdef DF_TIER_PIPE
    if (c->mma) {
        int (CU_API *stream)(void **,unsigned)=lib_sym(cu_lib,"cuStreamCreate");
        int (CU_API *event)(void **,unsigned)=lib_sym(cu_lib,"cuEventCreate");
        c->tier_record=lib_sym(cu_lib,"cuEventRecord");
        c->tier_wait=lib_sym(cu_lib,"cuStreamWaitEvent");
        c->tier_drop_stream=lib_sym(cu_lib,"cuStreamDestroy_v2");
        c->tier_drop_event=lib_sym(cu_lib,"cuEventDestroy_v2");
        if (!stream || !event || !c->tier_record || !c->tier_wait || !c->tier_drop_stream ||
            !c->tier_drop_event || stream(&c->tier_stream,1)) refuse("GT1 transfer stream",0);
        for (int i=0;i<3;i++) if (event(&c->tier_ready[i],2)) refuse("GT1 transfer event",i);
        c->tier_pair=kfn("k_tier_pair");
        c->tier_down=kfn("k_tier_down");
        c->tier_hot=kfn_m("k_tier_hot_m");
        c->tier_late=kfn_m("k_tier_late_m");
    }
#else
    if (c->mma) (void)kfn_m("k_tier_v1_m");
#endif
    int (CU_API *map)(cu_ptr *,void *,unsigned)=
        (int (CU_API *)(cu_ptr *,void *,unsigned))lib_sym(cu_lib,"cuMemHostGetDevicePointer_v2");
    if (!map) refuse("mapped host memory unavailable",0);
    size_t ga=0,da=0,backing=0,original=0;
    df_tier rows[40]={0};
    for (int i=0;i<40;i++) {
        const df_layer *y=&m->L[i];
        const int g=(i<10 || i>=35)?256*1024:464*1024,d=464*1024;
        const int cut=df_tier_layout[10240+i],back=df_tier_layout[10280+i];
        if (!cut || back<=cut || !y->gate_exps || !y->up_exps || !y->down_exps || y->gate_up_exps ||
            y->gate_exps->type!=(g==d?DF_GT2_XS:DF_GT1_XS) || y->up_exps->type!=y->gate_exps->type ||
            y->down_exps->type!=DF_GT2_XS || y->gate_exps->bytes!=256u*g ||
            y->up_exps->bytes!=256u*g || y->down_exps->bytes!=256u*d)
            refuse("wrong GT1 weight layout",i);
        df_tier *s=&rows[i];
        s->gstride=g; s->dstride=d; s->slots=back-cut; s->backed=back; s->clock=256;
        if (ga<(size_t)cut*g) ga=(size_t)cut*g;
        if (da<(size_t)cut*d) da=(size_t)cut*d;
        original+=256u*(2*g+d);
    }
    /* Reserve the start of each arena for the largest possible overflow.
       Layers consume these in order. Both gate arrays have identical offsets. */
    for (int i=0;i<40;i++) {
        df_tier *s=&rows[i];
        const int cut=s->backed-s->slots;
        s->gbeg=(int)((ga+s->gstride-1)/s->gstride);
        s->dbeg=(int)((da+s->dstride-1)/s->dstride);
#ifdef DF_TIER_GROUP
        /* One group carries two unsigned physical IDs and the refill bit. */
        if (s->gbeg+256-cut>32768 || s->dbeg+256-cut>65536)
            refuse("packed expert index exceeds group width",i);
#endif
        ga=(size_t)(s->gbeg+256-cut)*s->gstride;
        da=(size_t)(s->dbeg+256-cut)*s->dstride;
        int used[256]={0};
        for (int j=0;j<256;j++) {
            int e=df_tier_layout[256*i+j];
            if (used[e]++) refuse("duplicate GT1 placement",i);
            s->rank[e]=j;
            s->slot[e]=j<s->backed?-1:j-cut;
            s->owner[j]=-1;
            s->age[j]=255-j;
            if (j>=s->backed) {
                s->gates[e]=s->gbeg+j-cut;
                s->downs[e]=s->dbeg+j-cut;
            }
        }
    }
    cu_ptr gate=dev_alloc(ga),up=dev_alloc(ga),down=dev_alloc(da);
    DIAG(c->bytes+=2*ga+da);
    for (int i=0;i<40;i++) {
        const df_layer *y=&m->L[i];
        const df_tensor *t[3]={y->gate_exps,y->up_exps,y->down_exps};
        df_tier *s=&rows[i];
        s->gate=gate; s->up=up; s->down=down;
        const int g=s->gstride,d=s->dstride;
        size_t stride=2*g+d,n=stride*s->backed;
        uint8_t *cpu=pin_alloc(n);
        if (!cpu || map(&s->host,cpu,0)) refuse("GT1 pinned backing bank",i);
        c->tier_host[i]=cpu;
        backing+=n;
        for (int k=0;k<3;k++) {
            size_t step=(size_t)(k==2?d:g);
            cu_ptr base=k==2?down:(k?up:gate);
            const uint8_t *a=file_bytes(c,t[k]->data,t[k]->bytes);
            if (m->gt_card_check) {
                char msg[256];
                int el,bb=df_type_block(t[k]->type,&el);
                if (df_model_gt_check(t[k],a,0,t[k]->bytes/(size_t)bb,msg,sizeof msg)) refuse_bank(msg);
            }
            for (int e=0;e<256;e++) {
                const uint8_t *src=a+step*e;
                if (s->rank[e]<s->backed) memcpy(cpu+stride*s->rank[e]+k*g,src,step);
                else htod(base+step*(k==2?s->downs[e]:s->gates[e]),src,step);
            }
            if (n_seen==2048) refuse("tensor table full",0);
            seen[n_seen].t=t[k]; seen[n_seen].pl=0; seen[n_seen++].p=base;
            drop(c,t[k]->data,t[k]->bytes);
        }
        c->tier_data[i]=put(c,s,sizeof *s);
    }
    fprintf(stderr,"GT1 placement original=%zu physical=%zu pinned=%zu metadata=%zu\n",
            original,2*ga+da,backing,sizeof rows);
}

#ifdef DF_TIER_PIPE
/* This stream never touches the next layer until the default stream has
   consumed the previous layer's shared overflow region. */
static void tier_start(df_card *c,void **args) {
    void *s=c->tier_stream, **ev=c->tier_ready;
    int r=c->tier_record(ev[0],NULL);
    if (!r) r=c->tier_wait(s,ev[0],0);
    if (!r) r=cu.launch(c->tier_pair,12,1,1,256,1,1,0,s,args,NULL);
    if (!r) r=c->tier_record(ev[1],s);
    if (!r) r=cu.launch(c->tier_down,12,1,1,256,1,1,0,s,args,NULL);
    if (!r) r=c->tier_record(ev[2],s);
    if (r) refuse("GT1 prefill transfer",r);
    DIAG(c->launches+=2);
}

static void tier_join(df_card *c,int i) {
    int r=c->tier_wait(NULL,c->tier_ready[i],0);
    if (r) refuse("GT1 transfer wait",r);
}
#endif
