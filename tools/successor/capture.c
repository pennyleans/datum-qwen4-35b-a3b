/* Collect routed GT1 activations for a development-only quantizer screen.
 * The first four calibration sequences choose the experts. Subsequent
 * calibration and G0 development tokens use independent reservoirs. */
#define _POSIX_C_SOURCE 200809L
#include "df_card.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

enum { E=2048, F=512, U=8, N=256, SEQ=2048, SELECT=4, TRAIN=16, DEV=8, NL=10, K=2 };
static const int layers[NL]={2,7,14,22,24,27,30,33,36,39};
static const int limits[2]={2048,512};
typedef struct { int pos; float weight, x[E], mid[F]; } sample;
_Static_assert(sizeof(sample)==4*(E+F+2), "record layout");
typedef struct { int n; unsigned rng; sample *items; } reservoir;
static reservoir data[NL][K][2];
static int chosen[NL][K], freq[NL][N], current, index_of[DF_MAX_LAYER], calls[NL];

static void require(int condition,const char *msg){
    if(!condition){fprintf(stderr,"refused: %s\n",msg);exit(3);}
}
static void select_experts(void){
    for(int l=0;l<NL;l++){
        int order[N];
        for(int e=0;e<N;e++){
            int j=e;
            while(j>0 && freq[l][order[j-1]]<freq[l][e]){order[j]=order[j-1];j--;}
            order[j]=e;
        }
        for(int j=0;j<K;j++){
            chosen[l][j]=order[j?N/2:0];
            for(int split=0;split<2;split++){
                reservoir *r=&data[l][j][split];
                r->items=calloc((size_t)limits[split],sizeof(sample));
                require(r->items!=NULL,"reservoir");
                r->rng=(unsigned)(1234567+l*4+j*2+split);
            }
        }
    }
}
static void tap(void *user,int pos,int layer,const float *row,int n){
    (void)user;
    int l=index_of[layer];
    require(l>=0 && l<NL && layers[l]==layer && n==E+U*(F+2) && calls[l]++==pos,"unexpected tap");
    int seen[N]={0};
    for(int i=0;i<U;i++){
        const float *p=row+E+i*(F+2);
        require(p[0]>=0 && p[0]<N && (int)p[0]==p[0] && p[1]>=0 && isfinite(p[1]),"routing");
        int e=(int)p[0];
        require(!seen[e]++,"duplicate expert");
        if(current<SELECT){freq[l][e]++; continue;}
        int split=current>=SELECT+TRAIN;
        for(int j=0;j<K;j++) if(e==chosen[l][j]){
            reservoir *r=&data[l][j][split];
            int a=r->n++;
            if(a>=limits[split]){
                unsigned u=r->rng;
                u^=u<<13; u^=u>>17; u^=u<<5;
                r->rng=u;
                a=(int)(((uint64_t)u*(unsigned)r->n)>>32);
                if(a>=limits[split]) continue;
            }
            sample *q=&r->items[a];
            q->pos=current*SEQ+pos;
            q->weight=p[1];
            memcpy(q->x,row,4*E);
            memcpy(q->mid,p+2,4*F);
        }
    }
}
static void write_samples(void){
    FILE *catalog=fopen("routes.csv","wx");
    require(catalog!=NULL,"catalog");
    fprintf(catalog,"layer,rank,expert,selection_count,split,routed,kept\n");
    for(int l=0;l<NL;l++) for(int j=0;j<K;j++) for(int k=0;k<2;k++){
        int e=chosen[l][j];
        reservoir *r=&data[l][j][k];
        int kept=r->n>limits[k]?limits[k]:r->n;
        char file[96];
        snprintf(file,sizeof file,"L%d-E%d-%d.bin",layers[l],e,k);
        FILE *out=fopen(file,"wbx");
        require(out && fwrite(r->items,sizeof(sample),(size_t)kept,out)==(size_t)kept && !fclose(out),"record output");
        fprintf(catalog,"%d,%d,%d,%d,%d,%d,%d\n",layers[l],j?129:1,e,freq[l][e],k,r->n,kept);
        free(r->items);
    }
    require(!fclose(catalog),"catalog output");
}
int main(int argc,char **argv){
    require(argc==4,"capture PTX MODEL TABLE < development.ids");
    char err[256],name[128];
    uint8_t sha[32],want[DF_MAX_LAYER]={0};
    df_model_direct(1);
    df_model *m=df_model_load((const char **)(argv+2),2,err,sizeof(err));
    require(m!=NULL,err);
    require(m->n_embd==E && m->n_ff_exp==F && m->n_used==U && m->n_expert==N && m->n_layer==40,"GT1 dimensions");
    require(!df_card_options(DF_CARD_BLOCK,DF_CARD_WIDE,DF_CARD_DEEP,DF_CARD_F32_DOWN,
                             DF_CARD_PAR,DF_CARD_FUSE) && !df_card_kv(8) && !df_card_last_slots(512),"options");
    df_card_host_release(1);
    df_card *c=df_card_new(m,SEQ,argv[1],name,sizeof name,sha);
    require(c!=NULL,"load");
    df_model_release_host(m);
    for(int j=0;j<NL;j++){want[layers[j]]=1;index_of[layers[j]]=j;}
    df_card_ffn_tap(c,want,tap,NULL);
    fprintf(stderr,"device %s\n",name);
    for(current=0;current<SELECT+TRAIN+DEV;current++){
        if(current==SELECT) select_experts();
        int32_t ids[SEQ];
        for(int k=0;k<SEQ;k++) require(scanf("%d",ids+k)==1 && ids[k]>=0 && ids[k]<m->n_vocab,"input");
        memset(calls,0,sizeof calls);
        df_card_reset(c);
        require(!df_card_prefill(c,ids,SEQ,SEQ,NULL,NULL),"prefill");
        for(int j=0;j<NL;j++) require(calls[j]==SEQ,"missing tap");
        fprintf(stderr,"sequence %d of %d\n",current+1,SELECT+TRAIN+DEV);
    }
    char extra[2];
    require(scanf("%1s",extra)==EOF && !ferror(stdin),"trailing tokens");
    write_samples();
    df_card_free(c);
    df_model_free(m);
    return 0;
}
