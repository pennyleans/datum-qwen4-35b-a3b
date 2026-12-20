/* Store expert IDs and the normalized squared routing mass in each split. */
#define _POSIX_C_SOURCE 200809L
#include "df_card.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int current,calls[40];
static unsigned char picks[2048][40][8];
static double energy[2][40][256];

static void need(int ok,const char *s){
    if(!ok){fprintf(stderr,"refused: %s\n",s);exit(2);}
}

void collect_picks(int layer,int pos,const int *ids,const float *scores){
    need(layer>=0 && layer<40 && pos>=0 && pos<2048 && calls[layer]++==pos,"tap alignment");
    float mass[32]={0};
    for(int i=0;i<8;i++){
        need(ids[i]>=0 && ids[i]<256 && scores[i]>=0 && isfinite(scores[i]),"pick");
        for(int j=0;j<i;j++) need(ids[i]!=ids[j],"duplicate pick");
        mass[i]=scores[i];
        picks[pos][layer][i]=(unsigned char)ids[i];
    }
    const float tot=df_tree32(mass);
    need(tot>=0x1p-14f,"routing mass");
    for(int i=0;i<8;i++){
        const double v=scores[i]/tot;
        energy[current>=20][layer][ids[i]]+=v*v;
    }
}

int main(int argc,char **argv){
    need(argc==4,"routing PTX MODEL TABLE");
    char err[256],name[128];
    uint8_t sha[32];
    df_model_direct(1);
    df_model *m=df_model_load((const char **)(argv+2),2,err,sizeof(err));
    need(m!=NULL,err);
    need(m->n_used==8 && m->n_expert==256 && m->n_layer==40,"model");
    need(!df_card_options(DF_CARD_BLOCK,DF_CARD_WIDE,DF_CARD_DEEP,DF_CARD_F32_DOWN,
                          DF_CARD_PAR,DF_CARD_FUSE) && !df_card_kv(8) && !df_card_last_slots(512),"options");
    df_card_host_release(1);
    df_card *c=df_card_new(m,2048,argv[1],name,sizeof name,sha);
    need(c!=NULL,"device");
    df_model_release_host(m);
    fprintf(stderr,"device %s\n",name);
    for(current=0;current<28;current++){
        int32_t ids[2048];
        for(int j=0;j<2048;j++) need(scanf("%d",ids+j)==1 && ids[j]>=0 && ids[j]<m->n_vocab,"input");
        memset(calls,0,sizeof calls);
        df_card_reset(c);
        need(!df_card_prefill(c,ids,2048,2048,NULL,NULL),"prefill");
        for(int l=0;l<40;l++) need(calls[l]==2048,"missing picks");
        need(fwrite(picks,sizeof(picks),1,stdout)==1,"write");
        fprintf(stderr,"sequence %d of 28\n",current+1);
    }
    char extra[2];
    need(scanf("%1s",extra)==EOF && !ferror(stdin),"trailing tokens");
    need(fwrite(energy,sizeof(energy),1,stdout)==1 && !fflush(stdout),"mass");
    df_card_free(c);
    df_model_free(m);
    return 0;
}
