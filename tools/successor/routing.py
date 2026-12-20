"""Build a disposable route recorder against the private GT1 baseline. Leave runtime sources alone."""
from pathlib import Path
import sys
from suite import ROOT

HOOK="""
extern void collect_picks(int layer,int pos,const int *ids,const float *scores);
    {
        const int positions=c->nb?c->nb:1;
        wait_all();
        for (int b=0;b<positions;b++) {
            int ids[8];
            float probs[8];
            cu_ptr offset=c->so+(cu_ptr)b*c->slab;
            dtoh(ids,g->pick+offset,sizeof ids);
            dtoh(probs,g->pw+offset,sizeof probs);
            collect_picks((int)(L-c->L),c->pos+b,ids,probs);
        }
    }
"""

if __name__=='__main__':
    text=(ROOT/'src/df_card.c').read_text()
    marker='    if (mpass(c) && L->ffn_m && !TAPPED(c, L))'
    if text.count(marker)!=1:
        raise ValueError("check route location")
    Path(sys.argv[1]).write_text(text.replace(marker,HOOK+marker))
