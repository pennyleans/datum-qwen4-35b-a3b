"""Reuse the runtime's exact reduction tree. Change only how the tile reads packed weights."""
from pathlib import Path
import sys
from suite import ROOT


def tile():
    body=(ROOT/'src/df_fwd.cu').read_text().split('DEV void gt_expert_tile(',1)[1].split('\n}',1)[0]
    begin=body.index('u32 ha[4], hb[4], a[4];')
    end=body.index('const float da',begin)
    if body[begin:end].count("gt_words8(")!=2 or body[begin:end].count("gt_planes8(")!=2:
        raise ValueError("inspect tile layout")
    body=body[:begin]+"""u32 a[4];
                            load_pair(wa,k,c,table,&a[0],&a[2]);
                            load_pair(wb,k,c,table,&a[1],&a[3]);
                            """+body[end:]
    return 'DEV void compact_tile('+body.replace('int ty, float *v','const u32 *table, float *v').replace(
        'bs = ty == 1002 ? 116 : 64','bs = 84')+'\n}\n'


if __name__=='__main__':
    Path(sys.argv[1]).write_text(tile())
