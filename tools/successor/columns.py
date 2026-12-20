"""Replay real expert group sizes and validate the separate synthetic GPU projection test."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from census import load
from hardware import LIVE
from run import HERE, sha

BATCHES=(32,64,128,256,512,1024)
MODES=('fixed32','fixed8','fixed16','adaptive8','adaptive16')
LAYERS=('gate1','gate2','down2')
WIDTHS=(0,4,8,12,16,24,32)


def hist(counts):
    """Return a histogram of nonempty groups. An expert may need several full groups."""
    x=np.asarray(counts)
    if x.size==0 or not np.issubdtype(x.dtype,np.integer) or x.min()<0 or x.max()>1024:
        raise ValueError('bad expert counts')
    h=np.bincount((x%32).ravel(),minlength=33)
    h[0]=0
    h[32]=(x//32).sum()
    if np.arange(33)@h!=x.sum():raise ValueError('lost choice')
    return h


def occupancy(picks,batch):
    n,seq,layers,k=picks.shape
    if batch not in BATCHES or (seq,layers,k)!=(2048,40,8) or picks.dtype!=np.uint8:
        raise ValueError('wrong trace shape or batch')
    by_layer=picks.reshape(-1,batch,40,8).transpose(0,2,1,3).reshape(-1,8*batch)
    counts=np.bincount((by_layer+np.arange(len(by_layer))[:,None]*256).ravel(),
                       minlength=len(by_layer)*256)
    h=hist(counts)
    groups=int(h.sum())
    bins=[int(h[1:9].sum()),int(h[9:17].sum()),int(h[17:].sum())]
    kept=sum(sz*cnt for sz,cnt in zip((8,16,32),bins))
    if not picks.size<=kept<=32*groups or int(h@np.arange(33))!=n*seq*layers*k:
        raise ValueError('wrong route count')
    return dict(groups=groups,width_bins=bins,useful_columns=picks.size,
                allocated_columns=32*groups,adaptive_columns=kept,skipped=1-kept/(32*groups),
                histogram=h[1:].tolist())


def measurements(path,names):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    values={}
    count=0
    for layer,label in enumerate(LAYERS):
        values[label]={}
        for width in WIDTHS:
            times={key:[] for key in names}
            count_per=(32*width if width else 528)*(2048 if layer==2 else 512)
            for turn in range(6 if width else 1):
                for k in (reversed(range(len(names))) if turn%2 else range(len(names))):
                    if count==len(rows):raise ValueError('missing GPU measurement')
                    record=rows[count]
                    key=tuple(int(record[m]) for m in ('projection','columns','module','repeat','outputs'))
                    us=float(record['us'])
                    if key!=(layer,width,k,turn,count_per) or not math.isfinite(us) or us<=0:
                        raise ValueError('wrong GPU result order, size or time')
                    times[names[k]].append(us)
                    count+=1
            values[label][str(width)]=dict(outputs=count_per,us={k:median(v) for k,v in times.items()})
    if count!=len(rows):raise ValueError('unexpected GPU data')
    return values


def report(root):
    raw=LIVE/'columns'
    trace=root/'control/picks.dat'
    pinned=json.loads((HERE/'receipts/activation/census.json').read_bytes())
    if sha(trace)!=pinned['trace']:raise ValueError('route trace changed')
    picks=load(trace,root/'results')[0]
    if picks.size!=pinned['routes']:raise ValueError('choice count')
    result={w:occupancy(picks,w) for w in BATCHES}
    f=measurements(raw/'micro.csv',MODES[:3])
    s=measurements(raw/'split.csv',MODES)
    pins=(raw/'split.sha').read_text().splitlines()
    if (raw/'micro.sha').read_text().splitlines()!=pins[:4] or len(pins)!=6:
        raise ValueError('different original modules')
    for i,key in [(1,'combo'),(4,'narrow')]:
        hashes={k:h for h,k in (s.split() for s in (LIVE/(key+'.manifest')).read_text().splitlines())}
        if pins[i].split()[0]!=hashes['ptx/df_fwd80.ptx']:raise ValueError('different prefill binary')
    return dict(trace=pinned['trace'],work=result,fixed=f,split=s)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    print(json.dumps(report(p.parse_args().root),indent=2,allow_nan=False))
