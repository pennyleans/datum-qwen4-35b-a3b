"""Replay the GT1 router. Choose every static policy on calibration only."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np

from responses import catalog, read
from run import sha

SEQ,LAYERS,USED,EXPERTS=2048,40,8,256
MIB=1<<20
SIZE=np.broadcast_to(np.array([976]*10+[1392]*25+[976]*5)[:,None]*1024,(LAYERS,EXPERTS))
N=28*SEQ*LAYERS*USED


def counts(picks):
    return np.stack([np.bincount(picks[:,:,l].ravel(),minlength=EXPERTS) for l in range(LAYERS)])


def load(path,capture):
    if path.stat().st_size!=N+2*LAYERS*EXPERTS*8:
        raise ValueError('wrong trace length')
    ids=np.fromfile(path,np.uint8,count=N).reshape(28,SEQ,LAYERS,USED)
    if (np.diff(np.sort(ids,axis=-1),axis=-1)==0).any():
        raise ValueError('repeated expert')
    mass=np.fromfile(path,'<f8',offset=N).reshape(2,LAYERS,EXPERTS)
    if not np.isfinite(mass).all() or (mass<0).any():
        raise ValueError('unusable mass')
    freq,train,test=map(counts,[ids[:4],ids[4:20],ids[20:]])
    for energy,number,n in zip(mass,(freq+train,test),(20,8)):
        rate=energy.sum(1)/(n*SEQ)
        if (energy>number+1e-6).any() or (rate<1/USED-1e-6).any() or (rate>1.000001).any():
            raise ValueError('bad normalization')
    for pair in catalog(capture):
        for r in pair:
            l,e,k=r['layer'],r['expert'],r['split']
            if (e!=np.argsort(-freq[l],kind='stable')[r['rank']-1] or
                freq[l,e]!=r['selection_count'] or (train,test)[k][l,e]!=r['routed']):
                raise ValueError('census disagrees with capture')
            pos=read(capture,r)['pos']
            if not np.all((ids.reshape(-1,LAYERS,USED)[pos,l]==e).any(axis=-1)):
                raise ValueError('sample alignment')
    return ids[20:],freq+train,test,mass


def choose(price,benefit,target):
    # Rank once. Ties use layer then expert number.
    valid=np.flatnonzero(benefit)
    rank=valid[np.argsort(price.ravel()[valid]/benefit.ravel()[valid],kind='stable')]
    take=np.searchsorted(np.cumsum(benefit.ravel()[rank]),target)+1
    if target<=0 or take>len(rank):
        raise ValueError('infeasible cut')
    selected=np.zeros(benefit.shape,bool)
    selected.flat[rank[:take]]=True
    return selected


def fixed(mask,benefit,test,energy):
    def pct(x):
        return 100*float(x[mask].sum())/float(x.sum())
    return dict(experts=int(mask.sum()),saved_mib=int(benefit[mask].sum())/MIB,
                routes_pct=pct(test),squared_mass_pct=pct(energy))


def cache(seq,sizes,capacity):
    """Ideal byte-addressable LRU. Refill one expert on miss. No fragmentation or overlap cost."""
    pool=OrderedDict()
    remaining=capacity
    traffic=np.zeros(len(seq),np.int64)
    for i,block in enumerate(seq):
        for key in block:
            if key in pool:
                pool.move_to_end(key)
                continue
            n=sizes[key]
            if n>capacity:
                raise ValueError('cache too small')
            while n>remaining:
                remaining+=pool.popitem(last=False)[1]
            pool[key]=n
            remaining-=n
            traffic[i]+=n
    return traffic


def replay(dev,mask):
    # First 512 tokens represent prompt traffic. Reset between documents.
    keys=dev.astype(np.int32)+np.arange(LAYERS)[None,None,:,None]*EXPERTS
    sizes=SIZE.ravel().tolist()
    cold=SIZE*mask
    fixed_bytes=cold.ravel()[keys].sum(axis=(2,3))
    global_bytes=np.stack([cache(x.reshape(SEQ,-1).tolist(),sizes,int(SIZE.sum()-cold.sum())) for x in keys])
    layer_bytes=np.zeros_like(global_bytes)
    for l in range(LAYERS):
        cap=int(SIZE[l].sum()-cold[l].sum())
        if not cap:
            layer_bytes+=USED*sizes[l*EXPERTS]
        else:
            for i,x in enumerate(keys):
                layer_bytes[i]+=cache(x[:,l].tolist(),sizes,cap)
    report={}
    for k,z in [('static',fixed_bytes),('global_lru',global_bytes),('layer_lru',layer_bytes)]:
        warm=z[:,512:]/MIB
        report[k]=dict(warm_mib=float(warm.mean()),p95_mib=float(np.percentile(warm,95)),
                       peak_mib=float(warm.max()),per_doc_mib=warm.mean(1).tolist())
    for b in [32,128,512]:
        # Lower bound for staging cold bytes once per distinct expert in the batch.
        total=sum(cold.ravel()[np.unique(x)].sum() for x in keys.reshape(-1,b*LAYERS*USED))
        report['static_batch_'+str(b)]=float(total)/(len(dev)*SEQ*MIB)
    return report


def evaluate(path,capture):
    ids,cal,test,mass=load(path,capture)
    mid=(SIZE==1392*1024)
    result=dict(trace=sha(path),train_tokens=20*SEQ,dev_tokens=len(ids)*SEQ,routes=int(test.sum()),
                original_mib=int(SIZE.sum())/MIB,policies={})
    for cut in [1024,2048]:
        policies={}
        # Only middle layers can shrink by replacing a pair of 116-byte matrices.
        for label,benefit in [('gate_up_vq9',mid*256*1024),('gate_up_ternary',mid*416*1024),
                              ('all_ternary',SIZE-3*256*1024),('all_vq9',np.maximum(SIZE-3*336*1024,0))]:
            if benefit.sum()>=cut*MIB:
                mask=choose(mass[0],benefit,cut*MIB)
                policies[label]=fixed(mask,benefit,test,mass[1])
        mask=choose(cal*SIZE,SIZE,cut*MIB)
        policies['host']=fixed(mask,SIZE,test,mass[1])
        policies['host']['traffic']=replay(ids,mask)
        result['policies'][str(cut)]=policies
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace',type=Path)
    p.add_argument('capture',type=Path)
    a=p.parse_args()
    print(json.dumps(evaluate(a.trace,a.capture),allow_nan=False,indent=2))
