"""Choose layer capacities from replayed calibration misses, at fixed host and GPU bytes."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from census import SIZE, MIB, LAYERS, SEQ, USED, load
from run import HERE, sha
from suite import digest

WARM=HERE/'receipts/activation/warm.layout'
BATCHES=(1,64,128,256)


def trace_costs(binary,layout,trace):
    n=len(trace)
    if trace.shape!=(n,SEQ,LAYERS,USED) or trace.dtype!=np.uint8 or n not in (8,20):
        raise ValueError('bad trace geometry')
    raw=subprocess.check_output([binary.resolve()],input=str(n).encode()+b'\n'+layout+trace.tobytes())
    rows=np.fromstring(raw,sep=' ',dtype=np.int64).reshape(-1,4)
    costs=np.full((4,40,256),-1,dtype=np.int64)
    for l,b,c,k in rows:
        if not 0<=l<40 or not 0<c<layout[-40+l] or not 0<=k<=n*SEQ*USED:
            raise ValueError('bad traffic')
        i=BATCHES.index(b)
        if costs[i,l,c]!=-1:
            raise ValueError('duplicate measurement')
        costs[i,l,c]=k
    if len(rows)!=4*sum(k-1 for k in layout[-40:]):
        raise ValueError('missing choices')
    return costs


def allot(curves,target):
    """Minimize missed records at an exact count. Each layer has a contiguous range."""
    if not curves or not 0<target<=sum(len(c) for c in curves):
        raise ValueError('infeasible budget')
    total=np.full(target+1,np.inf)
    total[0]=0
    take=[]
    for values in curves:
        if not len(values) or not np.isfinite(values).all() or min(values)<0:
            raise ValueError('malformed cost')
        new=np.full_like(total,np.inf)
        selection=np.zeros(target+1,dtype=int)
        for n,cost in enumerate(values[:target],1):
            option=total[:-n]+cost
            better=option<new[n:]
            selection[n:][better]=n
            np.minimum(new[n:],option,out=new[n:])
        take.append(selection)
        total=new
    if not np.isfinite(total[target]):
        raise ValueError('no feasible allocation')
    result=[]
    for s in reversed(take):
        result.append(s[target])
        target-=result[-1]
    return result[::-1]


def fit(layout,costs):
    cut=np.array(list(layout[-80:-40]),dtype=int)
    # Equal weight for decode and the mean over the three prefill batch sizes.
    mix=costs[0]*3+costs[1:].sum(0)
    # Keep cuts fixed per contiguous run so alignment gaps cannot grow.
    for layers in (np.arange(10),np.arange(10,35),np.arange(35,40)):
        cap=cut[layers].max()
        curves=[mix[l,1:min(cap+1,layout[-40+l])] for l in layers]
        cut[layers]=allot(curves,int(cut[layers].sum()))
    result=layout[:-80]+bytes(cut.tolist())+layout[-40:]
    return result


def arena(layout):
    counts=list(layout[-80:-40])
    g=[256 if l<10 or l>=35 else 464 for l in range(40)]
    def used(width):
        peak=max(q*w for q,w in zip(counts,width))
        for w,q in zip(width,counts):
            peak=((peak+w-1)//w+256-q)*w
        return peak
    return (used(g)*2+used([464]*40))*1024


def report(costs,layout,n):
    c=np.array(list(layout[-80:-40]),dtype=int)
    count=costs[:,np.arange(40),c]
    if (count<0).any():
        raise ValueError('invalid allocation')
    traffic=(count*SIZE[:,0]).sum(1)
    return {str(b):float(x)/MIB/n/(SEQ-512) for b,x in zip(BATCHES,traffic)}


def measure(binary,path,capture):
    meta=json.loads(WARM.with_suffix('.json').read_text())
    if sha(WARM)!=meta['layout'] or sha(path)!=meta['trace']:
        raise ValueError('wrong calibration')
    dev,_,_,_=load(path,capture)
    warm=WARM.read_bytes()
    cal=np.fromfile(path,np.uint8,count=20*SEQ*LAYERS*USED).reshape(20,SEQ,LAYERS,USED)
    costs=trace_costs(binary,warm,cal)
    trial=fit(warm,costs)
    if arena(warm)!=10738532352 or arena(trial)>arena(warm):
        raise ValueError('changed backing budget')
    test=trace_costs(binary,warm,dev)
    old=report(test,warm,8)
    if any(abs(old[str(r['batch'])]-r['warm_mib'])>1e-12 for r in meta['results']):
        raise ValueError('disagreement with slot simulator')
    return dict(trace=meta['trace'],calibration_tokens=20*SEQ,scored_dev_tokens=8*(SEQ-512),
                rebalanced_layers=sum(a!=b for a,b in zip(trial,warm)),
                old=dict(layout=digest(warm),arena=arena(warm),cal=report(costs,warm,20),dev=old),
                new=dict(layout=digest(trial),arena=arena(trial),cal=report(costs,trial,20),
                         dev=report(test,trial,8))),trial


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','trace','capture','layout'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    result,layout=measure(a.binary,a.trace,a.capture)
    with a.layout.open('xb') as f:
        f.write(layout)
    print(json.dumps(result,indent=2))
