"""Estimate how much repeated expert traffic can be avoided at fixed capacity."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from allocation import WARM,BATCHES
from census import SIZE,MIB,SEQ,LAYERS,USED,load
from run import sha

# Protect a hit longer than a first admission. Values are in input tokens.
BONUS=(0,16,64,256,1024)


def future_floor(passes,slots,warm):
    """Relax slot protection. After a pass, keep the nearest future requests."""
    future={}
    upcoming=[]
    for pos,ids in reversed(passes):
        if pos<warm:break
        upcoming.append([future.get(e,SEQ) for e in ids])
        future.update(dict.fromkeys(ids,pos))
    seen={e for pos,ids in passes if pos<warm for e in ids}
    cache={e:future[e] for e in seen.intersection(future)}
    if len(cache)>slots:
        cache={e:cache[e] for e in sorted(cache,key=cache.get)[:slots]}
    misses=0
    for pos,ids in passes:
        if pos<warm:continue
        misses+=sum(e not in cache for e in ids)
        cache.update(zip(ids,upcoming.pop()))
        if len(cache)>slots:
            cache={e:cache[e] for e in sorted(cache,key=cache.get)[:slots]}
    return misses


def policy(passes,slots,warm,bonus):
    """Keep every hit until the pass ends. Admit misses in request order."""
    cache={}
    misses=0
    for pos,ids in passes:
        missing=[]
        for i,e in enumerate(ids):
            if e in cache:
                cache[e]=(pos+bonus,0,i)
            else:
                missing.append(e)
        if not missing:continue
        if pos>=warm:misses+=len(missing)
        eligible=cache.keys()-ids
        count=min(len(missing),slots-len(cache)+len(eligible))
        evict=len(cache)+count-slots
        if evict>0:
            for e in sorted(eligible,key=cache.get)[:evict]:
                del cache[e]
        for i,e in enumerate(missing[:count]):
            cache[e]=(pos,1,i)
    return misses


def replay(data,layout,bonuses,oracle):
    n=len(data)
    if data.shape!=(n,SEQ,LAYERS,USED) or data.dtype!=np.uint8:
        raise ValueError('invalid picks')
    costs=defaultdict(int)
    for layer in range(LAYERS):
        width=int(SIZE[layer,0])
        backed=layout[10280+layer]
        slots=backed-layout[10240+layer]
        unused=layout[layer*256+backed:(layer+1)*256]
        for doc in data:
            for batch in BATCHES:
                raw=doc[:,layer,:].tobytes()
                span=batch*USED
                passes=[]
                for i in range(0,len(raw),span):
                    cold=raw[i:i+span].translate(None,unused)
                    if cold:passes.append((i//USED,tuple(dict.fromkeys(cold))))
                for bonus in bonuses:
                    costs[batch,bonus]+=width*policy(passes,slots,512,bonus)
                if oracle:
                    costs[batch,-1]+=width*future_floor(passes,slots,512)
    return {str(b):{str(k):costs[b,k]/MIB/n/(SEQ-512)
                    for k in (*bonuses,*([-1] if oracle else []))} for b in BATCHES}


def evaluate(trace,capture):
    prior=json.loads((WARM.parent.parent/'live/rebalance.json').read_bytes())
    if sha(trace)!=prior['trace'] or sha(WARM)!=prior['old']['layout']:
        raise ValueError('unexpected trace or slot map')
    layout=WARM.read_bytes()
    cal=np.fromfile(trace,np.uint8,count=20*SEQ*LAYERS*USED).reshape(20,SEQ,LAYERS,USED)
    trials=replay(cal,layout,BONUS,False)
    # Use one common policy for all modes. Decode and prefill get equal weight.
    def cost(k):
        return 3*trials['1'][str(k)]+sum(trials[str(b)][str(k)] for b in BATCHES[1:])
    selected=min(BONUS,key=cost)
    dev=load(trace,capture)[0]
    measured=replay(dev,layout,sorted({0,selected}),True)
    for b,rows in measured.items():
        if rows['0']!=prior['old']['dev'][b] or trials[b]['0']!=prior['old']['cal'][b]:
            raise ValueError(('queue disagrees with existing traffic measurements',b,rows['0'],prior['old']['dev'][b],trials[b]['0'],prior['old']['cal'][b]))
        if min(rows.values())!=rows['-1']:
            raise ValueError('invalid traffic bound')
    return dict(trace=prior['trace'],layout=sha(WARM),scored_dev_tokens=len(dev)*(SEQ-512),
                calibration=trials,bonus_tokens=selected,development=measured)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace',type=Path)
    ap.add_argument('capture',type=Path)
    args=ap.parse_args()
    print(json.dumps(evaluate(args.trace,args.capture),indent=2,allow_nan=False))
