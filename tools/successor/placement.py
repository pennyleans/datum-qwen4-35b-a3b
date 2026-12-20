"""Build a bounded hot set plus a layer-local cache. All requests in a batch coexist."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import struct
import numpy as np
from census import load, choose, MIB, SIZE, SEQ, LAYERS
from responses import gg
from run import sha, TARGETS


class Slots:
    def __init__(self,order,cut,backing):
        if not 0<cut<backing<=len(order) or len(set(order))!=len(order):
            raise ValueError("bad capacity")
        self.free=backing-cut
        self.hot=set(order[backing:])
        self.backed=list(order[:backing])
        self.live=OrderedDict()

    def visit(self,req):
        # Protect every requested hit before replacing a slot. Overflow lives until batch end.
        keys=[k for k in dict.fromkeys(req) if k not in self.hot]
        missing=[k for k in keys if k not in self.live]
        for k in keys:
            if k in self.live:
                self.live.move_to_end(k)
        steps=[]
        spills=0
        for k in missing:
            if self.free:
                self.free-=1
                dst=self.free
            elif next(iter(self.live)) in keys:
                dst=len(self.live)+spills
                spills+=1
                steps.append((k,dst))
                continue
            else:
                dst=self.live.popitem(last=False)[1]
            self.live[k]=dst
            steps.append((k,dst))
        if len(set(self.live.values()))!=len(self.live) or len(set(x[1] for x in steps))!=len(steps):
            raise ValueError("slot conflict")
        return steps,spills


def simulate(ids,cal,cut,ram,batch,suffix):
    if batch<1 or SEQ%batch or 512%batch or suffix%batch or not 0<suffix<=SEQ:
        raise ValueError('batch')
    masks=[choose(cal*SIZE,SIZE,n*MIB) for n in (cut,ram)]
    total=np.zeros((len(ids),SEQ//batch),np.int64)
    spill_peak=0
    # Count the requested suffix only after simulating the complete prefix.
    events=[]
    for l in range(LAYERS):
        size=int(SIZE[l,0])
        order=np.argsort(cal[l],kind='stable').tolist()
        cold,back=[int(x[l].sum()) for x in masks]
        if any(set(order[:n])!=set(np.flatnonzero(mask[l])) for n,mask in zip((cold,back),masks)):
            raise ValueError("ranking mismatch")
        chunks=[]
        for j,doc in enumerate(ids):
            state=Slots(order,cold,back)
            for k,row in enumerate(doc[:,l].reshape(-1,batch*8)):
                steps,overflow=state.visit(row.tolist())
                total[j,k]+=size*len(steps)
                spill_peak=max(spill_peak,size*overflow)
                if (k+1)*batch>SEQ-suffix and steps:
                    chunks.append(steps)
        events.append((order[:back],chunks))
    # One shared overflow region serves all layers serially.
    warm=total[:,512//batch:]/(MIB*batch)
    removed,backed=[int((mask*SIZE).sum()) for mask in masks]
    reserve=int(np.max((masks[0]*SIZE).sum(1)))
    report=dict(batch=batch,overflow_reserve_mib=reserve/MIB,guaranteed_block_cut_mib=(removed-reserve)/MIB,removed_mib=removed/MIB,host_mib=backed/MIB,
                max_spill_mib=spill_peak/MIB,net_mib=(removed-spill_peak)/MIB,
                warm_mib=float(warm.mean()),p95_mib=float(np.percentile(warm,95)),
                transfer_sample_mib=float(total[:,-(suffix//batch):].sum()/MIB),sample_tokens=suffix*len(ids))
    return report,events


def export(file,model,groups):
    if sha(model)!=TARGETS['weights']:
        raise ValueError("GT1 hash")
    source={t['name']:t for t in gg.read(model)[1]}
    with file.open('xb') as out:
        for l in range(LAYERS):
            order=groups[0][l][0]
            specs=[source[f'blk.{l}.ffn_{k}_exps.weight'] for k in ('gate','up','down')]
            sizes=[t['bytes']//256 for t in specs]
            if sum(sizes)!=SIZE[l,0] or np.any(np.array(sizes)%4096):
                raise ValueError('unexpected geometry')
            out.write(struct.pack('<4I3Q',len(order),*sizes,*(t['offset'] for t in specs)))
            out.write(bytes(order))
            for events in groups:
                keys,chunks=events[l]
                if keys!=order:
                    raise ValueError('backing mismatch')
                out.write(struct.pack('<I',len(chunks)))
                for c in chunks:
                    out.write(struct.pack('<I',len(c)))
                    out.write(bytes(v for k,dst in c for v in (keys.index(k),dst)))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('trace','capture','model','schedule'):
        ap.add_argument(k,type=Path)
    ap.add_argument('--cut',type=int,default=2240)
    ap.add_argument('--suffix',type=int,default=1536)
    a=ap.parse_args()
    ids,cal,_,_=load(a.trace,a.capture)
    rows=[]
    schedule=[]
    for n in (1,128):
        report,events=simulate(ids,cal,a.cut,4224,n,a.suffix)
        rows.append(report)
        schedule.append(events)
    export(a.schedule,a.model,schedule)
    layout=a.schedule.with_suffix('.layout')
    with layout.open('xb') as f:
        f.write(np.argsort(cal,axis=1,kind='stable').astype('u1').tobytes())
        for n in (a.cut,4224):
            f.write(choose(cal*SIZE,SIZE,n*MIB).sum(1).astype('u1').tobytes())
    print(json.dumps(dict(schedule=sha(a.schedule),layout=sha(layout),trace=sha(a.trace),results=rows),indent=2))
