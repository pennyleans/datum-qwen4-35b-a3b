"""Compare stored GT1 and compact groups on routed calibration and development data."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
from run import TARGETS, sha
from suite import digest
from vq9 import curvature, variants, decode
from pack10 import rot
from weights import fetch
import gt_codec as codec
import gguf_lite as gg

LAYERS=(2,7,14,22,24,27,30,33,36,39)
DT=np.dtype([('pos','<i4'),('weight','<f4'),('x','<f4',(2048,)),('mid','<f4',(512,))])
BOOK=Path(__file__).parent/'receipts/balance/book-9.i8'


def catalog(src):
    with (src/'routes.csv').open() as f:
        rows=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
    mapping={(r['layer'],r['rank'],r['split']):r for r in rows}
    if len(rows)!=40 or set(mapping)!={(l,r,k) for l in LAYERS for r in (1,129) for k in (0,1)}:
        raise ValueError("incomplete capture")
    for l in LAYERS:
        if mapping[l,1,0]['expert']==mapping[l,129,0]['expert']:
            raise ValueError("duplicate expert")
        for r in (1,129):
            a,b=mapping[l,r,0],mapping[l,r,1]
            if a['expert']!=b['expert'] or a['selection_count']!=b['selection_count']:
                raise ValueError("changed expert")
            yield a,b


def read(src,row):
    l,e,k=row['layer'],row['expert'],row['split']
    path=src/f"L{l}-E{e}-{k}.bin"
    if path.stat().st_size!=DT.itemsize*row['kept'] or row['kept']!=min(row['routed'],[2048,512][k]):
        raise ValueError("incorrect sample count")
    a=np.fromfile(path,DT)
    lo,hi=(20,28) if k else (4,20)
    if (len(np.unique(a['pos']))!=len(a) or np.any(a['pos']<lo*2048) or np.any(a['pos']>=hi*2048)
        or np.any(a['weight']<0) or not all(np.all(np.isfinite(a[z])) for z in ('weight','x','mid'))):
        raise ValueError("invalid tap")
    return a


def bf16(src,pins,l,e,label):
    name=f"{l}-{e}-"+('down_proj' if label=='down' else 'gate_up_proj')+'.bf16'
    raw=(src/name).read_bytes()
    if digest(raw)!=pins[name]['sha256']:
        raise ValueError("changed BF16 source")
    w=(np.frombuffer(raw,'<u2').astype(np.uint32)<<16).view(np.float32).reshape(pins[name]['shape'])
    if label!='down':
        w=np.split(w,2)[int(label=='up')]
    return rot(w)


def stored(model,t,e):
    size=t['bytes']//256
    with model.open('rb') as f:
        f.seek(t['offset']+e*size)
        blob=np.frombuffer(f.read(size),np.uint8).reshape(-1,gg.BLOCK[t['type']][0])
    return codec.decode(t['type'],blob).reshape(-1,t['ne'][0])


def errors(by_name,truth,coeff):
    result={}
    base=np.sum(truth.astype(np.float64)**2,axis=1)
    for name,r in by_name.items():
        delta=np.sum((truth.astype(np.float64)-r)**2,axis=1)
        if not np.all(np.isfinite(delta)) or base.sum()<=0:
            raise ValueError("invalid energy")
        result[name]=dict(relative=float(delta.sum()/base.sum()),
                          routed=float((delta@(coeff**2))/(base@(coeff**2))),
                          energy=float(base@(coeff**2)),sse=float(delta@(coeff**2)))
    return result


def gated(gate,up):
    # Float64 SiLU in this response screen. Runtime conformance is a different test.
    return (gate.astype(np.float64)/(1+np.exp(-np.clip(gate.astype(np.float64),-700,700)))*up).astype(np.float32)


def run(a):
    entries=list(catalog(a.capture))
    pairs=[(r['layer'],r['expert']) for r,_ in entries]
    if not (a.bf16/'sample.json').exists():
        fetch(a.bf16,pairs)
    pins={r['name']:r for r in json.loads((a.bf16/'sample.json').read_text())}
    if sha(a.model)!=TARGETS['weights'] or sha(BOOK)!='55b1f1fbf80cbb63b7ecc6a5e281b293b9ffa6c7c46000e232250061e89b0c14':
        raise ValueError("incorrect reference")
    table=np.fromfile(BOOK,np.int8).reshape(512,4)
    _,tensors,_=gg.read(a.model)
    source={t['name']:t for t in tensors}
    a.out.mkdir()
    report=dict(model=TARGETS['weights'],book=sha(BOOK),manifest=sha(a.capture/'SHA256SUMS'),
                sources=sha(a.bf16/'sample.json'),numpy=np.__version__,damping=a.damping,rows=[])
    for first,last in entries:
        l,e=first['layer'],first['expert']
        cal,dev=[read(a.capture,r) for r in (first,last)]
        row=dict(layer=l,rank=first['rank'],expert=e,train=len(cal),dev=len(dev),checks={})
        report['rows'].append(row)
        if not len(cal) or not len(dev):
            row['skipped']='no calibration or development routes'
            continue
        coeff=dev['weight'].astype(np.float64)
        estimated={}
        start=time.monotonic()
        for field,proj in [('x',['gate','up']),('mid',['down'])]:
            train=rot(cal[field])
            test=rot(dev[field])
            h,u=curvature(train,a.damping)
            for label in proj:
                tensor=source[f'blk.{l}.ffn_{label}_exps.weight']
                w=bf16(a.bf16,pins,l,e,label)
                previous=stored(a.model,tensor,e)
                if previous.shape!=w.shape:
                    raise ValueError("projection shape")
                if label=='gate':
                    row['gate_type']=tensor['type']
                weights={'bf16':w,'stored':previous}
                for mode,blob in variants(w,table,h,u):
                    weights[mode]=decode(blob,table).reshape(w.shape)
                    if mode=='polished':
                        (a.out/f'L{l}-E{e}-{label}.vq').write_bytes(blob.tobytes())
                result={k:test@v.T for k,v in weights.items()}
                row['checks'][label]=errors({k:v for k,v in result.items() if k!='bf16'},result['bf16'],coeff)
                if label!='down':
                    estimated[label]=result
                else:
                    joint={k:rot(gated(estimated['gate'][k],estimated['up'][k]))@v.T for k,v in weights.items()}
                    # Swap one side at a time to locate the error in the joint response.
                    for before,after,key in [('feedback','stored','keep_down'),
                                             ('stored','feedback','only_down'),
                                             ('stored','stored','keep_gate')]:
                        up='feedback' if key=='keep_gate' else before
                        hidden=gated(estimated['gate'][before],estimated['up'][up])
                        joint[key]=rot(hidden)@weights[after].T
                    row['checks']['chain']=errors({k:v for k,v in joint.items() if k!='bf16'},joint['bf16'],coeff)
                    # Compare tap magnitude against the reconstructed GT1 path to catch indexing errors.
                    hidden=gated(estimated['gate']['stored'],estimated['up']['stored'])
                    row['tap_relative']=errors({'gt':hidden},dev['mid'],coeff)['gt']['relative']
        (a.out/'responses.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(l,e,len(cal),len(dev),'tap',round(row['tap_relative'],5),'chain',
              {k:round(v['routed'],5) for k,v in row['checks']['chain'].items()},round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('model','capture','bf16','out'):
        ap.add_argument(arg,type=Path)
    ap.add_argument('--damping',type=float,default=.08)
    run(ap.parse_args())
