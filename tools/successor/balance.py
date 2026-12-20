"""Compare precision allocations over the 40-layer trunk. No model inference."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np

from pack10 import samples, train, trial, digest
from run import TARGETS, sha
from weights import fetch
import gguf_lite as gg
import gt_codec

EXTRA = [(2,11),(7,47),(14,41),(22,81),(27,133),(33,199),(36,103),(39,151)]
PINS = Path(__file__).with_name('balance-sources.json')


def screen(model, original, extra, out):
    if not (extra/'sample.json').exists():
        fetch(extra,EXTRA)
    if (extra/'sample.json').read_bytes()!=PINS.read_bytes():
        raise ValueError("sample manifest changed")
    if sha(model)!=TARGETS['weights']:
        raise ValueError("wrong GT1")
    _,tensors,_=gg.read(model)
    layers={}
    for t in tensors:
        if '_exps.weight' in t['name']:
            _,number,label,_=t['name'].split('.')
            if int(number)<40:
                layers[int(number), label.split('_')[1]]=t
    totals=Counter(t['type'] for t in layers.values())
    if totals!={1001:30,1002:90}:
        raise ValueError("unexpected precision mix")
    out.mkdir()
    data=list(samples(original))
    fit=np.concatenate([x for l,_,x in data if l in (12,18)])
    experts={r['layer']:r['expert'] for src in (extra,original)
             for r in json.loads((src/'sample.json').read_text())}
    books={}
    for bits in (8,9,10):
        b=train(fit,levels=1<<bits)
        (out/f'book-{bits}.i8').write_bytes(b.tobytes())
        books[bits]=b
    test=[r for r in data if r[0] in (24,30)]+list(samples(extra))
    rows=[]
    with model.open('rb') as f:
        for l,k,x in test:
            t=layers[l,k]
            typ=t['type']
            size=t['bytes']//256
            f.seek(t['offset']+experts[l]*size)
            payload=np.frombuffer(f.read(size),np.uint8).reshape(-1,gg.BLOCK[typ][0])[::16]
            actual=gt_codec.decode(typ,payload).reshape(-1,32)
            def score(y):
                return float(((x-y)**2).sum(dtype=np.float64)/(x*x).sum(dtype=np.float64))
            errors={'stored':score(actual),'scalar':score(trial(x,1 if typ==1001 else 4))}
            for bits,book in books.items():
                errors[str(bits)]=score(trial(x,book))
            rows.append(dict(layer=l,expert=experts[l],projection=k,typ=typ,weights=x.size,error=errors))
            print(l,k,typ,*(round(v*100,3) for v in errors.values()),flush=True)
    # Stratify by projection and resident format to represent the actual weight counts.
    counts=Counter((k,t['type']) for (l,k),t in layers.items())
    means=[]
    for (k,typ),count in counts.items():
        items=[r['error'] for r in rows if r['projection']==k and r['typ']==typ]
        means.append(dict(projection=k,typ=typ,count=count,samples=len(items),
                     error={key:float(np.mean([e[key] for e in items])) for key in items[0]}))
    def case(fn):
        score=0.
        nbytes=0
        for g in means:
            key=fn(g)
            size=gg.BLOCK[g['typ']][0] if key in ('stored','scalar') else 12+8*int(key)
            nbytes+=g['count']*size
            score+=g['count']*g['error'][key]
        return dict(block_storage_mib=nbytes,mean_relative_squared_error=score/len(layers))
    plans={key:case(lambda g:key) for key in ('stored','scalar','8','9','10')}
    plans['mixed10']=case(lambda g:'10' if g['typ']==1002 else 'stored')
    report=dict(source=TARGETS['weights'],test_weights=sum(r['weights'] for r in rows),
                books={bits:digest(b.tobytes()) for bits,b in books.items()},plans=plans,groups=means,rows=rows)
    (out/'balance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(plans))


if __name__=='__main__':
    screen(*map(Path,sys.argv[1:]))
