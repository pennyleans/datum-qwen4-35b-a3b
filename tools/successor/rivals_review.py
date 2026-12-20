"""Regrade fresh, interleaved 16 GB development measurements with local keys."""
import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import median

from grade import read_rows,unique
from rivals.physical import ARMS,DEPTHS,CLIENT,THREADS,command,schedule
from rivals_inputs import answer
from run import HERE,sha
from selection import manifest
from suite import digest

PIECES='ecc0ae626753c79b42ee83eea7731c48086864dac9e4d2085ce4ab466f817783'


def read_data(file):
    return json.loads(file.read_bytes(),object_pairs_hook=unique)


def metadata(keys,pieces):
    pins=manifest(HERE/'rivals/inputs.sha')
    if pins.pop('local-keys.json')!=sha(keys) or sha(pieces)!=PIECES:
        raise ValueError('wrong prompts or vocabulary')
    data=read_data(keys)
    if data['pins']!=pins:raise ValueError('wrong keys')
    return data,[bytes.fromhex(x) for x in pieces.read_text().splitlines()]


def ordin(root,card,arm,depth,label,keys,vocab):
    d=root/'outputs'
    obj=d/(arm+'-'+label)
    meta=read_data(obj.with_suffix('.json'))
    if ((meta['arm'],meta['depth'],meta['label'],meta['card'])!=(arm,depth,label,card) or
        meta['inputs']!=keys['pins'][label+'.ids'] or meta['command']!=command(arm,depth,card)
        or meta['threads']!=THREADS):
        raise ValueError('unexpected trial '+obj.name)
    start=datetime.fromisoformat(meta['start'])
    if meta['status']!=0:
        return start,dict(error=meta['status'])
    rows=keys['tasks'][label+'.ids']
    raw=read_rows(obj.with_suffix('.jsonl').read_bytes(),rows)
    log=obj.with_suffix('.log').read_text()
    rss=meta['host_kib']['VmHWM']
    if rss<=0:raise ValueError('no process memory measurement')
    samples=list(csv.reader(obj.with_suffix('.csv').read_text().splitlines()))
    if len(samples)<10 or any(len(x)!=2 for x in samples):
        raise ValueError('incomplete device memory measurements')
    stats=dict(peak_mib=max(int(x) for x,y in samples),free_mib=min(int(y) for x,y in samples),
               rss_mib=rss/1024,batch=int(meta['command'][4]),cpu_moe=None)
    if arm in CLIENT:
        cal=read_data(d/f'fit-{arm}-{depth}.json')
        prefix=int(meta['cpu_moe'])
        if (prefix!=cal['cpu_moe'] or cal['ctx']!=depth or cal['margin_mib']!=320 or
            any(r['cpu_moe']!=prefix or r['device']!='CUDA0' or r['vocab']!=len(vocab)
                or r['ctx']!=depth or r['ttft_s']!=r['prefill_s'] or r['kv']!='q8_0'
                or r['batch']!=2048 or r['ubatch']!=512 or r['threads']!=THREADS
                or r['decode_tokens']!=len(r['ids'])-1 or (arm=='stock' and r['ple_cpu']!='q8_0')
                for r in raw)):
            raise ValueError('different GGML settings')
        stats.update(cpu_moe=prefix,ple=raw[0]['ple_cpu'])
    elif ('GT1 placement' in log)!=(arm=='datum') or 'queued 0' not in log:
        raise ValueError('wrong GT path')
    scored=[answer(t,r['ids'],vocab) for t,r in zip(rows[1:],raw[1:],strict=True)]
    if label=='coding':
        if len(scored)!=12:raise ValueError('incomplete code benchmark')
        return start,dict(stats,code=[s['correct'] for s in scored])
    row=raw[1]
    if (len(scored)!=1 or row['n']+len(row['ids'])-1!=depth or len(row['ids'])!=256
        or min(row['prefill_s'],row['decode_s'])<=0):
        raise ValueError('wrong depth or timing')
    return start,dict(stats,**scored[0],prefill=row['n']/row['prefill_s'],ttft_s=row['prefill_s'],
                      decode=255/row['decode_s'],last=row['last'],choices=digest(bytes_from_ids(row['ids'])))


def bytes_from_ids(ids):
    return b''.join(i.to_bytes(4,'little') for i in ids)


def summarize(samples):
    fields=('prefill','ttft_s','decode')
    if len(samples)!=3 or any('error' in x for x in samples):return None
    if any(not math.isfinite(x[k]) or x[k]<=0 for x in samples for k in fields):
        raise ValueError('bad measurement')
    if any(len({x[k] for x in samples})!=1 for k in ('batch','cpu_moe')):
        raise ValueError('mixed settings')
    return dict(medians={k:median(x[k] for x in samples) for k in fields},
                peak_mib=max(x['peak_mib'] for x in samples),rss_mib=max(x['rss_mib'] for x in samples),
                batch=samples[0]['batch'],cpu_moe=samples[0]['cpu_moe'],
                correct=[x['correct'] for x in samples],recall=[x['recall'] for x in samples])


def compare(arms,code):
    result={}
    for name in (*CLIENT,'gt1'):
        records=[arms[a] for a in ('datum',name)]
        if any(not summarize(rows) for rows in records) or not all(a in code for a in ('datum',name)):
            continue
        for a,b in zip(*records):
            if name=='gt1' and (a['last'],a['choices'])!=(b['last'],b['choices']):
                raise ValueError('GT1 replay drift')
        ratios={k:median(a[k]/b[k] for a,b in zip(*records)) for k in ('prefill','decode')}
        # A gain elsewhere cannot erase a previously correct edit or short solution.
        lost={}
        for kind in ('correct','recall','code'):
            ours,theirs=([x[kind] for x in r] for r in records) if kind!='code' else (code['datum'],code[name])
            lost[kind]=[i for i,(a,b) in enumerate(zip(ours,theirs,strict=True)) if b and not a]
        result[name]=dict(paired_ratio=ratios,losses=lost,
                          stretch=not any(lost.values()) and ratios['prefill']>=1.10 and ratios['decode']>=1.20)
    return result


def grade(root,card,keys,vocab):
    d=root/'outputs'
    device=list(csv.reader((d/'device.csv').read_text().splitlines(),skipinitialspace=True))
    if (len(device)!=2 or not device[1][0].endswith('RTX '+card+' Ti')
        or abs(int(device[1][2].split()[0])-16384)>512):raise ValueError('wrong physical GPU')
    code={};failures={};missing=[]
    data={w:{a:[] for a in (*ARMS,'gt1')} for w in DEPTHS}
    prior=None
    for arm,depth,label in schedule():
        name=arm+'-'+label
        if not (d/(name+'.json')).exists():
            missing.append(name)
            continue
        start,x=ordin(root,card,arm,depth,label,keys,vocab)
        if prior is not None and start<=prior:raise ValueError('changed order')
        prior=start
        if 'error' in x:failures[name]=x['error']
        elif label=='coding':code[arm]=x['code']
        else:data[depth][arm].append(x)
    return dict(gpu=device[1],code=code,failures=failures,missing=missing,trials=data,
                summary={w:{a:summarize(t) for a,t in arms.items()} for w,arms in data.items()},
                comparisons={w:compare(arms,code) for w,arms in data.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('device',choices=('4060','5060','5070'))
    p.add_argument('keys',type=Path)
    p.add_argument('pieces',type=Path)
    args=p.parse_args()
    result=grade(args.root,args.device,*metadata(args.keys,args.pieces))
    print(json.dumps(result,indent=2,allow_nan=False))
    if result['failures'] or result['missing']:raise SystemExit(1)
