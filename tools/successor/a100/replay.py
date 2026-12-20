"""Offline identity and timing check. Verify input words before comparing any answer."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
PINS = '6c6077fb08387bd0abc456fae8865efcb7ec1b5a9ca42c6068b1d0f041ef5cd0'
MORE = '7a09f2ab0eec9e5a8e900ac8b371454c6ce28faf4645e53d9d43bec4c2340f0c'
ARMS = ('base','tier','cp2','cp4')
STOP = {248046,248044}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def need(ok, why):
    if not ok:
        raise ValueError(str(why))

def pins(path, expected):
    raw = path.read_bytes()
    need(digest(raw) == expected, path)
    return {Path(k).name:v for v,k in (line.split() for line in raw.decode().splitlines())}

def prompt(line):
    n, limit, *ids = map(int,line.split())
    need(n > 0 and len(ids) == n and all(0 <= x < 248320 for x in ids), 'prompt length or token')
    return n, limit, digest(struct.pack('<%di' % n,*ids))

def rows(path, questions):
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    need(len(data) == len(questions) > 0, path)
    for i,(row,q) in enumerate(zip(data,questions)):
        n,b,h = q
        need((row['row'],row['n'],row['budget'],row['prompt']) == (i,n,b,h), f'{path} input row {i}')
        ids = row['ids']
        need(isinstance(ids,list) and all(type(t) is int and 0<=t<248320 for t in ids),path)
        need(len(ids) == abs(b) or (b>0 and 0<len(ids)<b and ids[-1] in STOP),f'{path} length {i}')
        need(b<=0 or STOP.isdisjoint(ids[:-1]),f'{path} late stop {i}')
        need(isinstance(row['last'],str) and re.fullmatch('[0-9a-f]{64}',row['last']),path)
        need(all(math.isfinite(row[k]) and row[k]>=0 for k in ('prefill_s','decode_s','loss_sum')),path)
        need(row['prefill_s']>0 and (len(ids)<2 or row['decode_s']>0),path)
        need(0<=row['hits']<n and (not b or row['loss_sum']==row['hits']==0),path)
    return data

def compare(a,b):
    if len(a)!=len(b):
        return {'row_count':[len(a),len(b)]}
    for i,(x,y) in enumerate(zip(a,b)):
        for k in ('prompt','n','budget','last','hits','loss_sum','ids'):
            if x[k] != y[k]:
                diff = {'row':i,'field':k}
                if k == 'ids':
                    j = next((j for j,(p,q) in enumerate(zip(x[k],y[k])) if p!=q),min(len(x[k]),len(y[k])))
                    diff.update(offset=j, expected=x[k][j:j+1], observed=y[k][j:j+1])
                else:
                    diff.update(expected=x[k],observed=y[k])
                return diff
    return None

def run(root, complete=False):
    targets=json.loads((HERE.parent/'targets.json').read_bytes())
    manifest = pins(HERE/'probe.sha',PINS)
    pins(root/'pins',PINS)
    manifest.update(pins(HERE/'more.sha',MORE))
    placement=pins(HERE.parent/'receipts/live/cpconfirm.manifest',
                   '4d5ea2c547504865927cad5d622c40ba972a4fe4d57c56b7f88b0fbf3150c312')
    need(placement['cp4']=='ab42acaf5678109b58fb5c538ff8a1806df2a18d25cf1244c0cf4492271d47c9','cp4')
    if (root/'runtime.sha').is_file():
        files={k:v for v,k in (x.split() for x in (root/'runtime.sha').read_text().splitlines())}
        for h,k in map(str.split,(HERE/'probe.sha').read_text().splitlines()):
            if k.endswith('.ptx'):
                need(files.get(k)==h,'runtime PTX '+k)
        for k in ARMS:
            need(files.get(k)==(placement if k=='cp4' else manifest)[k],k)
    elif complete:
        raise ValueError('runtime inventory required')
    qmap = {}
    for path in (root/'inputs').glob('*.ids'):
        raw = path.read_bytes()
        need(digest(raw)==manifest[path.name], path)
        qmap[path.stem] = [prompt(line) for line in raw.splitlines()]
    groups,perf,observed = {}, [], set()
    for m in sorted(root.glob('*/*.json')):
        arm,_,tag = m.stem.partition('-')
        if arm not in ARMS or not tag:
            continue
        r=json.loads(m.read_bytes())
        need(r['status']==0 and r['card']=='A100' and r['arm']==arm and r['label']==tag, m)
        need(r['inputs']==manifest[tag+'.ids'],m)
        group=m.parent.name
        batch=int(r['command'][4])
        ctx=r['depth']
        need(r['command']==['./'+arm,('ptx8' if arm=='base' else 'ptx')+'/df_fwd.ptx','8',str(ctx),
              str(batch),'248046','248044',str(int(tag=='g0')),'base.dpf','table.dpf'],m)
        data=rows(m.with_suffix('.jsonl'),qmap[tag])
        name=group+'/'+arm
        observed.add((group,arm,tag))
        groups.setdefault(tag,{})[name]=data
        if not re.fullmatch('p[0-9]+-0|w[0-9]+',tag):
            continue
        t=data[-1]
        need(t['n']+255==ctx and t['budget']==-256 and ctx==int(tag[1:].split('-')[0]),m)
        log=m.with_suffix('.log').read_text()
        need('device NVIDIA A100 80GB PCIe' in log and 'ran as one recorded graph' in log,m)
        need(f'up to {batch} in a pass' in log,m)
        samples=[tuple(map(int,x)) for x in csv.reader(m.with_suffix('.csv').read_text().splitlines())]
        need(len(samples)>2 and all(len(x)==2 and 80000<sum(x)<83000 for x in samples),m)
        perf.append(dict(run=name,tag=tag,prompt=t['n'],steps=255,batch=batch,
            input_s=t['prefill_s'],decode_s=t['decode_s'],input_tps=round(t['n']/t['prefill_s'],2),
            decode_tps=round(255/t['decode_s'],2),device_peak_mib=max(x[0] for x in samples),
            host_hwm_mib=round(r['host_kib']['VmHWM']/1024,1),elapsed=r['elapsed_s']))
    for path in sorted(root.glob('geforce/*/datum-*.jsonl')):
        tag=path.stem[6:]
        if tag in groups:
            card=path.parent.name
            dev=list(csv.reader((path.parent/'device.csv').read_text().splitlines(),skipinitialspace=True))
            need(len(dev)==2 and dev[1][0]=='NVIDIA GeForce RTX '+card+' Ti',card)
            need(digest((path.parent/'MANIFEST').read_bytes())=='791461ce891bf4eaa80fdddfaf94cea58e09b5f10e2737e91692bb3bb570f34a',card)
            info=json.loads(path.with_suffix('.json').read_bytes())
            need(info['status']==0 and str(info['card'])==card and info['arm']=='datum' and
                 info['inputs']==manifest[tag+'.ids'] and info['command'][:3]==['./tier','ptx/df_fwd.ptx','8'],path)
            groups[tag][card]=rows(path,qmap[tag])
    mac=root/'metal'
    if (mac/'result.sha').exists():
        sums=(mac/'result.sha').read_text().splitlines()
        need({s.split()[1] for s in sums}=={'output.jsonl','long.sh','weights','device.log','p65536-0.ids'} and len(sums)==5,'Metal digests')
        need((mac/'weights').read_text().splitlines()==[targets['weights'],targets['table']],'Metal weights')
        need(digest((mac/'long.sh').read_bytes())=='c8e2868775737008c8b052894035a1f9fc1efa195492f33ba12ffb0ab3c94f35','Metal launch')
        need((mac/'start.log').read_text().endswith('complete\n'),'Metal incomplete')
        for h,k in (line.split() for line in sums):
            need(Path(k).name==k and digest((mac/k).read_bytes())==h, k)
        need(digest((mac/'p65536-0.ids').read_bytes())==manifest['p65536-0.ids'],mac)
        need('device Apple M4' in (mac/'device.log').read_text(),mac)
        if 'p65536-0' in groups:
            groups['p65536-0']['M4']=rows(mac/'output.jsonl',qmap['p65536-0'])
    required={'initial':['he32','he132','fresh16','coding','g0'],'depth':['p65536-0','p131072-0'],
              'full':['w131072'],'perf0':['p4096-0','w65536'],'b1024':['p65536-0','p131072-0'],
              'bus':['history','fresh0','fresh1','fresh2'],'long':['fresh16-long']}
    missing=sorted('/'.join((group,a,tag)) for group,tags in required.items() for a in ARMS[:2]
                   for tag in tags if (group,a,tag) not in observed)
    if complete:
        need('M4' in groups.get('p65536-0',{}),'M4 result missing')
        for tag in ('coding','p4096-0','p65536-0','p131072-0'):
            for card in ('4060','5060','5070'):
                need(card in groups.get(tag,{}),f'missing {card}/{tag}')
    need(groups and (not complete or not missing),f'incomplete {missing}')
    checks={}
    for tag,g in sorted(groups.items()):
        ref=next((x for x in g if x.endswith('/base')),next(iter(g)))
        diffs={k:d for k,arr in g.items() if (d:=compare(g[ref],arr))}
        checks[tag]=dict(reference=ref,participants=list(g),rows=len(g[ref]),differences=diffs)
    return dict(missing=missing,checks=checks,timings=perf)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--complete',action='store_true')
    a=p.parse_args()
    result=run(a.root,a.complete)
    print(json.dumps(result,indent=2))
    if any(c['differences'] for c in result['checks'].values()):
        raise SystemExit(1)
