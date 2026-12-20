"""Compare subsequent CUDA changes on the same device and inputs."""
import argparse
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

from grade import read_rows
from hardware import LIVE, GEN, generation
from live_panel import ROWS, verify_files, check_pairs, meters, questions
from panel import capacity
from replay_live import trace
from run import HERE, PINS, sha
from suite import digest


def checked(key,file,order):
    folder=LIVE/key
    d=folder/'results'
    verify_files(d)
    if (d/'pins.sha').read_bytes()!=(LIVE/(key+'.manifest')).read_bytes():
        raise ValueError('wrong staged files')
    if (d/'device.csv').read_bytes()!=(LIVE/'isolate/results/device.csv').read_bytes():
        raise ValueError('different device')
    pins={k:h for h,k in (s.split() for s in (d/'pins.sha').read_text().splitlines())}
    parent={k:h for h,k in (s.split() for s in (LIVE/'isolate.manifest').read_text().splitlines())}
    if ((d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in pins]
        or (d/'pins.log').read_text().splitlines()!=['base.dpf: OK','table.dpf: OK']):
        raise ValueError('input verification failure')
    for k in ('base','resolve','resolvedptx/df_fwd.ptx','resolvedptx/df_fwd80.ptx',
              'base.sha','table.sha','ptx8/df_fwd.ptx','ptx8/df_fwd80.ptx'):
        name='tier' if k=='resolve' else k.replace('resolvedptx/','ptx/')
        if pins[k]!=parent[name]:
            raise ValueError('changed parent build')
    if (pins['run.sh']!=sha(HERE/file) or
        pins['functions.sh']!=digest((HERE/'isolate.sh').read_bytes().split(b'./live_test ')[0])):
        raise ValueError('different benchmark commands')
    log=(folder/'run.log').read_text().splitlines()
    seen=[' '.join(s.split()[1:]) for s in log if re.match(r'^\d{4}-\d\d-\d\dT',s)]
    if seen!=order or log[-1]!='panel finished 0':
        raise ValueError('incomplete measurements')
    return d,pins


def keys(work):
    p=work/'dev-2/keys.json'
    if sha(p)!=PINS['dev-2/keys.json']:
        raise ValueError('wrong input set')
    return json.loads(p.read_bytes())['tasks']


def paired(values,control='resolve'):
    n=len(values[control])
    if not n or any(len(v)!=n or any(not isfinite(t) or t<=0 for t in v) for v in values.values()):
        raise ValueError('missing paired timings')
    return {a:{'median_ratio':median(y/x for x,y in zip(values[control],v)),
               'median_tps':median(v),'rates':v} for a,v in values.items()}


SCRIPTS={'direct':'direct_panel.sh','hit':'hit_panel.sh','fused':'fused.sh','combo':'combo_panel.sh'}


def decode_order(panel):
    audit='audit' if panel=='direct' else panel
    order=[f'{audit} audit ptx 16384 128 sanity.ids']
    if panel=='direct':
        names=[(k+suffix,k) for suffix,keys in [('A',('resolve','small','tier','large')),
                                               ('B',('large','tier','small','resolve'))] for k in keys]
    else:
        variant='route' if panel=='fused' else panel
        control='base' if panel=='combo' else 'resolve'
        names=[('controlA',control),(variant+'A','tier'),(variant+'B','tier'),('controlB',control)]
    for key,arm in names:
        ptx={'resolve':'resolvedptx','base':'ptx8'}.get(arm,'ptx')
        order.append(f'{key} {arm} {ptx} 4096 64 generation.ids')
    return audit,order,names


def decode(work,panel):
    audit_key,order,names=decode_order(panel)
    d,pins=checked(panel,SCRIPTS[panel],order)
    if panel in ('hit','combo'):
        stress='layers=40 passes=1280 graph_steps=560 overflow=18507 matched_payloads=381513'
        original=(LIVE/'isolate.manifest').read_text().splitlines()
        if (pins['live_test']+'  live_test' not in original or
            (d/'stress.log').read_text().splitlines()!=[stress]):
            raise ValueError('hit and eviction stress failed')
    raw=(LIVE/'4060-trace/results/base.log').read_bytes()
    expected=digest(b''.join(x for x in raw.splitlines(keepends=True) if x.startswith(b'decode ')))
    if pins['trace.ref']!=expected:raise ValueError('changed smoke trace reference')
    if (digest(generation(work))!=pins['generation.ids'] or digest(questions(work)['sanity.ids'])!=pins['sanity.ids']):
        raise ValueError('input hashes')
    ref=LIVE/'4060-trace/results'
    tasks=keys(work)
    smoke=[tasks[i] for i in ROWS]
    audit=read_rows((d/(audit_key+'.jsonl')).read_bytes(),smoke)
    truth=read_rows((ref/'base.jsonl').read_bytes(),smoke)
    check_pairs(audit,truth)
    if trace(d,audit_key,audit)!=trace(ref,'base',truth):
        raise ValueError('decode change affected logits')
    meters(d,audit_key,True,128,audit)
    selected=[dict(tasks[i],budget=-513) for i in GEN]
    prior=read_rows((LIVE/'isolate/results/baseA.jsonl').read_bytes(),selected)
    values={a:[] for _,a in names}
    for name,arm in names:
        rows=read_rows((d/(name+'.jsonl')).read_bytes(),selected)
        check_pairs(rows,prior)
        stats=meters(d,name,arm!='base',64,rows)
        if stats['graph_steps']!=2048:raise ValueError('missing steps')
        values[arm].extend(512/r['decode_s'] for r in rows[1:])
    return dict(prompts=len(smoke),full_logits=246,steps=len(names)*2048,decode=paired(values,names[0][1]))


def groups(work):
    names=['baseA','resolveA','tierA','tierB','resolveB','baseB']
    mod={'base':'ptx8','resolve':'resolvedptx','tier':'ptx'}
    order=[f'{k} {k[:-1]} {mod[k[:-1]]} 65536 128 pack.ids' for k in names]
    d,pins=checked('groups','prefill_panel.sh',order)
    short=questions(work)['sanity.ids'].splitlines(keepends=True)
    raw,window=capacity(work/'dev-2',65536)
    if pins['pack.ids']!=digest(b''.join(short[i] for i in (10,10,11,12))+raw):
        raise ValueError('wrong long input')
    tasks=keys(work)
    short_tasks=[tasks[ROWS[i]] for i in (10,10,11,12)]
    ref=LIVE/'4060/results'
    smoke=read_rows((ref/'control.jsonl').read_bytes(),[tasks[i] for i in ROWS])
    expected=[smoke[i] for i in (10,10,11,12)]+read_rows((ref/'base0.jsonl').read_bytes(),[window])
    measures={key:{a:[] for a in mod} for key in ('prefill8','prefill64','decode64')}
    peaks={a:[] for a in mod}
    for k in names:
        arm=k[:-1]
        rows=read_rows((d/(k+'.jsonl')).read_bytes(),short_tasks+[window])
        check_pairs(rows,expected)
        peaks[arm].append(meters(d,k,arm!='base',128,rows)['peak_mib'])
        measures['prefill8'][arm].extend(r['n']/r['prefill_s'] for r in rows[1:-1])
        measures['prefill64'][arm].append(rows[-1]['n']/rows[-1]['prefill_s'])
        measures['decode64'][arm].append(255/rows[-1]['decode_s'])
    return dict(prompt_count=len(names)*len(expected),peak_mib=peaks,
                **{k:paired(v) for k,v in measures.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('panel',choices=[*SCRIPTS,'groups'])
    a=p.parse_args()
    print(json.dumps(groups(a.work) if a.panel=='groups' else decode(a.work,a.panel),indent=2,allow_nan=False))
