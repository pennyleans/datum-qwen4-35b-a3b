"""Check GT1 at the first sparse selection and the following eight pools."""
import argparse
import json
from pathlib import Path
from grade import read_rows
from hardware import LIVE,source
from joint_review import pins
from live_panel import check_pairs,questions,verify_files
from replay_live import trace
from run import HERE,sha
from selection import manifest
from suite import digest,prompt_hash

ARMS=('base','tier','trace-tier','trace-cpu')
N=4*513
STEPS=32


def task(work):
    full=questions(work)['w65536.ids']
    if digest(full)!=pins()['w65536.ids']:
        raise ValueError('different source prompt')
    ids=list(map(int,full.split()[2:2+N]))
    if len(ids)!=N:raise ValueError('missing input tokens')
    k=-1-STEPS
    return (' '.join(map(str,[N,k,*ids]))+'\n').encode(),dict(prompt=prompt_hash(ids),n=N,budget=k)


def parity(data,traces):
    if set(data)!=set(ARMS) or set(traces)!=set(ARMS[2:]):
        raise ValueError('missing arm')
    for rows in data.values():
        check_pairs(rows,data['base'])
    expected=[(0,i) for i in range(1,STEPS+1)]
    if any([(r,i) for r,i,_ in steps]!=expected for steps in traces.values()):
        raise ValueError('missing or reordered step')
    if traces['trace-tier']!=traces['trace-cpu']:
        raise ValueError('CPU and GPU vocabulary scores differ')
    return dict(input=N,choices=1+STEPS,first_pool_count=N//4,last_pool_count=(N+STEPS)//4,
                matched_prompt_digests=len(data),matched_decode_digests=STEPS,
                full_logits_compared=['trace-tier','trace-cpu'],quality_score=False)


def inspect(work,root):
    raw,t=task(work)
    original=source(LIVE/'5070-joint-paired','5070','joint')
    d=root/'results'
    verify_files(d)
    parent=pins()
    frozen=manifest(LIVE/'boundary.sha')
    common={'base','tier','ptx/df_fwd.ptx','ptx/df_fwd80.ptx','ptx8/df_fwd.ptx',
            'ptx8/df_fwd80.ptx','base.sha','table.sha'}
    if (set(frozen)!=common|{'boundary.ids','boundary.sh','trace-tier','trace-cpu','manifest'}
        or any(parent[k]!=frozen[k] for k in common)
        or frozen['manifest']!=sha(LIVE/'joint.manifest')
        or frozen['boundary.ids']!=digest(raw) or frozen['boundary.sh']!=sha(HERE/'boundary.sh')
        or (d/'pins.sha').read_bytes()!=(LIVE/'boundary.sha').read_bytes()
        or (d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in frozen]
        or (d/'pins.log').read_bytes()!=(original/'pins.log').read_bytes()
        or {p.stem for p in d.glob('*.jsonl')}!=set(ARMS)):
        raise ValueError('changed run manifest')
    if any(a!=b.rsplit(',',1)[0] for a,b in zip((d/'device.csv').read_text().splitlines(),
              (original/'device.csv').read_text().splitlines(),strict=True)):
        raise ValueError('wrong GPU')
    events=(root/'run.log').read_text().splitlines()
    if (events[-1:]!=['boundary finished 0'] or
        [x for x in events if x.startswith(('begin ','done '))]!=
        [p+k for k in ARMS for p in ('begin ','done ')]):
        raise ValueError('interrupted boundary panel')
    data={k:read_rows((d/(k+'.jsonl')).read_bytes(),[t]) for k in ARMS}
    for k in ARMS[:3]:
        log=(d/(k+'.log')).read_text()
        if ('GT1 placement' in log)!=(k!='base') or 'up to 128 in a pass' not in log:
            raise ValueError('wrong GPU path')
    traces={k:trace(d,k,data[k]) for k in ARMS[2:]}
    return parity(data,traces)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--write-input',type=Path)
    args=p.parse_args()
    if args.write_input:
        with args.write_input.open('xb') as f:f.write(task(args.work)[0])
    else:
        print(json.dumps(inspect(args.work,LIVE/'5070-boundary'),indent=2))
