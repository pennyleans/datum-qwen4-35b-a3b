"""Regrade an interrupted paired run without promoting any partial throughput result."""
import json
from pathlib import Path
import re
import argparse
from grade import read_rows
from hardware import LIVE, compare_smoke, source
from live_panel import (EXPECTED, check_pairs, questions, read_edit, meters)
from narrow import differences,sequence
from panel import capacity
from qualify import development_keys,full_window
from suite import digest


def inspect(work,model,*,pieces=None):
    folder=LIVE/'4060-narrow'
    d=source(folder,'4060','narrow')
    pins={k:h for h,k in (x.split() for x in (d/'pins.sha').read_text().splitlines())}
    if (any(pins[k]!=digest(v) for k,v in questions(work).items())
        or (d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in pins]):
        raise ValueError('wrong trial inputs')
    log=(folder/'run.log').read_text().splitlines()
    plan=list(sequence(0))[:12]
    if ([s.split(' ',1)[1] for s in log if re.match(r'^\d{4}-\d\d-\d\dT',s)]!=plan or
        log[-2:]!=['panel finished 1','finished 1'] or
        [s for s in log if ' exit ' in s]!=[x.split()[0]+' exit 0' for x in plan] or
        [s for s in log if s.startswith('match ')]!=['match live control','match base0 tier0','match base1 tier1'] or
        {f.stem for f in d.glob('*.jsonl')}!={s.split()[0] for s in plan}):
        raise ValueError('unexpected failure boundary')
    first=source(LIVE/'4060','4060','serial')
    smoke=compare_smoke(work,d)
    keys=development_keys(work)['tasks']
    g0=read_rows((d/'loss.jsonl').read_bytes(),keys[:4])
    check_pairs(g0,read_rows((EXPECTED/'g0.jsonl').read_bytes(),keys)[:4])
    failures={}
    full={}
    for key in [x.split()[0] for x in plan if x.startswith(('big','tier','base'))]:
        w=98304 if key=='big96' else 131072 if key=='big128' else 65536
        task=capacity(work/'dev-2',w)[1]
        ref=key if key.startswith('big') else 'base0'
        rows=read_rows((d/(key+'.jsonl')).read_bytes(),[task])
        diff=differences(rows,read_rows((first/(ref+'.jsonl')).read_bytes(),[task]))
        if diff:failures[key]=diff
        full[key]=dict(**full_window(rows[0],task,w//1024),
                       **meters(d,key,not key.startswith('base'),128 if w==65536 else 256,rows))
    def edit_check(rows,ref):
        diff=differences(rows,ref)
        if diff:failures['edit0']=diff
    edit=read_edit(work,d,work/'tok',model,pieces,compare=edit_check)
    if set(failures)!={'base2','big128','edit0'}:
        raise ValueError('unexpected mismatch set')
    return dict(qualified=False,completed_pairs=2,reason='Pair 2 stopped on the control drift.',
                smoke=smoke,loss_tokens=sum(r['n']-1 for r in g0),individual=full,edit=edit,
                mismatches=failures)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('model',type=Path)
    a=p.parse_args()
    print(json.dumps(inspect(a.work,a.model),indent=2,allow_nan=False))
