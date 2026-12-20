"""Audit a complete adaptive-column physical run against the pinned GT1 receipts."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from grade import read_rows
from hardware import LIVE, MACHINES, source
from live_panel import assess, check_pairs, read_edit
from panel import capacity


def sequence(index):
    if not 0<=index<len(MACHINES):
        raise ValueError('unknown card')
    edit='edit'+str(index)
    batch=64 if index else 128
    yield 'live tier ctx 16384 batch 128 sanity.ids'
    yield 'control base ctx 16384 batch 128 sanity.ids'
    yield 'loss tier ctx 2048 batch 128 g0.ids'
    yield 'big96 tier ctx 98304 batch 256 w98304.ids'
    yield 'big128 tier ctx 131072 batch 256 w131072.ids'
    yield f'{edit} tier ctx 131072 batch 256 {edit}.ids'
    for i in range(4):
        for k in (('tier','base') if i%2 else ('base','tier')):
            yield f'{k}{i} {k} ctx 65536 batch {batch} w65536.ids'


def trial_order(log,index):
    start=[]
    events=[]
    for line in log.splitlines():
        if ' ctx ' in line:
            date,_,trial=line.partition(' ')
            start.append(datetime.strptime(date,'%Y-%m-%dT%H:%M:%SZ'))
            events.append(trial)
        elif ' exit ' in line or line.startswith(('match ','panel finished ','finished ')):
            events.append(line)
    plan=[]
    for i,trial in enumerate(sequence(index)):
        plan.extend([trial,trial.split()[0]+' exit 0'])
        if i==1:plan.append('match live control')
        if i>=7 and i%2:plan.append(f'match base{(i-7)//2} tier{(i-7)//2}')
    plan.extend(['panel finished 0','finished 0'])
    if events!=plan or any(a>=b for a,b in zip(start,start[1:])):
        raise ValueError('changed trial order, clock or exit code')


def differences(observed,expected):
    if len(observed)!=1 or len(expected)!=1:
        raise ValueError('one prompt per capacity or edit check')
    a,b=observed[0],expected[0]
    # Keep the strict comparison for the prompt, budget, loss and hit count.
    check_pairs([dict(a,last=b['last'],ids=b['ids'])],expected)
    if a['last']==b['last'] and a['ids']==b['ids']:
        return {}
    changed=[i for i in range(max(len(a['ids']),len(b['ids'])))
             if a['ids'][i:i+1]!=b['ids'][i:i+1]]
    return dict(prompt_end=a['last'],reference_end=b['last'],
                choices=len(a['ids']),reference_choices=len(b['ids']),
                changed_ids=len(changed),first_changed=changed[0] if changed else None)


def inspect(work,model,device,bank=LIVE,*,pieces=None,schedule='narrow'):
    if schedule not in ('narrow','compact','thin','joint'):
        raise ValueError('unknown physical schedule')
    folder=bank/(device+'-'+schedule+('-paired' if schedule=='joint' else ''))
    if device=='4060-iowa':device='4060'
    index=MACHINES.index(device)
    trial_order((folder/'run.log').read_text(),index)
    d=source(folder,device,schedule)
    names={x.split()[0] for x in sequence(index)}
    if {p.stem for p in d.glob('*.jsonl')}!=names:
        raise ValueError('different trial set')
    expected=[s.split()[1]+': OK' for s in (d/'pins.sha').read_text().splitlines()]
    if (d/'manifest.log').read_text().splitlines()!=expected:
        raise ValueError('missing pre-run hash checks')
    failures={}
    def record(key):
        def compare(a,b):
            diff=differences(a,b)
            if diff:
                failures[key]=diff
        return compare
    result=assess(work,d,compare_128=record('3090-128K'))
    if result['paired_batch']!=(64 if index else 128):
        raise ValueError('different paired batch')
    ref=source(bank/'4060','4060','serial')
    for key,window in [('base0',65536),('big96',98304),('big128',131072)]:
        task=capacity(work/'dev-2',window)[1]
        record(key)(*(read_rows((p/(key+'.jsonl')).read_bytes(),[task]) for p in (d,ref)))
    result['edit']=read_edit(work,d,work/'tok',model,pieces,compare=record('edit'))
    result['mismatches']=failures
    result['checks']['exact']=not failures
    result['checks']['edit']=result['edit']['correct']
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('device',choices=(*MACHINES,'4060-iowa'))
    p.add_argument('--schedule',choices=('narrow','compact','thin','joint'),default='narrow')
    a=p.parse_args()
    result=inspect(a.work,a.model,a.device,schedule=a.schedule)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not all(result['checks'].values()):
        raise SystemExit(1)
