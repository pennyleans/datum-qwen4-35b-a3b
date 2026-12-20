"""Compare the complete public development replay to GT1, including the reset row."""
import argparse
import json
from pathlib import Path

from grade import grade,read_rows
from hardware import LIVE,source
from live_panel import EXPECTED,meters,tokenizer,verify_files,questions
from narrow import differences
from qualify import development_keys
from run import HERE,PINS,sha


def compare_set(rows,expected):
    if not rows or len(rows)!=len(expected):
        raise ValueError('different panel lengths')
    changes={}
    for i,(a,b) in enumerate(zip(rows,expected)):
        delta=differences([a],[b])
        if delta:changes[str(i)]=delta
    return changes


def verify(work):
    questions(work)
    d=LIVE/'5070-development/results'
    verify_files(d)
    parent=source(LIVE/'5070-narrow','5070','narrow')
    manifest=LIVE/'development.manifest'
    pins={k:h for h,k in (s.split() for s in manifest.read_text().splitlines())}
    sibling={k:h for h,k in (s.split() for s in (parent/'pins.sha').read_text().splitlines())}
    wanted={k:sibling[k] for k in ('tier','base.sha','table.sha','ptx/df_fwd.ptx','ptx/df_fwd80.ptx')}
    wanted.update({k:sha(HERE/k) for k in ('development.sh','physical.sh')})
    wanted.update({'dev.ids':PINS['dev-2/questions.ids'],'g0.ids':PINS['loss.ids']})
    if (pins!=wanted or manifest.read_bytes()!=(d/'pins.sha').read_bytes() or
        (d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in pins] or
        any((d/f).read_bytes()!=(parent/f).read_bytes() for f in ['pins.log','device.csv'])):
        raise ValueError('different development inputs, weights or device')
    log=(d.parent/'run.log').read_text().splitlines()
    plan=['dev tier ctx 131072 batch 256 dev.ids','g0 tier ctx 2048 batch 128 g0.ids']
    if ([s.split(' ',1)[1] for s in log if ' ctx ' in s]!=plan or
        [s for s in log if ' exit ' in s]!=['dev exit 0','g0 exit 0'] or
        log[-1:]!=['panel finished 0']):
        raise ValueError('incomplete panel')
    return d


def evaluate(work,model,*,pieces=None):
    d=verify(work)
    if pieces is None:pieces=tokenizer(work/'tok',model)
    pack=work/'dev-2'
    tasks=json.loads((pack/'keys.json').read_text())['tasks']
    actual,control=[(path/'dev.jsonl').read_bytes() for path in (d,EXPECTED)]
    rows,truth=[read_rows(x,tasks) for x in (actual,control)]
    changes=compare_set(rows,truth)
    a,b=[grade(pack,x,pieces) for x in (actual,control)]
    if len(rows)!=88 or sum(r['n'] for r in rows)!=968274:
        raise ValueError('unexpected counts')
    keys=development_keys(work)['tasks']
    loss,baseline=[read_rows((p/'g0.jsonl').read_bytes(),keys) for p in (d,EXPECTED)]
    loss_diff={i:[k for k in ('last','hits','loss_sum') if x[k]!=y[k]]
               for i,(x,y) in enumerate(zip(loss,baseline))}
    loss_diff={i:v for i,v in loss_diff.items() if v}
    n=sum(r['n']-1 for r in loss)
    if len(loss)!=24 or n!=49128:raise ValueError('wrong prediction count')
    moves={'wins':[],'losses':[]}
    for r,s in zip(a['rows'],b['rows']):
        if r['correct']!=s['correct']:moves['wins' if r['correct'] else 'losses'].append(r['task'])
    return dict(exact=not(changes or loss_diff),requests=len(rows),scored=len(rows)-1,
                choices=sum(len(r['ids']) for r in rows),reset=True,
                candidate=a['groups'],control=b['groups'],paired=moves,mismatches=changes,
                dev_memory=meters(d,'dev',True,256,rows),loss_memory=meters(d,'g0',True,128,loss),
                g0=dict(documents=len(loss),predictions=n,mismatches=loss_diff,
                        nats=sum(r['loss_sum'] for r in loss)/n,
                        control_nats=sum(r['loss_sum'] for r in baseline)/n))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('model',type=Path)
    a=p.parse_args()
    result=evaluate(a.work,a.model)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result['exact']:raise SystemExit(1)
