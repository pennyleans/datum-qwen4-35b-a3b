"""Prepare answer-free physical inputs and recheck the paired GT1 placement experiment."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median
import subprocess

from grade import read_rows, unique, check, STOPS
from panel import capacity
from qualify import development_keys, full_window
from run import HERE, PINS, TARGETS, sha
from suite import digest

ROWS=(0,3,11,20,30,35,39,51,61,70,72,77,82,87)
EXPECTED=HERE/'receipts/activation/control'
WINDOWS=(65536,98304,131072)


def questions(root):
    for name in ('dev-2/questions.ids','dev-2/keys.json','loss.ids'):
        if sha(root/name)!=PINS[name]:
            raise ValueError('wrong development input')
    lines=(root/'dev-2/questions.ids').read_bytes().splitlines(keepends=True)
    files={'sanity.ids':b''.join(lines[i] for i in ROWS),
           'g0.ids':b''.join((root/'loss.ids').read_bytes().splitlines(keepends=True)[:4])}
    for window in WINDOWS:
        files[f'w{window}.ids']=capacity(root/'dev-2',window)[0]
    return files


def edits(root):
    path=root/'dev-2/questions.ids'
    if sha(path)!=PINS['dev-2/questions.ids']:
        raise ValueError('changed development questions')
    lines=path.read_bytes().splitlines(keepends=True)
    return {f'edit{i}.ids':lines[76+5*i] for i in range(3)}


def prepare(root,dest,extra=False):
    dest.mkdir(exist_ok=True)
    source=questions(root)
    if extra:
        source.update(edits(root))
    for name,data in source.items():
        with (dest/name).open('xb') as out:
            out.write(data)


def check_pairs(a,b):
    if not a or len(a)!=len(b):
        raise ValueError('unpaired rows')
    for i,(r,s) in enumerate(zip(a,b)):
        changed=[k for k in ('prompt','last','hits','loss_sum','ids','n','budget') if r[k]!=s[k]]
        if changed:
            raise ValueError(f'GT1 replay mismatch in row {i} on {changed}')


def verify_files(d):
    lines=(d/'SHA256SUMS').read_text().splitlines()
    declared={name:h for h,name in (s.split() for s in lines)}
    actual={p.name:sha(p) for p in d.iterdir() if p.suffix in ('.log','.jsonl','.csv')}
    if len(lines)!=len(declared) or declared!=actual:
        raise ValueError('incomplete result or changed digest')


def schedule(d):
    manifest=(d/'pins.sha').read_bytes()
    for kind,name in [('overlap','overlap/manifest'),('serial','serial.manifest'),('step','step.manifest'),
                      ('narrow','narrow.manifest'),('compact','compact.manifest'),('thin','thin.manifest'),('joint','joint.manifest')]:
        if manifest==(HERE/'receipts/live'/name).read_bytes():
            return kind
    return 'unrecognized'


def smoke_summary(rows):
    edits=[r for r in rows if r['n']==7680]
    n=sum(max(0,len(r['ids'])-1) for r in rows)
    if len(edits)!=3 or len(rows)!=len(ROWS) or n!=246:
        raise ValueError('unexpected smoke set')
    return dict(prefill_8k=3*7680/sum(r['prefill_s'] for r in edits),
                decode=n/sum(r['decode_s'] for r in rows))


def meters(d,key,hybrid,batch,rows):
    log=(d/(key+'.log')).read_text()
    match=re.search(r'(\d+) of (\d+) steps ran as one recorded graph',log)
    placement=re.search(r'GT1 placement original=(\d+) physical=(\d+) pinned=(\d+) metadata=(\d+)',log)
    n=sum(max(0,len(r['ids'])-1) for r in rows)
    if (not match or tuple(map(int,match.groups()))!=(n,n) or bool(placement)!=hybrid
        or f'up to {batch} in a pass' not in log or 'queued 0' not in log):
        raise ValueError('execution path or graph mismatch at '+key)
    data=list(csv.reader((d/(key+'.csv')).read_text().splitlines()))
    if len(data)<10 or any(len(row)!=2 or any(not x.strip().isdecimal() for x in row) for row in data):
        raise ValueError('bad memory trace')
    return dict(peak_mib=max(int(row[0]) for row in data),free_mib=min(int(row[1]) for row in data),
                graph_steps=n,placement_bytes=list(map(int,placement.groups())) if placement else None)


def repeated(runs):
    if len(runs)!=4 or any(len(x)!=2 for x in runs):
        raise ValueError('four matched pairs required')
    if len({(x['last'],x['picks']) for pair in runs for x in pair})!=1:
        raise ValueError('different prefill logits or generated tokens')
    rel={k:median(b[k]/a[k] for a,b in runs[1:]) for k in ('prefill','decode')}
    avg={name:{k:median(x[i][k] for x in runs[1:]) for k in rel}
         for i,name in enumerate(('base','tier'))}
    peaks=[max(r[i]['peak_mib'] for r in runs) for i in range(2)]
    return dict(ratios=rel,median=avg,peak_mib=peaks,saved_mib=peaks[0]-peaks[1])


def tokenizer(tok,model):
    if sha(model)!=TARGETS['weights']:
        raise ValueError('wrong tokenizer weights')
    return [bytes.fromhex(s) for s in subprocess.check_output(
            [tok.resolve(),model,'pieces','1']).decode().splitlines()]


def read_edit(root,d,tok,model,pieces=None,*,compare=check_pairs):
    """Only grade the one rotation assigned to this physical card."""
    if sha(root/'dev-2/keys.json')!=PINS['dev-2/keys.json']:
        raise ValueError('changed grading file')
    tasks=json.loads((root/'dev-2/keys.json').read_bytes())['tasks']
    gpu=list(csv.reader((d/'device.csv').read_text().splitlines(),skipinitialspace=True))
    names=[TARGETS['primary'],*TARGETS['replicate']]
    rot=next(i for i,n in enumerate(names) if gpu[1][0].endswith(n))
    edit='edit'+str(rot)
    pins={name:h for h,name in (s.split() for s in (d/'pins.sha').read_text().splitlines())}
    if any(pins.get(k)!=digest(v) for k,v in edits(root).items()):
        raise ValueError('different edit inputs')
    idx=76+5*rot
    t=tasks[idx]
    if (t['group'],t['rotation'],t['n'])!=('edit-128K',rot,126976):
        raise ValueError('wrong task')
    baseline=read_rows((EXPECTED/'dev.jsonl').read_bytes(),tasks)[idx]
    rows=read_rows((d/(edit+'.jsonl')).read_bytes(),[t])
    compare(rows,[baseline])
    if pieces is None:
        pieces=tokenizer(tok,model)
    r=rows[0]
    text=b''.join(pieces[v] for v in r['ids'] if v not in STOPS).decode(errors='replace')
    return dict(task=t['task'],rotation=rot,prompt=r['n'],output=len(r['ids']),
                correct=check(t,text)['correct'],text=text,**meters(d,edit,True,256,rows))


def follow(root,d,parent,tok,model):
    """A second schedule on the same 4060 Ti allocation. One exploratory timing."""
    verify_files(d)
    verify_files(parent)
    for name in ('device.csv','pins.log','control.jsonl','base0.jsonl'):
        if sha(d/name)!=sha(parent/name):
            raise ValueError('changed control '+name)
    old={name:h for h,name in (s.split() for s in (parent/'pins.sha').read_text().splitlines())}
    pins={name:h for h,name in (s.split() for s in (d/'pins.sha').read_text().splitlines())}
    for k in old:
        if (old[k]!=pins[k])!=(k=='tier' or k.startswith('ptx/')):
            raise ValueError('wrong comparison inputs '+k)
    keys=json.loads((root/'dev-2/keys.json').read_bytes())['tasks']
    tasks=[keys[i] for i in ROWS]
    rows=read_rows((d/'live.jsonl').read_bytes(),tasks)
    check_pairs(rows,read_rows((parent/'control.jsonl').read_bytes(),tasks))
    edit=read_edit(root,d,tok,model)
    result=dict(schedule=schedule(d),matches=len(rows),edit=edit,smoke=dict(**meters(d,'live',True,128,rows),**smoke_summary(rows)))
    task=capacity(root/'dev-2',65536)[1]
    single=read_rows((d/'pipe0.jsonl').read_bytes(),[task])
    check_pairs(single,read_rows((parent/'base0.jsonl').read_bytes(),[task]))
    result['single']=dict(**full_window(single[0],task,64),**meters(d,'pipe0',True,128,single))
    return result


def assess(root,d,*,compare_128=check_pairs):
    verify_files(d)
    pins={name:h for h,name in (s.split() for s in (d/'pins.sha').read_text().splitlines())}
    if any(pins[k]!=digest(v) for k,v in questions(root).items()):
        raise ValueError('wrong physical prompts')
    if pins['base']==pins['tier'] or pins['ptx/df_fwd.ptx']==pins['ptx8/df_fwd.ptx']:
        raise ValueError('missing alternate runtime')
    if (d/'pins.log').read_text().splitlines()!=['base.dpf: OK','table.dpf: OK']:
        raise ValueError('missing model validation')
    for k,h in [('base',TARGETS['weights']),('table',TARGETS['table'])]:
        if pins[k+'.sha']!=digest((h+'  '+k+'.dpf\n').encode()):
            raise ValueError('wrong model or table pin')
    gpu=list(csv.reader((d/'device.csv').read_text().splitlines(),skipinitialspace=True))
    if (len(gpu)!=2 or not any(gpu[1][0].endswith(name) for name in [TARGETS['primary'],*TARGETS['replicate']])
        or abs(int(gpu[1][2].split()[0])-16384)>512):
        raise ValueError('wrong GPU')
    tasks=json.loads((root/'dev-2/keys.json').read_text())['tasks']
    pack=[tasks[i] for i in ROWS]
    baseline=read_rows((EXPECTED/'dev.jsonl').read_bytes(),tasks)
    diag={}
    for k in ('control','live'):
        rows=read_rows((d/(k+'.jsonl')).read_bytes(),pack)
        check_pairs(rows,[baseline[i] for i in ROWS])
        diag[k]=dict(**meters(d,k,k=='live',128,rows),**smoke_summary(rows))
    g0=development_keys(root)['tasks']
    rows=read_rows((d/'loss.jsonl').read_bytes(),g0[:4])
    check_pairs(rows,read_rows((EXPECTED/'g0.jsonl').read_bytes(),g0)[:4])
    diag['g0']=meters(d,'loss',True,128,rows)
    def run(key,w,batch):
        task=capacity(root/'dev-2',w)[1]
        rows=read_rows((d/(key+'.jsonl')).read_bytes(),[task])
        if w==131072:
            prev=json.loads((HERE/'receipts/3090/results/extra.jsonl').read_bytes().splitlines()[-1],object_pairs_hook=unique)
            compare_128(rows,[prev])
        return dict(**full_window(rows[0],task,w//1024),last=rows[0]['last'],
                    **meters(d,key,not key.startswith('base'),batch,rows))
    full={str(w):run('big'+str(w//1024),w,256) for w in WINDOWS[1:]}
    # First physical run predates the explicit batch file and used 128.
    batch=int((d/'paired.log').read_text()) if (d/'paired.log').exists() else 128
    if batch not in (64,128):
        raise ValueError('unknown paired batch')
    runs=[[run(k+str(i),65536,batch) for k in ('base','tier')] for i in range(4)]
    stats=repeated(runs)
    checks=dict(memory=stats['saved_mib']>=TARGETS['matched_saving_mib'],
                headroom=full['98304']['free_mib']>=TARGETS['free_mib_at_98304'],
                capacity=full['131072']['steps']==255,
                prefill=stats['ratios']['prefill']>=TARGETS['min_prefill_ratio'],
                decode=stats['ratios']['decode']>=TARGETS['min_decode_ratio'])
    return dict(device=gpu[1],schedule=schedule(d),paired_batch=batch,matches=len(pack),g0_predictions=sum(r['n']-1 for r in rows),
                sanity=diag,full=full,runs=runs,stats=stats,checks=checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','assess'])
    p.add_argument('work',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--extra',action='store_true',help='include the rotating 128K edits')
    p.add_argument('--model',type=Path,help='reference GGUF for the local edit grader')
    p.add_argument('--follow',type=Path,help='path to the first panel on the same 4060 Ti')
    args=p.parse_args()
    if args.mode=='prepare':
        prepare(args.work,args.folder,args.extra)
    elif args.follow:
        result=follow(args.work,args.folder,args.follow,args.work/'tok',args.model)
        print(json.dumps(result,indent=2,allow_nan=False))
        if not result['edit']['correct']:
            raise SystemExit(1)
    else:
        result=assess(args.work,args.folder)
        if args.extra or list(args.folder.glob('edit*.jsonl')):
            result['edit']=read_edit(args.work,args.folder,args.work/'tok',args.model)
            result['checks']['edit']=result['edit']['correct']
        print(json.dumps(result,indent=2,allow_nan=False))
        if not all(result['checks'].values()):
            raise SystemExit(1)
