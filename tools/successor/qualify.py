"""Check raw results against the frozen intelligence panel and replay digests."""
import argparse
import json
import subprocess
from pathlib import Path
from grade import grade, read_rows
from compare import likelihood, report
from panel import capacity
from suite import digest, prompt_hash, WINDOWS

from run import TARGETS, PINS, PLACEMENTS, paired, sha


def verify(root):
    for name, sha in PINS.items():
        if digest((root/name).read_bytes())!=sha:
            raise ValueError(f"pin mismatch for {name}")
    seen=set()
    for name in ('dev-2','confirm-2'):
        keys=json.loads((root/name/'keys.json').read_text())
        tasks=keys['tasks']
        if tasks[0]['prompt']!=tasks[-1]['prompt'] or tasks[-1]['group']!='reset':
            raise ValueError("missing reset check")
        for t in tasks[:-1]:
            if t['prompt'] in seen:
                raise ValueError("overlapping evaluation prompt")
            seen.add(t['prompt'])
        for w in WINDOWS:
            edit=[t for t in tasks if t.get('window')==w*1024]
            if len(edit)!=3 or {t['rotation'] for t in edit}!={0,1,2}:
                raise ValueError("missing position")
    pilot={r['prompt'] for r in json.loads((root/'pilot-2/keys.json').read_text())['tasks']}
    if any(t['prompt'] in pilot for t in tasks):
        raise ValueError("pilot leakage")
    return len(seen)


def decode_pieces(tok,model):
    return [bytes.fromhex(s) for s in subprocess.check_output(
        [tok.resolve(),model,'pieces','1']).decode().splitlines()]


def full_window(row, task, k):
    read_rows(json.dumps(dict(row,row=0)),[task])
    if row['n']+len(row['ids'])-1 != k*1024 or row['prefill_s']<=0 or row['decode_s']<=0:
        raise ValueError("window unfilled")
    return dict(prompt=row['n'],steps=len(row['ids'])-1,prefill=row['n']/row['prefill_s'],
                decode=(len(row['ids'])-1)/row['decode_s'],picks=prompt_hash(row['ids']))


def development_keys(root):
    tasks=[]
    for l in (root/'loss.ids').read_text().splitlines():
        n,k,*ids=map(int,l.split())
        if len(ids)!=n or k:
            raise ValueError("invalid loss input")
        tasks.append(dict(group='g0',n=n,budget=k,prompt=prompt_hash(ids)))
    return dict(tasks=tasks)


def replay(root, results, pieces):
    pilot=grade(root/'pilot-2',(results/'pilot.jsonl').read_bytes(),pieces,pilot=True)
    secondary={g:sum(r['content'] for r in pilot['rows'] if r['group']==g)
               for g in ('math','instructions','french','japanese','reasoning')}
    extra=(results/'extra.jsonl').read_bytes().splitlines(keepends=True)
    reading=grade(root/'read',b''.join(extra[:-1]),pieces)
    task=capacity(root/'pilot-2',131072)[1]
    row=json.loads(extra[-1])
    if row['row']!=7:
        raise ValueError("unexpected row")
    cap=full_window(row,task,128)
    tasks=development_keys(root)['tasks']
    rows=read_rows((results/'loss.jsonl').read_bytes(),tasks)
    n=sum(t['n']-1 for t in tasks)
    return dict(pilot=pilot['groups'],secondary=secondary, function_names=reading['groups'],
                capacity=cap,predictions=n,nats=sum(r['loss_sum'] for r in rows)/n,
                hits=sum(r['hits'] for r in rows))


def same_format(a,b):
    # Timing may differ. These fields are exact within a fixed arithmetic format.
    if not a['rows'] or len(a['rows'])!=len(b['rows']):
        return False
    return all(x[k]==y[k] for x,y in zip(a['rows'],b['rows']) for k in ('prompt','last','ids'))


def assess(root, reference, candidate, pieces, replay_dir=None, split='confirm',placement=None):
    verify(root)
    paired(reference,candidate,replay_dir,split,placement)
    def load(p):
        return grade(root/(split+'-2'),(p/(split+'.jsonl')).read_bytes(),pieces)
    a,b=load(reference),load(candidate)
    measures=report(a,b)
    keys=json.loads((root/'held/keys.json').read_text()) if split=='confirm' else development_keys(root)
    loss_file='held.jsonl' if split=='confirm' else 'g0.jsonl'
    loss=likelihood(keys,*( (f/loss_file).read_bytes() for f in (reference,candidate)))
    # The new format must pass its own replay, regardless of whether GT1 chose different IDs.
    checks={'no_loss_increase':all(v['relative_pct']<=TARGETS['max_relative_nll_change'] for v in loss.values()),
            'no_task_group_drop':all(v['delta_pp']>=TARGETS['min_solve_delta_pp'] for v in measures.values()),
            'all_long_edits':all(measures[f'edit-{w}K']['candidate']==3 for w in WINDOWS),
            'answer_and_prefill_logits_parity':None, 'loss_parity':None}
    if placement is not None:
        checks['placement_ids_and_logits']=same_format(a,b)
        ra,rb=[read_rows((p/loss_file).read_bytes(),keys['tasks']) for p in (reference,candidate)]
        checks['placement_loss_exact']=all(x[k]==y[k] for x,y in zip(ra,rb) for k in ('last','hits','loss_sum'))
    if replay_dir is not None:
        replayed=load(replay_dir)
        report(b,replayed)
        checks['answer_and_prefill_logits_parity']=same_format(b,replayed)
        ra,rb=[read_rows((p/loss_file).read_bytes(), keys['tasks']) for p in (candidate,replay_dir)]
        checks['loss_parity']=all(x[k]==y[k] for x,y in zip(ra,rb) for k in ('last','hits','loss_sum'))
    summary=dict(split=split,checks=checks,groups=measures,likelihood=loss)
    if placement is not None:
        summary['placement']=placement
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--tok',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--replay',type=Path)
    p.add_argument('--split',choices=['dev','confirm'],default='confirm')
    p.add_argument('--placement',choices=PLACEMENTS,help='require exact GT1 replay with a pinned CUDA placement build')
    args=p.parse_args()
    if args.placement and not args.candidate:
        p.error("placement comparison requires a candidate")
    count=verify(args.root)
    if not args.reference:
        if args.candidate or args.replay:
            p.error("missing reference")
        print(count,"distinct prompts, pins checked")
    else:
        if not args.tok or not args.model:
            p.error("need reference --tok and --model")
        if sha(args.model)!=TARGETS['weights']:
            p.error("need pinned GT1 tokenizer")
        pieces=decode_pieces(args.tok,args.model)
        if args.candidate:
            result=assess(args.root,args.reference,args.candidate,pieces,args.replay,args.split,args.placement)
        else:
            result=replay(args.root,args.reference,pieces)
        print(json.dumps(result,indent=2,allow_nan=False))
        if 'checks' in result and not all(result['checks'].values()):
            raise SystemExit(1)
