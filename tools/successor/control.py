"""Recheck the 24 GB CUDA reference using the pinned dev questions and both G0 runs."""
import argparse
import json
from pathlib import Path

from grade import grade, read_rows
from qualify import verify, development_keys, decode_pieces
from run import TARGETS, PINS, INPUTS, sha, verify_run

HERE=Path(__file__).resolve().parent
REF=HERE/'receipts/activation/control'


def check(a):
    verify(a.root)
    run=verify_run(REF,'dev')
    if run['model']!=sha(a.model) or run['model']!=TARGETS['weights'] or run['table']!=TARGETS['table']:
        raise ValueError('wrong reference')
    c=run['batches']['december']
    if c['questions']!=PINS[INPUTS['december']] or c['output']!=sha(REF/'december.jsonl'):
        raise ValueError('changed December run')
    scores=grade(a.root/'dev-2',(REF/'dev.jsonl').read_bytes(),decode_pieces(a.tok,a.model))
    tasks=development_keys(a.root)['tasks']
    base,new=[read_rows(p.read_bytes(),tasks) for p in
              (HERE/'receipts/3090/results/loss.jsonl',REF/'g0.jsonl')]
    if any(x[k]!=y[k] for x,y in zip(base,new) for k in ('last','loss_sum','hits')):
        raise ValueError('G0 disagreement')
    count=sum(r['n']-1 for r in new)
    secondary={g:sum(r['content'] for r in scores['rows'] if r['group']==g)
               for g in ('math','reasoning','instructions','french','japanese')}
    edits={}
    for group in scores['groups']:
        if group.startswith('edit-'):
            rows=[r for r in scores['rows'] if r['group']==group]
            edits[group]=dict(tokens=[r['n'] for r in rows],
                              prefill=sum(r['n'] for r in rows)/sum(r['prefill_s'] for r in rows))
    return dict(groups=scores['groups'],content=secondary,edits=edits,predictions=count,
                nats=sum(r['loss_sum'] for r in new)/count,hits=sum(r['hits'] for r in new),
                matched_g0_rows=len(new))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','tok','model'):
        p.add_argument(arg,type=Path)
    print(json.dumps(check(p.parse_args()),indent=2,allow_nan=False))
