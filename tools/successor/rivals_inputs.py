"""Build public development comparisons for the same Qwen4 tokenizer."""
import argparse
import json
from pathlib import Path
import random
from grade import check,STOPS
from run import sha,TARGETS,PINS
from suite import HEAD,TAIL,encode,splice,job,digest,prompt_hash

DEPTHS=(4096,65536,131072)
PICKS=256
TRIALS=3


def prompt(ids,k,tag,**task):
    return (' '.join(map(str,[len(ids),k,*ids]))+'\n').encode(),dict(
        n=len(ids),budget=k,prompt=prompt_hash(ids),task=tag,**task)


def panel(work,model,source):
    if sha(model)!=TARGETS['weights']:raise ValueError('wrong model')
    p=work/'dev-2'
    for f in ['keys.json','questions.ids']:
        if sha(p/f)!=PINS['dev-2/'+f]:raise ValueError('changed development pack')
    meta=json.loads((p/'keys.json').read_bytes())
    docs=[]
    for name,h in sorted(meta['files'].items()):
        f=source/name
        if sha(f)!=h:raise ValueError('changed source '+name)
        docs.append('\n# file: src/'+name+'\n'+f.read_text())
    tok=work/'tok'
    head,tail=encode(tok,model,[HEAD,TAIL],True)
    documents=encode(tok,model,docs)
    rng=random.Random('GT1/private/stock/01')
    inputs={};keys={}
    def save(name,rows):
        inputs[name]=b''.join(r for r,k in rows)
        keys[name]=[k for r,k in rows]
    lines=(p/'questions.ids').read_bytes().splitlines(keepends=True)
    tasks=meta['tasks']
    short=[(line,t) for line,t in zip(lines,tasks,strict=True) if t['group']=='code']
    if len(short)!=12:raise ValueError('expected 12 expression tasks')
    # One explicitly excluded warmup and twelve short code questions.
    first=[t for doc in documents for t in doc][:2048]
    warm=prompt(first,-17,'warmup',group='warmup')
    save('coding.ids',[warm,*short])
    for i in range(TRIALS):
        rng.shuffle(documents)
        filler=[token for doc in documents for token in doc]
        parts,expected=job(rng,i)
        snippets=encode(tok,model,parts)
        for depth in DEPTHS:
            length=depth+1-PICKS-len(head)-len(tail)
            tokens=head+splice(filler,snippets,length)+tail
            tag=f'edit-{depth//1024}K'
            row=prompt(tokens,-PICKS,f'{tag}/{i}',group=tag,expected=expected,rotation=i)
            save(f'p{depth}-{i}.ids',[warm,row])
    return inputs,keys


def answer(task,ids,pieces):
    before=[]
    for x in ids:
        if x in STOPS:break
        before.append(x)
    text=b''.join(pieces[x] for x in before).decode(errors='replace')
    # Generation after the first stop contributes only to the speed test.
    return dict(length=len(before),stopped=len(before)<len(ids),**check(task,text))


def write(dest,inputs,keys):
    dest.mkdir()
    for name,raw in inputs.items():(dest/name).write_bytes(raw)
    payload=dict(pins={k:digest(v) for k,v in inputs.items()},tasks=keys)
    (dest/'local-keys.json').write_text(json.dumps(payload,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','model','src','out'):p.add_argument(name,type=Path)
    a=p.parse_args()
    write(a.out,*panel(a.work,a.model,a.src))
