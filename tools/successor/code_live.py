"""Check a colocated programming and function-search panel against the GT1 controls."""
import argparse
import json
from pathlib import Path
import tempfile

from grade import grade, read_rows
from hardware import LIVE, source
from live_panel import check_pairs, meters, tokenizer
from run import PINS, HERE, sha


def check_prompts(d):
    pins=(d/'questions.sha').read_text().splitlines()
    if pins!=[PINS[key+'/questions.ids']+'  '+key+'.ids' for key in ('december','read')]:
        raise ValueError('wrong prompts')
    if (d/'questions.log').read_text().splitlines()!=['december.ids: OK','read.ids: OK']:
        raise ValueError('unverified prompts')


def assess(work,model,archive):
    from judge_wasi import Judge, score, ENGINE, ARCHIVE, FUEL, MEMORY
    for p in ('december/questions.ids','read/questions.ids','december/manifest.json','read/keys.json'):
        if sha(work/p)!=PINS[p]:
            raise ValueError('changed coding panel')
    d=source(LIVE/'5060-code','5060','overlap')
    check_prompts(d)
    tasks=json.loads((work/'december/manifest.json').read_bytes())['tasks']
    names=json.loads((work/'read/keys.json').read_bytes())['tasks']
    raw=d/'code.jsonl'
    rows=read_rows(raw.read_bytes(),tasks+names)
    ref=HERE/'receipts/activation/control/december.jsonl'
    code=read_rows(ref.read_bytes(),tasks)
    search=(HERE/'receipts/3090/results/extra.jsonl').read_bytes().splitlines()[:-1]
    check_pairs(rows,code+read_rows(b'\n'.join(search),names))
    pieces=tokenizer(work/'tok',model)
    # The combined process numbers all rows together. Reindex only after the
    # unsplit receipt has matched every full prompt and output from GT1.
    tail=b'\n'.join(json.dumps(dict(r,row=i)).encode() for i,r in enumerate(rows[len(code):]))
    found=grade(work/'read',tail,pieces)
    with tempfile.TemporaryDirectory() as tmp:
        tests=score(Judge(archive,Path(tmp)),tasks,rows[:len(code)],pieces)
    prior=json.loads((HERE/'receipts/activation/all-cases.json').read_text())
    if sha(ref)!=prior['raw'] or json.loads(json.dumps(tests))!=prior['tasks']:
        raise ValueError('judge result drift')
    return dict(wasmtime=ENGINE,cpython=ARCHIVE,fuel=FUEL,memory=MEMORY,raw=sha(raw),
                matched=len(rows),tasks=tests,search=found['groups'],
                functions={x['task']:x['correct'] for x in found['rows']},
                prompt_tokens=sum(x['n'] for x in rows),
                choices=sum(len(x['ids']) for x in rows),
                cases_total=sum(x['total'] for x in tests.values()),
                strict=sum(x['status']=='pass' for x in tests.values()),
                cases_passed=sum(x['passed'] for x in tests.values()),
                **meters(d,'code',True,768,rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','model','archive'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(assess(args.work,args.model,args.archive),indent=2))
