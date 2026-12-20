"""Keep the failed GT1 64K control and validate each completed capacity trial."""
import argparse
from pathlib import Path
import json
import re
from grade import read_rows
from hardware import LIVE,source,window,compare_smoke
from live_panel import EXPECTED,questions,meters,check_pairs,read_edit
from narrow import sequence
from qualify import development_keys
from selection import manifest
from suite import digest


def interruption(log):
    launches=[x.split(' ',1)[1] for x in log.splitlines() if ' ctx ' in x]
    exits=[x for x in log.splitlines() if ' exit ' in x or x.startswith(('match ','finished ','panel finished '))]
    if (launches!=list(sequence(2))[:7] or exits!=['live exit 0','control exit 0','match live control',
        'loss exit 0','big96 exit 0','big128 exit 0','edit2 exit 0','base0 exit 3','panel finished 3','finished 3']):
        raise ValueError('wrong interrupted panel')


def allocation(log):
    fields=re.fullmatch(r'df_cuda: asked the card for (\d+) bytes; it reports (\d+) of (\d+) free\n'
                        r'df_cuda: refused: cuMemAlloc \(2\)\n',log)
    if fields is None:raise ValueError('missing device allocation failure')
    size,free,total=map(int,fields.groups())
    if not 0<=free<size<total:raise ValueError('inconsistent allocation failure')
    return dict(request=size,free=free,total=total,short=size-free)


def inspect(work,model,*,pieces=None):
    root=LIVE/'5070-nebraska'
    d=source(root,'5070','compact')
    interruption((root/'run.log').read_text())
    failed=(d/'base0.log').read_text()
    pins=manifest(d/'pins.sha')
    if (any(pins[k]!=digest(v) for k,v in questions(work).items()) or
        (d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in pins] or
        (d/'paired.log').read_text().strip()!='64' or (d/'base0.jsonl').read_bytes() or
        failed not in (root/'run.log').read_text() or
        {f.stem for f in d.glob('*.jsonl')}!={k.split()[0] for k in list(sequence(2))[:7]}):
        raise ValueError('unexpected control or inputs')
    keys=development_keys(work)['tasks']
    rows=read_rows((d/'loss.jsonl').read_bytes(),keys[:4])
    check_pairs(rows,read_rows((EXPECTED/'g0.jsonl').read_bytes(),keys)[:4])
    ref=source(LIVE/'4060','4060','serial')
    full={str(n):window(work,d,'big'+str(n),n*1024,256,ref/f'big{n}.jsonl') for n in (96,128)}
    return dict(qualified=False,paired_speed=None,allocation=allocation(failed),
                full=full,smoke=compare_smoke(work,d),loss=meters(d,'loss',True,128,rows),
                edit=read_edit(work,d,work/'tok',model,pieces))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('model',type=Path)
    a=p.parse_args()
    print(json.dumps(inspect(a.work,a.model),indent=2,allow_nan=False))
