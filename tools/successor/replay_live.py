"""Recheck CPU prompts and all per-step vocabulary digests without timing them."""
import argparse
import json
from pathlib import Path
import re
from grade import read_rows
from hardware import LIVE, source
from live_panel import ROWS, check_pairs, questions, verify_files
from suite import digest

SHORT=(*range(10),13)


def shortened(work):
    lines=questions(work)['sanity.ids'].splitlines(keepends=True)
    return b''.join(lines[i] for i in SHORT)


def trace(d,key,rows):
    steps=[]
    for line in (d/(key+'.log')).read_text().splitlines():
        if line.startswith('decode '):
            m=re.fullmatch(r'decode (\d+) (\d+) ([0-9a-f]{64})',line)
            if not m:
                raise ValueError('malformed step digest')
            steps.append((int(m[1]),int(m[2]),m[3]))
    expected=[(i,j) for i,row in enumerate(rows) for j in range(1,len(row['ids']))]
    if [(i,j) for i,j,_ in steps]!=expected or not steps:
        raise ValueError('truncated or reordered decode')
    return steps


def compare(work,bank=LIVE):
    tasks=json.loads((work/'dev-2/keys.json').read_bytes())['tasks']
    sanity=[tasks[i] for i in ROWS]
    ref=source(bank/'4060','4060','serial')
    baseline=read_rows((ref/'control.jsonl').read_bytes(),sanity)
    cpu=bank/'4060-cpu/results'
    logs=bank/'4060-trace/results'
    for d,key,file in [(cpu,'cpu','short.ids'),(logs,'trace','sanity.ids')]:
        verify_files(d)
        if (d/'pins.sha').read_bytes()!=(LIVE/(key+'.sha')).read_bytes():
            raise ValueError('incorrect build manifest')
        manifest={k:h for h,k in (l.split() for l in (d/'pins.sha').read_text().splitlines())}
        if digest(shortened(work) if key=='cpu' else questions(work)[file])!=manifest[file]:
            raise ValueError('wrong replay inputs')
        if (d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in manifest]:
            raise ValueError('replay build verification failed')
    computed=read_rows((cpu/'cpu.jsonl').read_bytes(),[sanity[i] for i in SHORT])
    check_pairs(computed,[baseline[i] for i in SHORT])
    if computed[0]['last']!=computed[-1]['last'] or computed[0]['ids']!=computed[-1]['ids']:
        raise ValueError('reset divergence')
    traces=[]
    for k in ('base','tier'):
        rows=read_rows((logs/(k+'.jsonl')).read_bytes(),sanity)
        check_pairs(rows,baseline)
        traces.append(trace(logs,k,rows))
    if traces[0]!=traces[1]:
        raise ValueError('full-vocabulary decode drift')
    return dict(cpu_prompts=len(computed)-1,cpu_reset=True,
                cpu_generated_ids=sum(len(r['ids']) for r in computed),
                cuda_prompt_digests=len(baseline),cuda_decode_digests=len(traces[0]),
                cuda_generated_ids=sum(len(r['ids']) for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--short',type=Path)
    args=p.parse_args()
    if args.short:
        with args.short.open('xb') as f:
            f.write(shortened(args.work))
    else:
        print(json.dumps(compare(args.work),indent=2))
