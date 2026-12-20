"""Compare complete token by layer grids from two single-prompt diagnostic runs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

from grade import read_rows


def prompt(path):
    size,budget,*ids=map(int,path.read_text().split())
    if size!=len(ids) or not 0<size<=131072 or not budget or any(not 0<=k<248320 for k in ids):
        raise ValueError('expected one generation request')
    key=hashlib.sha256(struct.pack(f'<{size}I',*ids)).hexdigest()
    return dict(n=size,budget=budget,prompt=key)


def grid(lines,start,stop,layers):
    if not 0<=start<stop<=131072 or stop-start>1024 or not 1<=layers<=40:
        raise ValueError('bad window')
    values={}
    for line in lines:
        if not line.startswith('spot'):continue
        match=re.fullmatch(r'spot (\d+) (\d+) ([a-f0-9]{64})',line)
        if not match:raise ValueError('invalid row')
        pos,layer=map(int,match.groups()[:2])
        key=(pos,layer)
        if key in values or not start<=pos<stop or not 0<=layer<layers:
            raise ValueError('unexpected position or layer')
        values[key]=match[3]
    if len(values)!=(stop-start)*layers:raise ValueError('missing sample')
    return values


def compare(left,right):
    if not left or left.keys()!=right.keys():raise ValueError('unpaired samples')
    changes=sorted(k for k in left if left[k]!=right[k])
    return dict(samples=len(left),differences=len(changes),
                earliest_position=changes[0] if changes else None,
                lowest_layer=min((l for _,l in changes),default=None))


def evaluate(ids,start,stop,layers,left,right,control=None):
    task=prompt(ids)
    if stop>task['n']:raise ValueError('past the end of prefill')
    def output(path):
        row,=read_rows(path.with_suffix('.jsonl').read_bytes(),[task])
        return {k:row[k] for k in ('last','ids','hits','loss_sum')}
    def samples(path):
        return grid(path.with_suffix('.log').read_text().splitlines(),start,stop,layers)
    if left.with_suffix('.log').samefile(right.with_suffix('.log')):raise ValueError('two distinct runs required')
    data=compare(samples(left),samples(right))
    runs=[output(left),output(right)]
    if control is not None:runs.append(output(control))
    data.update(prompt=task['prompt'],start=start,stop=stop,layers=layers,
                compared_outputs=len(runs),outputs_match=all(x==runs[0] for x in runs))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ids',type=Path)
    for k in ('start','stop','layers'):p.add_argument(k,type=int)
    for k in ('left','right'):p.add_argument(k,type=Path,help='path to a log or JSONL with the same stem')
    p.add_argument('--control',type=Path,help='also require identical uninstrumented output')
    report=evaluate(**vars(p.parse_args()))
    print(json.dumps(report,indent=2))
    if report['differences'] or not report['outputs_match']:raise SystemExit(1)
