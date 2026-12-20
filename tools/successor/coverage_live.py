"""Separate short CPU replay coverage from rows that reach sparse selection."""
import argparse
from pathlib import Path
import json

from grade import read_rows
from hardware import LIVE, MACHINES, source
from live_panel import ROWS, check_pairs, questions
from replay_live import SHORT, compare
from selection import manifest
from suite import digest


def reaches(row):
    # GT1 keeps 512 closed pools of four tokens. The last chosen ID
    # is an output and does not itself go back through attention.
    last=row['n']+max(0,len(row['ids'])-1)
    return last//4>512


def coverage(work,*,joint=False,paired=False):
    control=compare(work)
    inputs=questions(work)
    tasks=json.loads((work/'dev-2/keys.json').read_bytes())['tasks']
    sanity=[tasks[i] for i in ROWS]
    cpu=read_rows((LIVE/'4060-cpu/results/cpu.jsonl').read_bytes(),[sanity[i] for i in SHORT])
    if paired and joint:
        raise ValueError('use separate reports for the screen and the new batch')
    panels=[(card,'joint' if paired else 'compact') for card in MACHINES]
    if joint:panels.append(('5070','joint'))
    reference=None
    checked=[]
    for card,kind in panels:
        name=card+'-'+kind+('-paired' if paired else '')
        d=source(LIVE/name,card,kind)
        if manifest(d/'pins.sha')['sanity.ids']!=digest(inputs['sanity.ids']):
            raise ValueError('changed short prompts')
        rows=read_rows((d/'live.jsonl').read_bytes(),sanity)
        check_pairs([rows[i] for i in SHORT],cpu)
        if reference is None:reference=rows
        check_pairs(rows,reference)
        checked.append(name)
    return dict(panels=checked,distinct_cuda_rows=len({v['prompt'] for v in reference}),
                cuda_generated_ids_per_panel=sum(len(v['ids']) for v in reference),
                cuda_rows_reaching_selection=sum(map(reaches,reference)),
                distinct_cpu_rows=control['cpu_prompts'],cpu_reset=control['cpu_reset'],
                cpu_generated_ids=control['cpu_generated_ids'],
                cpu_rows_reaching_selection=sum(map(reaches,cpu)),
                cpu_full_decode_digests_checked=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--joint',action='store_true')
    p.add_argument('--paired',action='store_true')
    args=p.parse_args()
    print(json.dumps(coverage(args.work,joint=args.joint,paired=args.paired),indent=2))
