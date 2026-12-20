"""Verify a paired greedy Glimmer run against independent ordinary outputs."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from compare_prefill import parse, read, check


def fields(line):
    return dict(word.split('=', 1) for word in line.split() if '=' in word)


def validate_round(row, dist, steps, stop):
    rounds, hits, tried, issued = (int(row[k]) for k in ('rounds','accepted','tried','issued'))
    check(rounds>0 and len(dist)==16 and min(dist)>=0 and sum(dist)==rounds, 'block histogram')
    check(hits==sum(i*n for i,n in enumerate(dist)), 'acceptance count')
    # An all-accepted 15-token tail can end exactly at the generation cap.
    no_bonus=dist[-1]-(steps-tried)
    check(issued==rounds*15 and tried<=steps and 0<=no_bonus<=hits+rounds-steps, 'proposal count')
    check(hits <= tried <= issued and steps <= hits+rounds <= steps+1, 'block yield')
    check(int(row['stop'])==stop, 'stop position')
    for name in ('decode_s','draft_s','verify_s','init_s','stop_s'):
        val=float(row[name])
        check(0 <= val <= float(row['decode_s']) and math.isfinite(val), 'time '+name)
    if stop>1:
        n,h,k=(int(row[key]) for key in ('stop_rounds','stop_hits','stop_tried'))
        check(0<n<=rounds and 0<=h<=min(k,hits) and k<=min(n*15,tried), 'stop counts')
        check(stop-1<=h+n<=stop and float(row['stop_s'])>0, 'stop yield')


def compare(inputs, trial, control_inputs, control):
    qs=parse(inputs)
    header, outputs, runs=read(trial,qs)
    check(qs and len(qs)==len(outputs), 'missing inputs')
    prior=parse(control_inputs)
    _, refs, cold=read(control,prior)
    log=trial.with_suffix('.log').read_text().splitlines()
    check(any(x.startswith('assistant=') and 'audit=0' in x for x in log), 'no assistant')
    check(sum(x.startswith(('input=', 'repeat ', 'audit ', 'ordinary ')) for x in log)==5*len(qs), 'extra or missing records')
    reports=[]
    starts=[i for i,x in enumerate(log) if x.startswith('input=')]+[len(log)]
    for i,(prompt,out,first) in enumerate(zip(qs,outputs,runs,strict=True)):
        j=prior.index(prompt)
        check(out==refs[j] and first['logits_sha']==cold[j]['logits_sha'], 'cold control')
        segment=log[starts[i]:starts[i+1]]
        ab=[fields(x) for x in segment if x.startswith(('input=', 'repeat ', 'audit '))]
        ba=[fields(x) for x in segment if x.startswith('ordinary ')]
        dist=[list(map(int,x.split()[1:])) for x in segment if x.startswith('accepted_per_block ')]
        check(len(ab)==len(dist)==3 and len(ba)==2, 'missing paired trial')
        steps=len(out)-1
        stop=next((k+1 for k,x in enumerate(out) if x in (200001,200008)),0)
        for row in ab+ba:
            check(row['output_sha']==first['output_sha'] and int(row['input'])==len(prompt), 'changed replay')
            check(int(row['stop'])==stop, 'stop')
            check(0<=float(row['stop_s'])<=float(row['decode_s'])<math.inf and float(row['decode_s'])>0, 'timing')
        for k,(row,hist) in enumerate(zip(ab,dist,strict=True)):
            validate_round(row,hist,steps,stop)
            check(int(row['checked'])==(steps if k==2 else 0), 'full-vector audit')
            check(float(row['prefill_s'])==float(first['prefill_s']), 'different prefill')
            check(hist==dist[0] and all(row[key]==first[key] for key in
                  ('prompt_sha','logits_sha','generated','stop_hits','stop_tried','stop_rounds')), 'unstable proposal')
        def rate(rows, count=steps, time='decode_s'):
            return count/mean(float(r[time]) for r in rows)
        draft=ab[:2]
        report=dict(input=len(prompt),positions=len(prompt)+steps,
                    prompt_tps=float(first['prompt_tps']),prefill_s=float(first['prefill_s']),
                    ordinary=rate(ba),assisted=rate(draft),init_s=mean(float(r['init_s']) for r in draft),
                    accepted=int(first['accepted']),issued=int(first['issued']),checked=int(first['tried']),
                    blocks=int(first['rounds']),exact_vectors=steps,stop=stop)
        if stop>1:
            report.update(natural_ordinary=rate(ba,stop-1,'stop_s'),natural_assisted=rate(draft,stop-1,'stop_s'),
                          natural_accepted=int(first['stop_hits']),natural_tried=int(first['stop_tried']),natural_blocks=int(first['stop_rounds']),
                          output_sha256=first['output_sha'])
        reports.append(report)
    return dict(header=header,rows=reports)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','trial','control_inputs','control'):
        p.add_argument(k,type=Path)
    print(json.dumps(compare(**vars(p.parse_args())),indent=2,allow_nan=False))
