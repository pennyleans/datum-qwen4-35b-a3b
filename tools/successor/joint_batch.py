"""Grade the locked three-card comparison without substituting single runs."""
import argparse
import json
from pathlib import Path
import coverage_live
from hardware import LIVE,MACHINES
import interrupted
import joint_review
import narrow
from live_panel import tokenizer
import placement_audit
from review_live import CHECKS,recorded


def verdict(panels,memory):
    if (set(panels)!=set(MACHINES) or memory['schedule']!='joint'
        or set(memory['devices'])!=set(MACHINES)):
        raise ValueError('incomplete or mixed hardware batch')
    failures={}
    for index,device in enumerate(MACHINES):
        result=panels[device]
        checks=result['checks']
        observed=memory['devices'][device]
        if (result['schedule']!='joint' or result['edit']['rotation']!=index
            or result['paired_batch']!=(128 if not index else 64)
            or observed['pairs']!=4 or observed['sampled_saved_mib']!=result['stats']['saved_mib']
            or set(checks)!=CHECKS or not all(type(x) is bool for x in checks.values())
            or type(observed['above_target']) is not bool):
            raise ValueError('wrong measurement protocol')
        for key,ok in sorted(dict(checks,allocator=observed['above_target']).items()):
            if not ok:failures.setdefault(key,[]).append(device)
    return dict(physical_checks_passed=not failures,failed=failures,
                confirmation_included=False,long_cpu_replay_included=False)


def review(work,model,*,write=False):
    joint_review.pins()
    pieces=tokenizer(work/'tok',model)
    old=recorded('4060-narrow',interrupted.inspect(work,model,pieces=pieces))
    if old['qualified'] is not False or not old['mismatches']:
        raise ValueError('missing interrupted run')
    panels={}
    summary={}
    for device in MACHINES:
        data=narrow.inspect(work,model,device,pieces=pieces,schedule='joint')
        name=device+'-joint-paired'
        file=LIVE/name/'report.json'
        if write and not file.exists():
            with file.open('x') as f:print(json.dumps(data,indent=2,allow_nan=False),file=f)
        panels[device]=recorded(name,data)
        summary[device]=dict(batch=data['paired_batch'],driver=data['device'][1],
            stats=data['stats'],mismatches=data['mismatches'],edit=data['edit']['correct'],
            paired_ratios=[{k:b[k]/a[k] for k in ('prefill','decode')} for a,b in data['runs'][1:]],
            single_fill={k:{f:x[f] for f in ('prefill','decode','free_mib')} for k,x in data['full'].items()})
    memory=placement_audit.reconcile('joint')
    return dict(status=verdict(panels,memory),devices=summary,memory=memory,
                coverage=coverage_live.coverage(work,paired=True),unresolved_arizona=sorted(old['mismatches']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('--record',action='store_true',help='create missing device reports')
    args=p.parse_args()
    result=review(args.work,args.model,write=args.record)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result['status']['physical_checks_passed']:raise SystemExit(1)
