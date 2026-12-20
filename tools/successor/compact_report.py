"""Regrade both selection experiments. Keep speed and capacity tied to the executable."""
import argparse
import json
from pathlib import Path

from hardware import LIVE, MACHINES
import interrupted
import launch_review
from live_panel import tokenizer
import narrow
import no_fit
import placement_audit
from review_live import CHECKS, recorded
import selection


def verdict(main,grid):
    machines=set(MACHINES)
    if set(main)!=machines or set(grid)!=machines:
        raise ValueError('missing GPU')
    speed={'memory','prefill','decode'}
    def tally(records,fields):
        for tests in records.values():
            if set(tests)!=fields or any(type(x) is not bool for x in tests.values()):
                raise ValueError('missing check or invalid verdict')
        return {k:[d for d in MACHINES if d in records and not records[d][k]]
                for k in sorted(fields) if not all(t[k] for t in records.values())}
    screened=[d for d in MACHINES if grid[d] is None]
    if screened!=['5060']:raise ValueError('wrong exploratory arm')
    return dict(compact_failures=tally(main,CHECKS),
                thin_failures=tally({d:p for d,p in grid.items() if p is not None},speed),
                thin_unmeasured=screened,thin_capacity_checked=False,
                confirmation_included=False,independent_backend_included=False)


def regrade(work,model,*,write=False):
    recorded('selection',selection.evaluate())
    pieces=tokenizer(work/'tok',model)
    az=recorded('4060-narrow',interrupted.inspect(work,model,pieces=pieces))
    if az.get('qualified') is not False or not az['mismatches']:
        raise ValueError('missing interrupted run')
    nv=recorded('5070-nebraska',no_fit.inspect(work,model,pieces=pieces))
    main={}
    grid={}
    summary={}
    for device in MACHINES:
        primary=narrow.inspect(work,model,device,pieces=pieces,schedule='compact')
        follow=launch_review.inspect(work,device)
        for arm,data in [('compact',primary),('thin',follow)]:
            name=device+'-'+arm
            report=LIVE/name/'report.json'
            if write and not report.exists():
                with report.open('x') as f:
                    print(json.dumps(data,indent=2,allow_nan=False),file=f)
            recorded(name,data)
        main[device]=primary['checks']
        grid[device]=follow['checks']
        summary[device]=dict(batch=primary['paired_batch'],driver=primary['device'][1],
                             compact=primary['stats'],mismatches=primary['mismatches'],
                             single_fill={k:{f:x[f] for f in ('prefill','decode','free_mib')}
                                          for k,x in primary['full'].items()},
                             thin=follow['stats'])
    memory={k:placement_audit.reconcile(k) for k in ('compact','thin')}
    for arm in memory:
        for device,observed in memory[arm]['devices'].items():
            stats=summary[device][arm]
            if stats and observed['sampled_saved_mib']!=stats['saved_mib']:
                raise ValueError('inconsistent memory checks')
    return dict(status=verdict(main,grid),memory=memory,unresolved_arizona=sorted(az['mismatches']),
                failed_control_nebraska=nv['allocation'],devices=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('--record',action='store_true',help='create missing per-device reports')
    args=p.parse_args()
    result=regrade(args.work,args.model,write=args.record)
    print(json.dumps(result,indent=2,allow_nan=False))
    if (result['status']['compact_failures'] or result['unresolved_arizona'] or
        any(not v['above_target'] for v in result['memory']['compact']['devices'].values())):
        raise SystemExit(1)
