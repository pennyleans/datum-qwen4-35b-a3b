"""Regrade the private adaptive-width panels together. Report, never publish."""
import argparse
import json
from pathlib import Path

import development
import interrupted
import narrow
import pass_state
import unfold
from hardware import LIVE
from live_panel import tokenizer

DEVICES=('4060-iowa','5060','5070')
CHECKS={'capacity','memory','headroom','prefill','decode','exact','edit'}


def recorded(name,calculated):
    actual=json.loads((LIVE/name/'report.json').read_bytes())
    # JSON object keys are strings, including any indexed failed rows.
    if actual!=json.loads(json.dumps(calculated,allow_nan=False)):
        raise ValueError('report disagrees with raw data: '+name)
    return calculated


def verdict(panels,az,dev):
    if set(panels)!=set(DEVICES) or any(set(p['checks'])!=CHECKS for p in panels.values()):
        raise ValueError('missing physical panel or check')
    if (az.get('qualified') is not False or not az.get('mismatches')
        or any(type(q) is not bool for p in panels.values() for q in p['checks'].values())):
        raise ValueError('missing control failure or invalid status')
    failed={k:[d for d in DEVICES if not panels[d]['checks'][k]] for k in sorted(CHECKS)}
    return dict(failed={k:v for k,v in failed.items() if v},
                development_replay_exact=dev['exact'],
                unresolved_replays={'4060-arizona':sorted(az['mismatches'])},
                confirmation_included=False)


def review(work,model):
    pieces=tokenizer(work/'tok',model)
    az=recorded('4060-narrow',interrupted.inspect(work,model,pieces=pieces))
    recorded('4060-repeat',pass_state.reread(work))
    reference=pass_state.stamps((LIVE/'5070-pass/results/fixed.log').read_text().splitlines())
    states={}
    for device in ('4060','5070'):
        name=device+'-pass'
        recorded(name,pass_state.run(work,device))
        states[device]={}
        for key in ('fixed','split','again'):
            sample=(LIVE/name/'results'/(key+'.log')).read_text().splitlines()
            states[device][key]=pass_state.compare(reference,pass_state.stamps(sample))
    dev=recorded('5070-development',development.evaluate(work,model,pieces=pieces))
    panels={}
    timing={}
    for device in DEVICES:
        p=recorded(device+'-narrow',narrow.inspect(work,model,device,pieces=pieces))
        q=recorded(device+'-unfold',unfold.inspect(work,device))
        panels[device]=p
        timing[device]=dict(batch=p['paired_batch'],saved_mib=p['stats']['saved_mib'],
                            ratios=p['stats']['ratios'],median=p['stats']['median'],
                            free={k:a['free_mib'] for k,a in p['full'].items()},
                            paired_decode_ratio_4k=q['against_parent']['median_ratio'])
    return dict(status=verdict(panels,az,dev),against_ontario_fixed=states,
                against_gt1=timing,development=dev['candidate'],g0=dev['g0'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('model',type=Path)
    args=p.parse_args()
    data=review(args.work,args.model)
    print(json.dumps(data,indent=2,allow_nan=False))
    if data['status']['failed'] or data['status']['unresolved_replays'] or not data['status']['development_replay_exact']:
        raise SystemExit(1)
