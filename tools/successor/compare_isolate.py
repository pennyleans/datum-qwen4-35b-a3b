"""Audit matched 24 GB timing arms against the 4060 Ti control's tokens and digests."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

from hardware import LIVE, GEN, generation
from live_panel import ROWS, verify_files, check_pairs, meters, questions
from replay_live import trace
from grade import read_rows
from run import sha, HERE, PINS
from suite import digest

ARMS=('base','mapped','idle','local','serial','step','tier')
KERNELS=dict.fromkeys(ARMS,'serialptx')
KERNELS.update(base='ptx8',step='stepptx',tier='ptx',audit='ptx')


def check_order(lines):
    expected=[('audit','audit','ptx','16384','128','sanity.ids')]
    for suffix,order in [('A',ARMS),('B',reversed(ARMS))]:
        expected.extend((arm+suffix,arm,KERNELS[arm],'4096','64','generation.ids') for arm in order)
    observed=[tuple(x.split()[1:]) for x in lines if re.match(r'^\d{4}-\d\d-\d\dT',x)]
    if observed!=expected or lines[-2:]!=['panel finished 0','finished 0']:
        raise ValueError('incomplete or reordered panel')


def validate(work,folder):
    d=folder/'results'
    verify_files(d)
    check_order((folder/'run.log').read_text().splitlines())
    dev=list(csv.reader((d/'device.csv').read_text().splitlines(),skipinitialspace=True))
    if len(dev)!=2 or dev[1][0]!='NVIDIA GeForce RTX 3090' or int(dev[1][2].split()[0])<23552:
        raise ValueError('wrong device')
    if (d/'pins.sha').read_bytes()!=(LIVE/'isolate.manifest').read_bytes():
        raise ValueError('changed build')
    manifest={k:h for h,k in (line.split() for line in (d/'pins.sha').read_text().splitlines())}
    if (d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in manifest]:
        raise ValueError('incomplete verification')
    if (d/'pins.log').read_text().splitlines()!=['base.dpf: OK','table.dpf: OK']:
        raise ValueError('model hashes missing')
    if sha(HERE/'isolate.sh')!=manifest['execute'] or sha(work/'dev-2/keys.json')!=PINS['dev-2/keys.json']:
        raise ValueError('changed runner or questions')
    if digest(generation(work))!=manifest['generation.ids'] or digest(questions(work)['sanity.ids'])!=manifest['sanity.ids']:
        raise ValueError('unrecognized prompts')
    if (d/'stress.log').read_bytes()!=(LIVE/'overlap/stress.log').read_bytes():
        raise ValueError('graph stress check missing')
    for key in ('step','serial'):
        orig={k:h for h,k in (line.split() for line in (LIVE/(key+'.manifest')).read_text().splitlines())}
        for name in ('base','tier','ptx8/df_fwd.ptx','ptx8/df_fwd80.ptx','ptx/df_fwd.ptx','ptx/df_fwd80.ptx',
                     'base.sha','table.sha','sanity.ids'):
            target=key if name=='tier' else name.replace('ptx/',key+'ptx/')
            if manifest[target]!=orig[name]:
                raise ValueError('changed reference')
    tasks=json.loads((work/'dev-2/keys.json').read_bytes())['tasks']
    checks=[tasks[i] for i in ROWS]
    ref=LIVE/'4060-trace/results'
    verify_files(ref)
    ctl=read_rows((ref/'base.jsonl').read_bytes(),checks)
    cand=read_rows((d/'audit.jsonl').read_bytes(),checks)
    check_pairs(ctl,cand)
    log=trace(d,'audit',cand)
    if log!=trace(ref,'base',ctl) or len(log)!=246:
        raise ValueError('full logit drift')
    meters(d,'audit',True,128,cand)
    tasks=[dict(tasks[i],budget=-513) for i in GEN]
    ref=LIVE/'4060-step/results'
    verify_files(ref)
    control=read_rows((ref/'decA.jsonl').read_bytes(),tasks)
    summary={}
    for arm in ARMS:
        times=[]
        peak=[]
        for suffix in ('A','B'):
            name=arm+suffix
            rows=read_rows((d/(name+'.jsonl')).read_bytes(),tasks)
            check_pairs(control,rows)
            stats=meters(d,name,arm!='base',64,rows)
            if stats['graph_steps']!=2048:
                raise ValueError('missing graph steps')
            peak.append(stats['peak_mib'])
            times.append([1e6*r['decode_s']/512 for r in rows])
        if any(x<=0 for row in times for x in row):
            raise ValueError('invalid duration')
        # Exclude the first request of each process for a warm comparison.
        flat=times[0][1:]+times[1][1:]
        summary[arm]=dict(us=times,peak_mib=max(peak),warm_median_us=median(flat),warm_tps=1e6/median(flat))
    diffs={}
    for a,b in list(zip(ARMS,ARMS[1:]))+[('base','tier')]:
        deltas=[r[i]-s[i] for r,s in zip(summary[b]['us'],summary[a]['us']) for i in (1,2,3)]
        diffs[a+' to '+b]={'median_us':median(deltas),'min_us':min(deltas),'max_us':max(deltas)}
    return dict(device=dev[1],audit_prompts=len(checks),step_digests=len(log),decode_steps=2*len(ARMS)*2048,
                timings=summary,difference=diffs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--folder',type=Path,default=LIVE/'isolate')
    args=p.parse_args()
    print(json.dumps(validate(args.work,args.folder),indent=2,allow_nan=False))
