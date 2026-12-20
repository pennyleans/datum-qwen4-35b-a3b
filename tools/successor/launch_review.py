"""Audit the grid-size follow-up separately from the complete capacity panel."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from grade import read_rows
from hardware import LIVE, MACHINES, source
from live_panel import repeated, meters, check_pairs
from panel import capacity
from qualify import full_window
from run import TARGETS
from selection import check_pins, manifest


def order(log,num,batch):
    events=[]
    dates=[]
    for line in log.splitlines():
        if ' ctx ' in line:
            utc,_,item=line.partition(' ')
            dates.append(datetime.strptime(utc,'%Y-%m-%dT%H:%M:%SZ'))
            events.append(item)
        elif ' exit ' in line or line.startswith(('match ','panel finished ','finished ')):
            events.append(line)
    plan=[]
    for i in range(num):
        for arm in (('tier','base') if i%2 else ('base','tier')):
            plan.extend([f'{arm}{i} {arm} ctx 65536 batch {batch} w65536.ids',f'{arm}{i} exit 0'])
        plan.append(f'match base{i} tier{i}')
    if events!=plan+['panel finished 0'] or any(a>=b for a,b in zip(dates,dates[1:])):
        raise ValueError('follow-up order or exit code changed')


def report(device,runs):
    num=1 if device=='5060' else 4
    if len(runs)!=num or any(len(pair)!=2 for pair in runs):
        raise ValueError('wrong number of trials')
    if num==1:
        return dict(screen_only=True,runs=runs,stats=None,checks=None)
    stats=repeated(runs)
    return dict(screen_only=False,runs=runs,stats=stats,
                checks=dict(memory=stats['saved_mib']>=TARGETS['matched_saving_mib'],
                            prefill=stats['ratios']['prefill']>=TARGETS['min_prefill_ratio'],
                            decode=stats['ratios']['decode']>=TARGETS['min_decode_ratio']))


def inspect(work,device):
    check_pins()
    parent=source(LIVE/(device+'-compact'),device,'compact')
    folder=LIVE/(device+'-thin')
    d=source(folder,device,'thin')
    num=1 if device=='5060' else 4
    batch=128 if device=='4060' else 64
    order((folder/'run.log').read_text(),num,batch)
    if any((d/f).read_bytes()!=(parent/f).read_bytes() for f in ('device.csv','pins.log','paired.log')):
        raise ValueError('card or batch changed')
    pins=manifest(d/'pins.sha')
    if ((d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in pins]
        or int((d/'paired.log').read_text())!=batch
        or {p.stem for p in d.glob('*.jsonl')}!={f'{a}{i}' for i in range(num) for a in ('base','tier')}):
        raise ValueError('missing verification or unexpected files')
    task=capacity(work/'dev-2',65536)[1]
    ref=read_rows((source(LIVE/'4060','4060','serial')/'base0.jsonl').read_bytes(),[task])
    def trial(k):
        rows=read_rows((d/(k+'.jsonl')).read_bytes(),[task])
        check_pairs(rows,ref)
        return dict(**full_window(rows[0],task,64),last=rows[0]['last'],
                    **meters(d,k,k.startswith('tier'),batch,rows))
    runs=[[trial(f'{arm}{i}') for arm in ('base','tier')] for i in range(num)]
    return dict(device=device,paired_batch=batch,**report(device,runs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('device',choices=MACHINES)
    args=p.parse_args()
    data=inspect(args.work,args.device)
    print(json.dumps(data,indent=2,allow_nan=False))
    if data['screen_only'] or not all(data['checks'].values()):raise SystemExit(1)
