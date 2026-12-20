"""Locate the measured decode gap without inferring an individual kernel's cost."""
import json
import math
import re
from statistics import median
from hardware import LIVE, source
from live_panel import check_pairs, meters

PARTS=('input','queue','wait')
PATTERN=re.compile(r'^step split, ms per step as host inputs / queueing the launches / waiting for the card: '
                   r'(\d+\.\d{3}) / (\d+\.\d{3}) / (\d+\.\d{3})$',re.M)


def read_step(log,row):
    if row['n']!=65281 or len(row['ids'])!=256:
        raise ValueError('not a full 64K pair')
    values=PATTERN.findall(log)
    if len(values)!=1:
        raise ValueError('missing or ambiguous step split')
    micro=[round(1000*float(v)) for v in values[0]]
    wall=row['decode_s']*1e6/255
    if not math.isfinite(wall) or abs(sum(micro)-wall)>25:
        raise ValueError('timing split does not account for decode')
    return dict(zip(PARTS,micro),wall=round(wall,1))


def inspect(path,card,schedule,batch):
    d=source(path,card,schedule)
    deltas=[]
    rows=[]
    for i in range(4):
        times=[]
        for arm in ('base','tier'):
            key=arm+str(i)
            row=json.loads((d/(key+'.jsonl')).read_bytes())
            meters(d,key,arm=='tier',batch,[row])
            if rows:
                check_pairs([rows[0]],[row])
            rows.append(row)
            times.append(read_step((d/(key+'.log')).read_text(),row))
        a,b=times
        if i:
            deltas.append({k:round(b[k]-a[k],1) for k in a})
    return dict(batch=batch,schedule=schedule,paired_delta_us=deltas,
                median_delta_us={k:median(row[k] for row in deltas) for k in a})


if __name__=='__main__':
    print(json.dumps({k:inspect(LIVE/k,k,s,b) for k,s,b in
                      [('4060','serial',128),('5060','overlap',64)]},indent=2))
