"""Summarize a dedicated handoff window. Include failed attempts in elapsed time."""
import argparse
import json
from pathlib import Path

def report(rows,completed,seconds,hourly):
    if completed<0 or seconds<=0 or hourly<0:
        raise ValueError("check time, rate and completion count")
    def total(k):
        return sum(r.get(k,0) for r in rows)
    def rate(a,b):
        return round(a/b,3) if b else None
    cost=seconds*hourly/3600
    return dict(requests=len(rows),errors=sum(r.get('finish') in ('error','cancelled','length') for r in rows),
        completed=completed,seconds=round(seconds,3),hourly_usd=hourly,
        estimated_usd=round(cost,6),estimated_usd_per_completed=round(cost/completed,6) if completed else None,
        reused=total('cached'),prefilled=total('new'),generated=total('generated'),
        prefill_tps=rate(total('new'),sum(r['prefill_s'] for r in rows if r.get('new'))),
        decode_tps=rate(sum(max(0,r.get('generated',0)-1) for r in rows),total('decode_s')),
        accepted=total('accepted'),issued=total('issued'),tried=total('tried'),
        acceptance_pct=rate(100*total('accepted'),total('issued')),
        checked_pct=rate(100*total('accepted'),total('tried')))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('--completed',required=True,type=int,help="independently verified completions")
    p.add_argument('--seconds',required=True,type=float,help="entire measured window, including retries and idle time")
    p.add_argument('--hourly',type=float,required=True,help="assumed USD per hour")
    a=p.parse_args()
    print(json.dumps(report([json.loads(s) for s in a.log.read_text().splitlines()],a.completed,a.seconds,a.hourly),indent=2))
