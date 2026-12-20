"""Describe the expert sample without extrapolating a full-model score."""
import argparse
import json
from pathlib import Path
from statistics import median, mean


def summarize(report):
    rows=report['rows']
    if len(rows)!=20 or len({(r['layer'],r['rank']) for r in rows})!=20 or any('skipped' in r for r in rows):
        raise ValueError("incomplete expert panel")
    groups={'all':rows}
    for name,key in [('frequent',1),('median_rank',129)]:
        groups[name]=[r for r in rows if r['rank']==key]
    for name,key in [('ternary_gate',1001),('nine_level_gate',1002)]:
        groups[name]=[r for r in rows if r['gate_type']==key]
    result={}
    for name,subset in groups.items():
        g=dict(experts=len(subset),train=sum(r['train'] for r in subset),dev=sum(r['dev'] for r in subset))
        for k in ('gate','up','down','chain'):
            records=[r['checks'][k] for r in subset]
            base=[r['stored']['routed'] for r in records]
            values={}
            for key in records[0]:
                v=[r[key]['routed'] for r in records]
                values[key]=dict(mean=mean(v),median=median(v),wins=sum(x<y for x,y in zip(v,base)),
                                 median_ratio=median(x/y for x,y in zip(v,base)))
            g[k]=values
        result[name]=g
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report",type=Path)
    a=ap.parse_args()
    print(json.dumps(summarize(json.loads(a.report.read_text())),indent=2,allow_nan=False))
