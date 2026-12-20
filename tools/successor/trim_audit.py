"""Recheck the two reduced-grid projection experiments and their paired times."""
import csv
import json
from statistics import median

from columns import measurements,LAYERS
from hardware import LIVE
from run import sha

ROOT=LIVE/'trim'


def summarize():
    expected=['empty.diff','trim.csv','trim2.csv','modules.sha']
    lines=(ROOT/'SHA256SUMS').read_text().splitlines()
    if lines!=[sha(ROOT/f)+'  '+f for f in expected]:
        raise ValueError('projection inputs changed')
    base=(LIVE/'thin.manifest').read_text().splitlines()
    if (ROOT/'modules.sha').read_text().splitlines()[0].split()[0]+'  ptx/df_fwd80.ptx' not in base:
        raise ValueError('wrong reference module')
    reports=[]
    for name in expected[1:3]:
        f=ROOT/name
        widths=measurements(f,['existing','trim'])
        times={}
        with f.open() as stream:
            for row in csv.DictReader(stream):
                key=tuple(int(row[x]) for x in ('projection','columns','repeat','module'))
                times[key]=float(row['us'])
        rows={}
        for i,label in enumerate(LAYERS):
            ratios=[times[i,w,j,0]/times[i,w,j,1] for layer,w,j,m in times
                    if layer==i and m==0 and w>0]
            if len(ratios)!=36:
                raise ValueError('incomplete timing')
            rows[label]=dict(pairs=len(ratios),ratio=median(ratios),
                             mixed_outputs=widths[label]['0']['outputs'])
        reports.append(rows)
    return reports


if __name__=='__main__':
    print(json.dumps(summarize(),indent=2,allow_nan=False))
