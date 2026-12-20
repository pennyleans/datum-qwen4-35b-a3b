"""Verify a complete 40-layer transfer replay and summarize the five interleaved pairs."""
from pathlib import Path
import csv
import json
import math
from statistics import median
import sys
from run import sha


def summarize(schedule,sample):
    cfg=json.loads(schedule.read_text())
    with sample.open() as f:
        rows=list(csv.DictReader(f))
    result=dict(config=sha(schedule),timings=sha(sample),batches={})
    for meta in cfg['results']:
        batch=meta['batch']
        want={(i,name,rep) for i in range(40) for name in ('dma','mapped') for rep in range(-1,5)}
        part=[r for r in rows if int(r['batch'])==batch]
        data={(int(r['layer']),r['method'],int(r['repeat'])):r for r in part}
        if len(data)!=len(part) or set(data)!=want:
            raise ValueError('incomplete replay')
        tab={}
        for i in range(40):
            ref=data[i,'dma',-1]
            for method in ('dma','mapped'):
                for n in range(-1,5):
                    r=data[i,method,n]
                    slots=int(r['checked_slots'])
                    size=(976 if i<10 or i>=35 else 1392)*1024
                    if (any(int(r[k])!=int(ref[k]) for k in ('bytes','copies','events')) or
                        int(r['bytes'])!=size*int(r['copies']) or not 0<int(r['events'])<=int(r['copies']) or
                        (n==-1 and not 0<slots==int(ref['checked_slots'])<=int(r['copies'])) or
                        (n>=0 and slots!=0) or not math.isfinite(float(r['ms'])) or float(r['ms'])<=0):
                        raise ValueError('invalid pair')
        base=[data[i,'dma',-1] for i in range(40)]
        for k in ('bytes','events','copies','checked_slots'):
            tab[k]=sum(int(r[k]) for r in base)
        if tab['bytes']!=int(meta['transfer_sample_mib']*1048576):
            raise ValueError('transfer size')
        for method in ('dma','mapped'):
            us=[sum(float(data[i,method,n]['ms']) for i in range(40))*1000/meta['sample_tokens'] for n in range(5)]
            tab[method]=dict(us_per_token=us,median=median(us))
        result['batches'][str(batch)]=tab
    if len(rows)!=2*40*2*6 or set(result['batches'])!={'1','128'}:
        raise ValueError('batch list')
    return result


if __name__=='__main__':
    print(json.dumps(summarize(*map(Path,sys.argv[1:])),indent=2))
