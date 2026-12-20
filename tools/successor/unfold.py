"""Check a three-way paired decode run on the device which ran the prefill panel."""
import argparse
import csv
import json
from math import isfinite
from statistics import median
from pathlib import Path
import re

from compare_follow import paired, keys
from hardware import LIVE, MACHINES, GEN, generation, source
from live_panel import check_pairs, meters, verify_files, questions, ROWS
from grade import read_rows
from replay_live import trace
from run import HERE, sha
from suite import digest

LABELS=('parent','late','early')
NAMES=('baseA','tierA','nibA','nibB','tierB','baseB')


def micro(d):
    lines=(d/'graph.sha').read_text().splitlines()
    pins=dict((key,h) for h,key in (x.split() for x in (LIVE/'unfold.manifest').read_text().splitlines()))
    if len(lines)!=4 or any(lines[row].split()[0]!=pins[p+'/df_fwd.ptx']
                            for row,p in [(1,'ptx'),(3,'newptx')]):
        raise ValueError('unrecognized projection binaries')
    with (d/'graph.csv').open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=108:raise ValueError('incomplete projection replay')
    out={}
    for op,key in enumerate(['gate','down']):
        timings={name:[] for name in LABELS}
        regs={}
        for turn in range(18):
            for slot in range(3):
                row=rows[op*54+3*turn+slot]
                idx=(turn//2+(2-slot if turn%2 else slot))%3
                label=LABELS[idx]
                if [int(row[k]) for k in ('operation','module','repeat','outputs')]!=[op,idx,turn,4096]:
                    raise ValueError('kernel order mismatch')
                us=float(row['us'])
                count=int(row['registers'])
                if (not isfinite(us) or us<=0 or count<=0 or regs.setdefault(label,count)!=count):
                    raise ValueError('bad timing or register count')
                timings[label].append(us)
        out[key]={label:dict(registers=regs[label],median_us=median(times),
                             paired_ratio=median(t/base for t,base in zip(times,timings['parent'])))
                  for label,times in timings.items()}
    return out


def stage(work,folder):
    # Reuse the pinned control and plain step module of the physical run.
    files=LIVE/'unfold.manifest'
    pins={key:h for h,key in (x.split() for x in files.read_text().splitlines())}
    ref=LIVE/'4060-trace/results'
    log=(ref/'base.log').read_bytes().splitlines(keepends=True)
    checks={'trace.ref':digest(b''.join(s for s in log if s.startswith(b'decode '))),
            'run.sh':sha(HERE/'unfold.sh'),'generation.ids':digest(generation(work)),
            'functions.sh':digest((HERE/'isolate.sh').read_bytes().split(b'./live_test ')[0]),
            'sanity.ids':digest(questions(work)['sanity.ids'])}
    for h,name in (x.split() for x in (LIVE/'narrow.manifest').read_text().splitlines()):
        if not name.endswith('.ids'):checks[name]=h
    checks['newptx/df_fwd80.ptx']=checks['ptx/df_fwd80.ptx']
    checks['audit']=next(x.split()[0] for x in (LIVE/'combo.manifest').read_text().splitlines()
                         if x.split()[1]=='audit')
    checks['newptx/df_fwd.ptx']=(LIVE/'columns/graph.sha').read_text().splitlines()[-1].split()[0]
    if pins!=checks or pins['ptx/df_fwd.ptx']==pins['newptx/df_fwd.ptx']:
        raise ValueError('unrecognized input or build')
    if folder is not None:
        for k,h in pins.items():
            if sha(folder/k)!=h:raise ValueError('staged file changed: '+k)
    return pins


def verify_order(log):
    lines=log.splitlines()
    seen=[' '.join(s.split()[1:]) for s in lines if re.match(r'^\d{4}-\d\d-\d\dT',s)]
    order=['audit audit newptx 16384 128 sanity.ids']
    for label in NAMES:
        binary,ptx={'base':('base','ptx8'),'tier':('tier','ptx'),'nib':('tier','newptx')}[label[:-1]]
        order.append(f'{label} {binary} {ptx} 4096 64 generation.ids')
    same=[s for s in lines if s.startswith('match ')]
    if (seen!=order or lines[-1:]!=['panel finished 0'] or
            same!=['match baseA '+n for n in NAMES[1:]]):
        raise ValueError('wrong order or incomplete panel')


def inspect(work,device):
    folder=LIVE/(device+'-unfold')
    verify_order((folder/'run.log').read_text())
    d=folder/'results'
    parent=source(LIVE/(device+'-narrow'),device[:4],'narrow')
    verify_files(d)
    pins=stage(work,None)
    if (any((parent/k).read_bytes()!=(d/k).read_bytes() for k in ['pins.log','device.csv'])
        or (d/'pins.sha').read_bytes()!=(LIVE/'unfold.manifest').read_bytes()
        or (d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in pins]
        or {p.stem for p in d.glob('*.jsonl')}!={'audit',*NAMES}):
        raise ValueError('wrong staged files or card')
    tasks=keys(work)
    smoke=[tasks[i] for i in ROWS]
    ref=LIVE/'4060-trace/results'
    audit=read_rows((d/'audit.jsonl').read_bytes(),smoke)
    truth=read_rows((ref/'base.jsonl').read_bytes(),smoke)
    check_pairs(audit,truth)
    check_pairs(audit,read_rows((parent/'live.jsonl').read_bytes(),smoke))
    if (trace(d,'audit',audit)!=trace(ref,'base',truth) or
        meters(d,'audit',True,128,audit)['graph_steps']!=246):
        raise ValueError('changed vocabulary')
    selected=[dict(tasks[i],budget=-513) for i in GEN]
    prior=read_rows((LIVE/'isolate/results/baseA.jsonl').read_bytes(),selected)
    values={k:[] for k in ('base','tier','nib')}
    for name in NAMES:
        rows=read_rows((d/(name+'.jsonl')).read_bytes(),selected)
        check_pairs(rows,prior)
        if meters(d,name,name[:-1]!='base',64,rows)['graph_steps']!=2048:
            raise ValueError('incomplete generation')
        values[name[:-1]].extend(512/r['decode_s'] for r in rows[1:])
    return dict(card=device,full_logits=246,steps=2048*len(NAMES),
                against_gt1=paired(values,'base'),against_parent=paired(values,'tier')['nib'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('device',choices=(*MACHINES,'4060-iowa','micro'))
    args=p.parse_args()
    result=micro(LIVE/'columns') if args.device=='micro' else inspect(args.work,args.device)
    print(json.dumps(result,indent=2,allow_nan=False))
