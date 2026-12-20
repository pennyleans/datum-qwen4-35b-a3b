"""Reconcile the GT1 expert layout with recorded allocations and sampled VRAM."""
import csv
import hashlib
import json
import re
from hardware import LIVE,MACHINES,source
from run import TARGETS

MIB=1<<20
LAYOUT=LIVE.parent/'activation/warm.layout'
PIN='463cbb49841d95d56e88b0a3dc998f924e488fb3036b3e295f223e06838b8262'


def ledger(data):
    if len(data)!=10320 or hashlib.sha256(data).hexdigest()!=PIN:
        raise ValueError('unrecognized GT1 placement')
    cut=data[10240:10280]
    backed=data[10280:]
    if any(not 0<c<b for c,b in zip(cut,backed)):
        raise ValueError('inconsistent backing bank')
    for i in range(40):
        if len(set(data[256*i:256*(i+1)]))!=256:
            raise ValueError('duplicate expert')
    down=[464*1024]*40
    gate=[(464 if 10<=i<35 else 256)*1024 for i in range(40)]
    original=removed=overflow=padding=pinned=0
    for strides in (gate,gate,down):
        heap=max(c*w for c,w in zip(cut,strides))
        overflow+=heap
        for w,c,b in zip(strides,cut,backed):
            original+=256*w
            removed+=c*w
            pinned+=b*w
            pad=(-heap)%w
            padding+=pad
            heap+=pad+(256-c)*w
    physical=original-removed+overflow+padding
    # Four addresses, clock and ages, six scalars, five index arrays,
    # request count and IDs. Align the last 64-bit stream boundary.
    state=8*(4+257)+4*(6+5*256+1+256)
    metadata=40*((state+7)//8*8+8)
    return dict(original=original,removed=removed,overflow=overflow,padding=padding,
                physical=physical,metadata=metadata,pinned=pinned,
                net=original-physical-metadata)


def held(log,placement):
    entries=re.findall(r'^GT1 placement .*$',log,re.M)
    expected=[] if placement is None else ['GT1 placement '+' '.join(
        f'{k}={placement[k]}' for k in ('original','physical','pinned','metadata'))]
    sizes=re.findall(r'^card memory: (\d+)\.(\d\d) GiB held by this context,',log,re.M)
    if entries!=expected or len(sizes)!=1:
        raise ValueError('missing allocation count or changed placement')
    whole,part=map(int,sizes[0])
    return whole*100+part


def compare(folder,counts,num):
    bounds=[]
    peaks=[[],[]]
    for i in range(num):
        pair=[]
        for slot,arm in enumerate(('base','tier')):
            name=arm+str(i)
            size=held((folder/(name+'.log')).read_text(),counts if slot else None)
            pair.append(size)
            data=list(csv.reader((folder/(name+'.csv')).read_text().splitlines()))
            if len(data)<10 or any(len(row)!=2 or any(not x.strip().isdecimal() for x in row) for row in data):
                raise ValueError('bad memory samples')
            peak=max(int(x) for x,y in data)
            if peak*200<(2*size-1)*1024:
                raise ValueError('reported VRAM smaller than requested allocations')
            peaks[slot].append(peak)
        # Each context total was printed to 0.01 GiB. Allow half a unit
        # on each side, including when the two values rounded oppositely.
        delta=pair[0]-pair[1]
        lo=(delta-1)*1024
        hi=(delta+1)*1024
        if not lo*MIB<=counts['net']*100<=hi*MIB:
            raise ValueError('context totals inconsistent with expert savings')
        bounds.append((lo,hi))
    saved=max(peaks[0])-max(peaks[1])
    lower=max(x for x,y in bounds)/100
    return dict(pairs=num,allocator_lower_mib=lower,allocator_upper_mib=min(y for x,y in bounds)/100,
                sampled_saved_mib=saved,above_target=min(lower,saved)>=TARGETS['matched_saving_mib'])


def reconcile(schedule):
    counts=ledger(LAYOUT.read_bytes())
    results={}
    for k in MACHINES:
        tag='4060-iowa' if schedule=='narrow' and k=='4060' else k
        path=source(LIVE/(tag+'-'+schedule+('-paired' if schedule=='joint' else '')),k,schedule)
        num=1 if k=='5060' and schedule=='thin' else 4
        results[k]=compare(path,counts,num)
    return dict(schedule=schedule,bytes=counts,devices=results)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('schedule',choices=['narrow','compact','thin','joint'])
    args=p.parse_args()
    data=reconcile(args.schedule)
    print(json.dumps(data,indent=2))
    if not all(x['above_target'] for x in data['devices'].values()):
        raise SystemExit(1)
