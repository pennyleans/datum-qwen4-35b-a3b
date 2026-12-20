"""Locate the first differing final-slot residual between prefill implementations."""
import argparse
import json
from pathlib import Path
import re

from grade import read_rows
from hardware import LIVE, source
from live_panel import verify_files, meters
from narrow import differences
from panel import capacity
from run import HERE,sha
from suite import digest


def stamps(lines,length=130817):
    out={}
    for line in lines:
        if not line.startswith('pass '):continue
        x=re.fullmatch(r'pass (\d+) (\d+) ([0-9a-f]{64})',line)
        if not x:raise ValueError('bad residual digest')
        last,count=map(int,x.groups()[:2])
        if not 1<=count<=256 or last!=len_prior(out)+count-1:
            raise ValueError('wrong prefill boundary')
        out[last]=x.group(3)
    if len_prior(out)!=length:raise ValueError('incomplete prefill')
    return out


def len_prior(rows):
    return next(reversed(rows))+1 if rows else 0


def compare(a,b):
    if not a or a.keys()!=b.keys():raise ValueError('different pass boundaries')
    changed=[k for k in a if a[k]!=b[k]]
    return dict(count=len(changed),first_end=changed[0] if changed else None,
                last_end=changed[-1] if changed else None)


def reread(work):
    folder=LIVE/'4060-repeat'
    d=source(folder,'4060','narrow')
    parent=source(LIVE/'4060-narrow','4060','narrow')
    if (d/'device.csv').read_bytes()!=(parent/'device.csv').read_bytes():
        raise ValueError('changed card')
    log=(folder/'run.log').read_text().splitlines()
    trial='big128 tier ctx 131072 batch 256 w131072.ids'
    if len(log)<3 or not log[0].endswith(' '+trial) or log[1]!='big128 exit 0' or log[-1]!='panel finished 0':
        raise ValueError('incomplete replay')
    task=capacity(work/'dev-2',131072)[1]
    rows=[read_rows((p/'big128.jsonl').read_bytes(),[task]) for p in
          (d,parent,LIVE/'4060/results')]
    if meters(d,'big128',True,256,rows[0])['graph_steps']!=255:
        raise ValueError('missing steps')
    return dict(vs_original=differences(rows[0],rows[1]),vs_reference=differences(rows[0],rows[2]))


def run(work,device):
    folder=LIVE/(device+'-pass')
    d=folder/'results'
    verify_files(d)
    parent=source(LIVE/(device+'-narrow'),device,'narrow')
    manifest=LIVE/'pass.manifest'
    pins={key:h for h,key in (s.split() for s in manifest.read_text().splitlines())}
    old={key:h for h,key in (s.split() for s in (LIVE/'combo.manifest').read_text().splitlines())}
    main={key:h for h,key in (s.split() for s in (parent/'pins.sha').read_text().splitlines())}
    expected=('fixed','split','again')
    log=(folder/'run.log').read_text().splitlines()
    order=[' '.join(s.split()[1:]) for s in log if re.match(r'^\d{4}-\d\d-\d\dT',s)]
    if order!=[k+' prefix '+('fixedptx' if k=='fixed' else 'ptx')+' 131072 256 w131072.ids' for k in expected] or log[-1:]!=['panel finished 0']:
        raise ValueError('incomplete diagnostic')
    if ((d/'pins.sha').read_bytes()!=manifest.read_bytes() or
        any((d/f).read_bytes()!=(parent/f).read_bytes() for f in ['device.csv','pins.log']) or
        (d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in pins] or
        pins['functions.sh']!=digest((HERE/'isolate.sh').read_bytes().split(b'./live_test ')[0]) or
        pins['run.sh']!=sha(HERE/'repeat.sh')):
        raise ValueError('diagnostic files changed')
    for key in ('ptx/df_fwd.ptx','ptx/df_fwd80.ptx'):
        if pins['fixed'+key]!=old[key] or pins[key]!=main[key]:
            raise ValueError('diagnostic kernel changed')
    for key in ('base.sha','table.sha','w131072.ids'):
        if pins[key]!=main[key]:raise ValueError('wrong model or prompt')
    task=capacity(work/'dev-2',131072)[1]
    ref=read_rows((LIVE/'4060/results/big128.jsonl').read_bytes(),[task])
    parent_rows=read_rows((parent/'big128.jsonl').read_bytes(),[task])
    traces={}
    rows={}
    for k in expected:
        actual=read_rows((d/(k+'.jsonl')).read_bytes(),[task])
        if meters(d,k,True,256,actual)['graph_steps']!=255:
            raise ValueError('incomplete generation')
        traces[k]=stamps((d/(k+'.log')).read_text().splitlines())
        rows[k]=dict(vs_reference=differences(actual,ref),vs_parent=differences(actual,parent_rows))
    return dict(passes=len(traces['fixed']),outputs=rows,
                fixed_vs_adaptive=compare(traces['fixed'],traces['split']),
                repeat=compare(traces['split'],traces['again']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('device',choices=('4060','5070','reread'))
    a=parser.parse_args()
    result=reread(a.work) if a.device=='reread' else run(a.work,a.device)
    print(json.dumps(result,indent=2,allow_nan=False))
