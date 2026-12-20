"""Check the single-build sparse score run independently of timed pairs."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from grade import read_rows
from hardware import LIVE,source,window,compare_smoke
from live_panel import EXPECTED,edits,questions,meters,check_pairs,read_edit
from narrow import sequence
from qualify import development_keys
from run import HERE,sha
from selection import manifest,evaluate_joint
from suite import digest

KEYS={'live':'control','loss':'loss','big96':'big96','big128':'big128',
      'edit2':'edit2','single':'base0'}


def plan():
    runs=list(sequence(2))
    for trial in [runs[0],*runs[2:6],'single tier ctx 65536 batch 64 w65536.ids']:
        name=trial.split()[0]
        yield trial
        yield f'{name} exit 0'
        yield f'match {name} {KEYS[name]}'
    yield 'panel finished 0'


def order(log):
    times=[]
    events=[]
    for line in log.splitlines():
        if ' ctx ' in line:
            stamp,trial=line.split(' ',1)
            times.append(datetime.strptime(stamp,'%Y-%m-%dT%H:%M:%SZ'))
            events.append(trial)
        elif ' exit ' in line or line.startswith(('match ','finished ','panel finished ')):
            events.append(line)
    if events!=list(plan()) or any(a>=b for a,b in zip(times,times[1:])):
        raise ValueError('unexpected single-build schedule')


def pins():
    evaluate_joint()
    parent=manifest(LIVE/'thin.manifest')
    new=manifest(LIVE/'joint.manifest')
    builds=manifest(LIVE/'joint/modules.sha')
    if parent.keys()!=new.keys() or {k for k in new if new[k]!=parent[k]}!={'tier','ptx/df_fwd.ptx'}:
        raise ValueError('input or control changed')
    if (new['tier']!=builds['joint-final/tier'] or
        new['ptx/df_fwd.ptx']!=builds['joint-final/ptx/df_fwd.ptx'] or
        manifest(LIVE/'joint/joint.sha')!={
            'joint_panel.sh':sha(HERE/'joint_panel.sh'),'execute':sha(HERE/'physical.sh'),
            'joint-host':new['tier'],'joint-module':new['ptx/df_fwd.ptx'],
            'joint.manifest':sha(LIVE/'joint.manifest')}):
        raise ValueError('different synthetic and physical builds')
    return new


def inspect(work,model,*,pieces=None):
    frozen=pins()
    root=LIVE/'5070-joint'
    d=source(root,'5070','joint')
    parent=source(LIVE/'5070-compact','5070','compact')
    order((root/'run.log').read_text())
    if (any((parent/key).read_bytes()!=(d/key).read_bytes() for key in ('device.csv','pins.log','paired.log'))
        or (d/'manifest.log').read_text().splitlines()!=[k+': OK' for k in frozen]
        or {k.stem for k in d.glob('*.jsonl')}!=set(KEYS)
        or any(frozen[k]!=digest(b) for k,b in {**questions(work),**edits(work)}.items())):
        raise ValueError('different trial machine, files or prompts')
    def answers(f):
        data=list(map(json.loads,f.read_text().splitlines()))
        for row in data:
            del row['prefill_s'],row['decode_s']
        return data
    for key,ref in KEYS.items():
        if answers(d/(key+'.jsonl'))!=answers(parent/(ref+'.jsonl')):
            raise ValueError('changed '+key)
    rows=development_keys(work)['tasks'][:4]
    loss=read_rows((d/'loss.jsonl').read_bytes(),rows)
    check_pairs(loss,read_rows((EXPECTED/'g0.jsonl').read_bytes(),development_keys(work)['tasks'])[:4])
    ref=source(LIVE/'4060','4060','serial')
    full={}
    for n,name,reference,batch in [(96,'big96','big96',256),(128,'big128','big128',256),(64,'single','base0',64)]:
        full[str(n)]=window(work,d,name,n*1024,batch,ref/(reference+'.jsonl'))
    return dict(screen_only=True,paired_speed=None,full=full,
                smoke=compare_smoke(work,d,stages=('live',)),loss=meters(d,'loss',True,128,loss),
                edit=read_edit(work,d,work/'tok',model,pieces))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('model',type=Path)
    args=parser.parse_args()
    print(json.dumps(inspect(args.work,args.model),indent=2,allow_nan=False))
