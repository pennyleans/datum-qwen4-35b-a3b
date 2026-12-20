"""Unattended one-card development trial. Only the local judge sees the keys."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import os
import subprocess as sp
import time

OUT=Path('outputs')
ARMS=('datum','fit','stock')
DEPTHS=(4096,65536,131072)
THREADS=10
CLIENT={'fit':['fit.gguf'],'stock':['ud-00001-of-00002.gguf','q8.gguf_file']}
SMI=['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits','-lms','50']


def schedule():
    # Compare the reference on its own. Rotate primary machines through
    # every order position, keeping each timed prompt together.
    for arm in (*ARMS,'gt1'):
        yield arm,4096,'coding'
    for i in range(3):
        for pos,depth in enumerate(DEPTHS):
            label=f'p{depth}-{i}'
            shift=(i+pos)%3
            order=ARMS[shift:]+ARMS[:shift]
            for arm in order:yield arm,depth,label
            if depth!=131072 or i==0:yield 'gt1',depth,label


def command(arm,depth,card):
    if arm in CLIENT:
        return ['./stock-probe','cuda','8',str(depth),'2048','248046','248044','0',*CLIENT[arm]]
    if arm not in ('gt1','datum'):raise ValueError('unknown arm')
    base=arm=='gt1'
    batch=(128 if card=='4060' else 64) if base else 256
    return ['./base' if base else './tier',('ptx8' if base else 'ptx')+'/df_fwd.ptx',
            '8',str(depth),str(batch),'248046','248044','0','base.dpf','table.dpf']


def write(path,data):
    with path.open('x') as f:print(json.dumps(data,sort_keys=True,allow_nan=False),file=f)


def host_sample(pid):
    try:
        lines=Path('/proc',str(pid),'status').read_text().splitlines()
    except (OSError,UnicodeError):return {}
    return {k:int(v.split()[0]) for row in lines if row.startswith(('VmRSS:','VmHWM:','VmLck:','VmPin:'))
            for k,v in [row.split(':',1)]}


def monitor(proc,seconds):
    start=time.monotonic()
    peaks={}
    while proc.poll() is None:
        for k,v in host_sample(proc.pid).items():peaks[k]=max(peaks.get(k,0),v)
        if time.monotonic()-start>=seconds:
            proc.terminate()
            try:proc.wait(5)
            except sp.TimeoutExpired:proc.kill();proc.wait()
            return 124,peaks
        time.sleep(.1)
    return proc.returncode,peaks


def run(arm,depth,label,card,env,limit):
    dest=OUT/(arm+'-'+label)
    args=command(arm,depth,card)
    question=Path(label+'.ids').read_bytes()
    meta=dict(command=args,arm=arm,depth=depth,card=card,label=label,
              inputs=hashlib.sha256(question).hexdigest(),start=datetime.now(timezone.utc).isoformat(),
              cpu_moe=env.get('STOCK_CPU_MOE'),threads=THREADS)
    start=time.monotonic()
    with dest.with_suffix('.csv').open('xb') as counters,dest.with_suffix('.log').open('xb') as log,\
         dest.with_suffix('.jsonl').open('xb') as result,Path(label+'.ids').open('rb') as data:
        mon=sp.Popen(SMI,stdout=counters,stderr=log)
        try:
            with sp.Popen(args,stdin=data,stdout=result,stderr=log,env=env) as proc:
                status,peaks=monitor(proc,limit)
        finally:
            mon.terminate();mon.wait(10)
    meta.update(elapsed_s=time.monotonic()-start,host_kib=peaks,status=status)
    if status==0 and len(dest.with_suffix('.jsonl').read_bytes().splitlines())!=len(question.splitlines()):
        meta['status']=125
    write(dest.with_suffix('.json'),meta)
    print(dest,meta['status'],round(meta['elapsed_s'],2),flush=True)
    return meta['status']


def calibrate(arm,depth,card,env):
    p=OUT/f'fit-{arm}-{depth}'
    with p.with_suffix('.log').open('xb') as log:
        cal=sp.run(command(arm,depth,card),stdin=sp.DEVNULL,stdout=sp.PIPE,stderr=log,
                   env=dict(env,STOCK_FIT_MIB='320'),timeout=150)
    if cal.returncode:
        print('calibration failed',p,cal.returncode,flush=True)
        return None
    params=json.loads(cal.stdout)
    if (params['ctx']!=depth or type(params['cpu_moe']) is not int or not 0<=params['cpu_moe']<=40
        or params['margin_mib']!=320):raise ValueError('invalid calibration')
    write(p.with_suffix('.json'),params)
    return str(params['cpu_moe'])


def settings():
    return dict(os.environ,LD_LIBRARY_PATH=str(Path.cwd())+':'+os.environ.get('LD_LIBRARY_PATH',''),
                OMP_NUM_THREADS=str(THREADS),OMP_WAIT_POLICY='PASSIVE',STOCK_THREADS=str(THREADS),
                STOCK_UBATCH='512')


def main(card,end):
    OUT.mkdir()
    env=settings()
    device=sp.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free',
                            '--format=csv']).decode()
    if len(device.splitlines())!=2 or 'RTX '+card+' Ti,' not in device:
        raise ValueError('wrong device')
    (OUT/'device.csv').write_text(device)
    (OUT/'cpu.log').write_text(sp.check_output(['lscpu']).decode())
    fit={}
    failed=set()
    for arm,depth,label in schedule():
        if time.time()+100>=end:
            print('reservation limit',flush=True)
            return 2
        key=arm,depth
        if key in failed:
            print('skipping failed setup',arm,label,flush=True)
            continue
        opts=env.copy()
        if arm in CLIENT:
            if key not in fit:fit[key]=calibrate(arm,depth,card,env)
            if fit[key] is None:
                failed.add(key)
                continue
            opts['STOCK_CPU_MOE']=fit[key]
        if run(arm,depth,label,card,opts,min(1550,end-time.time())):failed.add(key)
    print('ordinary complete',sorted(failed),flush=True)
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('card',choices=('4060','5060','5070'))
    p.add_argument('end',type=int)
    a=p.parse_args()
    raise SystemExit(main(a.card,a.end))
