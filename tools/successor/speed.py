"""Collect alternating 64K timings and two full-window capacity checks on one physical card."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
from compare import performance
from panel import capacity
from qualify import full_window
from run import TARGETS as T, sha, PINS
from grade import unique


def measure(device,command,question,task,window,path):
    # Record board-wide memory, including runtime and driver allocations. A sample
    # may miss a transient peak. Keep the complete trace for review.
    query=['nvidia-smi','-i',device,'--query-gpu=memory.used,memory.free',
           '--format=csv,noheader,nounits','-lms','50']
    with path.with_suffix('.csv').open('xb') as stats, path.with_suffix('.log').open('xb') as log:
        sampler=subprocess.Popen(query,stdout=stats)
        try:
            raw=subprocess.check_output(command,input=question,stderr=log)
            path.with_suffix('.jsonl').write_bytes(raw)
            if sampler.poll() is not None:
                raise RuntimeError("lost memory sampler")
        finally:
            sampler.terminate()
            sampler.wait(timeout=5)
    readings=[tuple(map(int,row)) for row in csv.reader(path.with_suffix('.csv').read_text().splitlines())]
    if len(readings)<10 or any(len(r)!=2 or min(r)<0 for r in readings):
        raise ValueError("missing telemetry")
    r=json.loads(raw,object_pairs_hook=unique)
    if r['row']!=0:
        raise ValueError("expected one row")
    rates=full_window(r,task,window//1024)
    return dict(**rates,peak_mib=max(r[0] for r in readings), free_mib=min(r[1] for r in readings),
                last=r['last'], output=sha(path.with_suffix('.jsonl')), trace=sha(path.with_suffix('.csv')))


def assess(data):
    ctx=T['matched_context']
    a,b=data['reference'],data['candidate']
    metrics=performance(a,b)
    roles=[a,b,*[data[str(w)] for w in T['capacity']]]
    if (a['model']!=T['weights'] or b['model']==a['model'] or a['ctx']!=ctx or
        len(a['trials'])<T['minimum_measured_pairs']+1 or
        not any(a['device'].endswith(name) for name in [T['primary'],*T['replicate']]) or
        abs(a['total_mib']-1024*T['memory_class_gib'])>512):
        raise ValueError("need matched GT1 and successor on a target 16 GiB card")
    for run,w in zip(roles,[ctx,ctx,*T['capacity']]):
        if (run['ctx']!=w or run['steps']!=T['steps'] or run['prompt_tokens']+run['steps']!=w
                or run['batch']<=0 or run['table']!=T['table'] or not run['trials']
                or any(run[k]!=a[k] for k in ('driver','host','device','total_mib','cache'))
                or (run is not a and any(run[k]!=b[k] for k in ('model','binary','ptx')))):
            raise ValueError("mismatched run")
        for t in run['trials']:
            if (not 0<t['peak_mib']<=run['total_mib'] or not 0<=t['free_mib']<=run['total_mib']-t['peak_mib']+2
                or t['prompt']!=run['prompt_tokens'] or t['steps']!=T['steps']
                or any(not math.isfinite(t[k]) or t[k]<=0 for k in ('prefill','decode'))):
                raise ValueError("invalid sample")
        if len({(r['picks'],r['last']) for r in run['trials']})!=1:
            raise ValueError("repeat mismatch")
    free=min(t['free_mib'] for t in data['98304']['trials'])
    checks={'saving':metrics['saved_mib']>=T['matched_saving_mib'],
            'headroom':free>=T['free_mib_at_98304'],
            'prefill':metrics['ratios']['prefill']>=T['min_prefill_ratio'],
            'decode':metrics['ratios']['decode']>=T['min_decode_ratio']}
    return dict(device=a['device'],matched=metrics,free_at_96k=free,checks=checks)


def run(a):
    import os
    if os.environ.get('CUDA_VISIBLE_DEVICES') or os.environ.get('DF_DEVICE'):
        raise ValueError("use one unmasked GPU")
    cmd=['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total','--format=csv,noheader,nounits']
    board=list(csv.reader(subprocess.check_output(cmd,text=True).splitlines(),skipinitialspace=True))
    if len(board)!=1:
        raise ValueError("single GPU required")
    uuid,name,driver,total=board[0]
    if not any(name.endswith(n) for n in [T['primary'],*T['replicate']]) or abs(int(total)-16384)>512:
        raise ValueError("unexpected board")
    for file in ('questions.ids','keys.json'):
        if sha(a.pack/file)!=PINS['dev-2/'+file]:
            raise ValueError("expected dev-2")
    a.out.mkdir()
    table=sha(a.table)
    sources=[[Path(x) for x in arm] for arm in (a.reference,a.candidate)]
    metadata=[dict(binary=sha(exe),ptx=sha(ptx),model=sha(model)) for exe,ptx,model in sources]
    if table!=T['table'] or metadata[0]['model']!=T['weights'] or metadata[1]['model']==T['weights']:
        raise ValueError("unexpected weights or selector")
    result={}
    def one(index,w,batch,key):
        q,task=capacity(a.pack,w)
        info=result.setdefault(key,dict(device=name,host=uuid,driver=driver,total_mib=int(total),
               batch=batch,ctx=w,cache=8,prompt=task['prompt'],prompt_tokens=task['n'],steps=T['steps'],
               table=table,trials=[],**metadata[index]))
        binary,ptx,model=sources[index]
        command=[binary.resolve(),ptx,'8',str(w),str(batch),'248046','248044','0',model,a.table]
        dest=a.out/(key+'-'+str(len(info['trials'])))
        info['trials'].append(measure(uuid,command,q,task,w,dest))
        (a.out/'records.json').write_text(json.dumps(result,indent=2)+'\n')
    for i in range(T['minimum_measured_pairs']+1):
        for index in (i%2,1-i%2):
            one(index,T['matched_context'],a.batch,['reference','candidate'][index])
    for w in T['capacity']:
        one(1,w,a.long_batch,str(w))
    return assess(result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('pack','out','table'):
        ap.add_argument(k,type=Path)
    for k in ('reference','candidate'):
        ap.add_argument('--'+k,nargs=3,required=True,metavar=('EXE','PTX','WEIGHTS'))
    ap.add_argument('--batch',type=int,default=64)
    ap.add_argument('--long-batch',type=int,default=64)
    report=run(ap.parse_args())
    print(json.dumps(report,indent=2))
    if not all(report['checks'].values()):
        raise SystemExit(1)
