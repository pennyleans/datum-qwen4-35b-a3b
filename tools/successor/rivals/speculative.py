"""Separate server trial for DFlash-2. Require actual draft counters, no cache reuse."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess as sp
import time
import urllib.request
from physical import CLIENT,DEPTHS,SMI,THREADS,host_sample,settings,write

URL='http://127.0.0.1:18457'
OUT=Path('spec')


def command(arm,depth,prefix):
    keys=CLIENT[arm]
    return (['./llama-server','--host','127.0.0.1','--port','18457','-m',keys[0]]
            +(['--ple',keys[1]] if len(keys)>1 else [])
            +['-md','draft.gguf','--spec-type','draft-dflash2','--spec-draft-n-max','3',
              '--fit','off','--no-context-shift','--no-warmup','-ngl','99','-ncmoe',str(prefix),
              '-ot','per_layer_token_embd=CPU','-fa','on','-ctk','q8_0','-ctv','q8_0',
              '-c',str(depth + 256),'-np','1','-b','2048','-ub','512','-t',str(THREADS)])


def parse(events,n,k):
    result=[]
    first=None
    final=None
    for elapsed,data in events:
        if 'error' in data:raise ValueError('stream error '+str(data['error'])[:160])
        if final is not None:raise ValueError('data after stop')
        if data.get('tokens'):
            if first is None:first=elapsed
            result.extend(data['tokens'])
        if data.get('stop'):final=data
    if final is None or not result or (k<0 and first is None):raise ValueError('empty stream or missing final event')
    stats=final['timings']
    if (stats['cache_n'] or stats['prompt_n']!=n or final.get('truncated')
        or stats['predicted_n']!=len(result) or not 0<len(result)<=abs(k)
        or (k<0 and len(result)!=-k)):
        raise ValueError(f'incomplete row {len(result)} IDs, truncated={final.get("truncated")}, timings={stats}')
    if k<0 and not stats.get('draft_n',0):raise ValueError('no draft tokens')
    if not 0<=stats.get('draft_n_accepted',0)<=stats.get('draft_n',0):
        raise ValueError('invalid draft counts')
    return dict(ttft_s=first,ids=result,timings=stats)


def one(line):
    n,budget,*prompt=map(int,line.split())
    if len(prompt)!=n:raise ValueError('truncated prompt')
    payload=dict(prompt=prompt,n_predict=abs(budget),temperature=0,ignore_eos=budget<0,
                 cache_prompt=False,return_tokens=True,stream=budget<0,seed=1024)
    req=urllib.request.Request(URL+'/completion',data=json.dumps(payload).encode(),
                               headers={'Content-Type':'application/json'})
    events=[]
    start=time.monotonic()
    with urllib.request.urlopen(req,timeout=1250) as r:
        if budget>0:
            # Streamed incomplete UTF-8 sequences can omit IDs. Coding is untimed.
            raw=json.load(r)
            row=parse([(None,raw)],n,budget)
            return dict(n=n,budget=budget,prompt=hashlib.sha256(struct.pack(f'<{n}i',*prompt)).hexdigest(),**row)
        for line in r:
            if line.startswith(b'data:') and line[5:].strip()!=b'[DONE]':
                events.append((time.monotonic()-start,json.loads(line[5:])))
    return dict(n=n,budget=budget,prompt=hashlib.sha256(struct.pack(f'<{n}i',*prompt)).hexdigest(),
                **parse(events,n,budget))


def trial(arm,depth,labels,prefix,end):
    path=OUT/f'{arm}-{depth}'
    args=command(arm,depth,prefix)
    write(path.with_suffix('.json'),dict(arm=arm,depth=depth,args=args))
    with path.with_suffix('.log').open('xb') as log,path.with_suffix('.csv').open('xb') as csv:
        mon=sp.Popen(SMI,stdout=csv,stderr=log)
        server=None
        try:
            server=sp.Popen(args,env=settings(),stdout=log,stderr=log)
            for _ in range(300):
                if server.poll() is not None:raise ValueError('server exited')
                try:
                    with urllib.request.urlopen(URL+'/health',timeout=2) as r:
                        if json.load(r)['status']=='ok':break
                except OSError:pass
                time.sleep(1)
            else:raise ValueError('server not ready')
            for label in labels:
                if time.time()+30>=end:raise TimeoutError()
                raw=Path(label+'.ids').read_bytes().splitlines()
                # Exclude the first prompt in every file, as in ordinary trials.
                try:
                    rows=[one(line) for line in raw]
                except (OSError,ValueError,KeyError) as exc:
                    print('row failed',arm,label,str(exc)[:540],flush=True)
                    continue
                write(OUT/(arm+'-'+label+'.result'),dict(rows=rows,host=host_sample(server.pid)))
                print('draft complete',arm,label,flush=True)
        finally:
            for proc in (server,mon):
                if proc is not None:
                    proc.terminate()
                    try:proc.wait(10)
                    except sp.TimeoutExpired:proc.kill();proc.wait()


def main(end):
    OUT.mkdir()
    for depth in DEPTHS:
        for arm in ('fit','stock'):
            if time.time()+60>=end:return
            # Leave extra device space for the draft when experts are already offloaded.
            fit=Path('outputs')/f'fit-{arm}-{depth}.json'
            if not fit.exists():continue
            count=json.loads(fit.read_bytes())['cpu_moe']
            count=min(40,count+3) if count else 0
            labels=(['coding'] if depth==4096 else [])+[f'p{depth}-{i}' for i in range(3)]
            try:trial(arm,depth,labels,count,end)
            except (OSError,ValueError,KeyError) as e:print('draft failed',arm,depth,str(e)[:300],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('end',type=int)
    main(p.parse_args().end)
