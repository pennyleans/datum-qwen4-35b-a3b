"""Validate the recorded 16 GB panels, including the failed 5070 Ti control."""
import argparse
import csv
import json
from pathlib import Path

from grade import read_rows
from live_panel import (EXPECTED, ROWS, assess, check_pairs, meters, read_edit,
                        schedule, smoke_summary, tokenizer, verify_files, questions)
from panel import capacity
from qualify import development_keys, full_window
from run import HERE, PINS, TARGETS, sha
from suite import digest

LIVE=HERE/'receipts/live'
MACHINES=('4060','5060','5070')
GEN=(0,51,70,30)


def generation(work):
    path=work/'dev-2/questions.ids'
    if sha(path)!=PINS['dev-2/questions.ids']:
        raise ValueError('wrong development set')
    rows=path.read_bytes().splitlines()
    lines=[]
    for i in GEN:
        n,_,*ids=rows[i].split()
        lines.append(b' '.join([n,b'-513',*ids])+b'\n')
    return b''.join(lines)


def source(folder,device,version):
    d=folder/'results'
    verify_files(d)
    card=list(csv.reader((d/'device.csv').read_text().splitlines(),skipinitialspace=True))[1]
    if not card[0].endswith('RTX '+device+' Ti') or not 15872<=int(card[2].split()[0])<=16896:
        raise ValueError('wrong physical card')
    if schedule(d)!=version or (d/'pins.log').read_text().splitlines()!=['base.dpf: OK','table.dpf: OK']:
        raise ValueError('unrecognized runtime or weight pair')
    return d


def window(work,d,key,size,batch,reference):
    task=capacity(work/'dev-2',size)[1]
    rows=read_rows((d/(key+'.jsonl')).read_bytes(),[task])
    check_pairs(rows,read_rows(reference.read_bytes(),[task]))
    return dict(**full_window(rows[0],task,size//1024),batch=batch,**meters(d,key,True,batch,rows))


def compare_smoke(work,d,stages=('live','control'),*,observed_failure=False):
    keys=json.loads((work/'dev-2/keys.json').read_bytes())['tasks']
    base=read_rows((EXPECTED/'dev.jsonl').read_bytes(),keys)
    tasks=[keys[i] for i in ROWS]
    out={}
    for key in stages:
        rows=read_rows((d/(key+'.jsonl')).read_bytes(),tasks)
        different=[i for i,r in enumerate(rows) if r['last']!=base[ROWS[i]]['last']]
        tokens=[i for i,r in enumerate(rows) if r['ids']!=base[ROWS[i]]['ids']]
        if observed_failure and key=='control':
            if different!=list(range(len(ROWS))) or tokens:
                raise ValueError('first 5070 Ti control no longer accounts for the recorded failure')
        else:
            check_pairs(rows,[base[i] for i in ROWS])
        out[key]=dict(**meters(d,key,key=='live',128,rows),**smoke_summary(rows),
                      different_last=different,different_tokens=tokens)
    return out


def compare_step(work,d,reference):
    keys=json.loads((work/'dev-2/keys.json').read_bytes())['tasks']
    tasks=[dict(keys[i],budget=-513) for i in GEN]
    pins={k:v for v,k in (x.split() for x in (d/'pins.sha').read_text().splitlines())}
    if digest(generation(work))!=pins['generation.ids']:
        raise ValueError('changed decode probes')
    rows=[read_rows((d/(k+'.jsonl')).read_bytes(),tasks) for k in ('decA','decB')]
    check_pairs(*rows)
    summary={}
    for k,group in zip(('decA','decB'),rows):
        s=meters(d,k,k=='decB',64,group)
        summary[k]=dict(**s,decode=s['graph_steps']/sum(r['decode_s'] for r in group))
    summary['smoke']=compare_smoke(work,d,('live',))['live']
    for key,batch in [('mid',128),('fast',768)]:
        summary[key]=window(work,d,key,65536,batch,reference)
    return summary


def inspect(work,model,bank=LIVE):
    questions(work)
    parts=tokenizer(work/'tok',model)
    d0=source(bank/'4060','4060','serial')
    reference={65536:d0/'base0.jsonl',98304:d0/'big96.jsonl',131072:d0/'big128.jsonl'}
    result={}
    for i,name in enumerate(MACHINES):
        d=source(bank/('5070-retry' if i==2 else name),name,'serial' if not i else 'overlap')
        e=source(bank/'4060-pipe',name,'overlap') if not i else d
        data=dict(schedule=schedule(d),smoke=compare_smoke(work,d),
                  edit=read_edit(work,e,work/'tok',model,parts))
        for length in (98304,131072):
            data[str(length)]=window(work,d,'big'+str(length//1024),length,256,reference[length])
        g0=development_keys(work)['tasks']
        rows=read_rows((d/'loss.jsonl').read_bytes(),g0[:4])
        check_pairs(rows,read_rows((EXPECTED/'g0.jsonl').read_bytes(),g0)[:4])
        data['g0_predictions']=sum(r['n']-1 for r in rows)
        room=source(bank/(name+'-room'),name,'overlap')
        data['larger_batch']=window(work,room,'fast' if i==2 else 'batch768',65536,768,reference[65536])
        if i<2:
            a=assess(work,d)
            data['pairs']=dict(batch=a['paired_batch'],stats=a['stats'],checks=a['checks'])
            small=source(bank/(name+'-boost'),name,'overlap')
            data['alternate96']=window(work,small,'speed96',98304,(768,512)[i],reference[98304])
        else:
            first=source(bank/'5070-first',name,'overlap')
            data['first_attempt']=compare_smoke(work,first,observed_failure=True)
            data['smoke']['small']=compare_smoke(work,d,('small',))['small']
            if (d/'base0.jsonl').stat().st_size or 'cuMemAlloc (2)' not in (d/'base0.log').read_text():
                raise ValueError('missing failed control')
            data['pairs']=None
            data['cause']='64K control out of memory'
            data['batch64']=window(work,room,'tier0',65536,64,reference[65536])
            small=source(bank/'5070-slim',name,'overlap')
            data['alternate96']=window(work,small,'slim',98304,128,reference[98304])
        if not i:
            data['overlap_smoke']=compare_smoke(work,e,('live',))
            data['transfer_overlap']=window(work,e,'pipe0',65536,128,reference[65536])
            step=source(bank/'4060-step',name,'step')
            data['step']=compare_step(work,step,reference[65536])
        result[name]=data
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--generation',type=Path)
    a=parser.parse_args()
    if a.generation:
        with a.generation.open('xb') as out:
            out.write(generation(a.work))
    else:
        if not a.model:
            parser.error('pass --model or --generation')
        print(json.dumps(inspect(a.work,a.model),indent=2,allow_nan=False))
