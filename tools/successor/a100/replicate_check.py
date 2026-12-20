"""Recheck a preselected four-block build on a second physical card."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import re
from check_pa import passed, checked, check_all, meters, need, prompt, rows, compare, TARGETS, sha

HERE=Path(__file__).resolve().parent

def check_pair(folder,card):
    cp=folder/'cpconfirm'
    for h,k in map(str.split,(HERE/'replica.sha').read_text().splitlines()):
        need(sha(cp/k)==h,k)
    path=folder/'paired/results'
    checked(path)
    need((path/'pins.sha').read_bytes()==(cp/'manifest').read_bytes(),'payload')
    need((path/'weights.log').read_bytes()==(cp/'base.sha').read_bytes()+(cp/'table.sha').read_bytes(),'weights')
    need((path/'choice.log').read_text()=='cp4\n','choice')
    need(re.fullmatch('[0-9a-f]{64}',(path/'gpu.log').read_text().strip()),'gpu')
    device=list(csv.reader((path/'device.csv').read_text().splitlines(),skipinitialspace=True))
    name='NVIDIA GeForce RTX '+card+' Ti'
    need(len(device)==2 and device[1][0]==name and 16000<=int(device[1][2].split()[0])<=16384,'physical GPU')
    log=(folder/'pairs.log').read_text().splitlines()
    need(log[-1]=='panel finished 0','incomplete run')
    expected=[]
    questions=[prompt((cp/'w65536.ids').read_bytes())]
    reference=rows(cp/'reference.jsonl',questions)
    data={'base':[],'cp4':[]}
    for i in range(4):
        for arm in (('base','cp4') if i%2==0 else ('cp4','base')):
            tag=('base' if arm=='base' else 'tier')+str(i)
            expected.append(f'{tag} {arm} ctx 65536 batch 64 w65536.ids')
            need(f'match {tag} reference' in log,tag)
            need(name+', queued 0' in (path/(tag+'.log')).read_text(),name)
            seq=rows(path/(tag+'.jsonl'),questions)
            need(compare(reference,seq) is None,'output '+tag)
            m=meters(path,tag,arm!='base',64,seq)
            if arm!='base':
                need(m['placement_bytes']==[12960399360,10738532352,4429856768,330880],'layout')
            data[arm].append(dict(prefill=65281/seq[0]['prefill_s'],decode=255/seq[0]['decode_s'],peak=m['peak_mib']))
    need([line.split(' ',1)[1] for line in log if ' ctx ' in line]==expected,'order or settings')
    phases=['prefill','decode']
    rates={a:{k:median(x[k] for x in d[1:]) for k in phases} for a,d in data.items()}
    ratio={k:median(data['cp4'][i][k]/data['base'][i][k] for i in (1,2,3)) for k in phases}
    peak={a:max(x['peak'] for x in d) for a,d in data.items()}
    saved=peak['base']-peak['cp4']
    passed=saved>=TARGETS['matched_saving_mib'] and all(ratio[k]>=TARGETS['min_'+k+'_ratio'] for k in phases)
    return dict(device=device[1],candidate='cp4',paired_exact=8,batch=64,measurements=data,rates=rates,
                ratio=ratio,saved_mib=saved,passes_64k=passed)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('card',choices=['5060','5070'])
    p.add_argument('study',type=Path)
    p.add_argument('vocab',type=Path)
    p.add_argument('--pairs-only',action='store_true')
    args=p.parse_args()
    result=check_pair(args.root,args.card)
    if not args.pairs_only:
        need((args.root/'capacity/results/device.csv').read_bytes()==(args.root/'paired/results/device.csv').read_bytes(),'device')
        result=check_all(args.root,args.study,args.vocab,result)
    print(json.dumps(result,indent=2,allow_nan=False))
    raise SystemExit(0 if passed(result) else 1)
