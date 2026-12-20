"""Check the independent Pennsylvania comparison and all three long edits."""
import argparse, json, sys, os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cpconfirm.review import review
from live_panel import meters, questions, edits, check_pairs, EXPECTED
from grade import read_rows, check, STOPS
from run import TARGETS, sha
from replay import rows, prompt, need, compare

def checked(folder):
    files={}
    for h,k in map(str.split,(folder/'SHA256SUMS').read_text().splitlines()):
        need(k not in files and not Path(k).is_absolute() and '..' not in Path(k).parts,k)
        files[k]=h
        need(sha(folder/k)==h,k)
    if folder.name=='results':
        expected={x.name for x in folder.iterdir() if x.suffix in ('.log','.csv','.jsonl')}
    else:
        expected={'run.log','report.json'} | {'results/'+x.name for x in (folder/'results').iterdir()}
    need(files and files.keys()==expected and any(x.endswith('.jsonl') for x in files),'incomplete digest list')

def passed(result):
    return result['passes_64k'] and ('capacity' not in result or
            result['passes_capacity'] and result['correct_edits']==3)

def postcheck(pa):
    expected=[TARGETS['weights'],'base.dpf',TARGETS['table'],'table.dpf']
    need((pa/'observed.sha').read_text().split()==expected,'staged model mismatch')
    need((pa/'after.log').read_text().splitlines()[-1]=='matches','rehash incomplete')

def bench(pa):
    root=pa/'cpconfirm'
    need(sha(root/'manifest')=='4d5ea2c547504865927cad5d622c40ba972a4fe4d57c56b7f88b0fbf3150c312','manifest')
    cwd=os.getcwd()
    try:
        os.chdir(root)
        screen=review('screen')
        pairs=review('paired',screen['selected'])
        for result in (screen,pairs):
            p=Path(result['mode'])
            need(json.loads((p/'report.json').read_bytes())==result,p)
            checked(p)
    finally:
        os.chdir(cwd)
    candidate=pairs['selected']
    peaks=pairs['peak_mib']
    ratios=pairs['median_paired_ratio']
    saved=peaks['base']-peaks[candidate]
    return dict(candidate=candidate,screen_exact=screen['exact_matches'],paired_exact=pairs['exact_matches'],
                rates=pairs['median_rates'],ratio=ratios,saved_mib=saved,
                passes_64k=(saved>=TARGETS['matched_saving_mib'] and ratios['prefill']>=TARGETS['min_prefill_ratio']
                             and ratios['decode']>=TARGETS['min_decode_ratio']))

def check_all(pa,study,vocab,result=None):
    if result is None:
        result=bench(pa)
    postcheck(pa)
    grid=result['candidate']
    hashes={k:h for h,k in map(str.split,(pa/'cpconfirm/manifest').read_text().splitlines())}
    files={**questions(study),**edits(study)}
    tasks=json.loads((study/'dev-2/keys.json').read_bytes())['tasks']
    refs=read_rows((EXPECTED/'dev.jsonl').read_bytes(),tasks)
    need(sha(vocab)=='ecc0ae626753c79b42ee83eea7731c48086864dac9e4d2085ce4ab466f817783','vocabulary')
    table=list(map(bytes.fromhex,vocab.read_text().splitlines()))
    capacities={}
    for tag in ('big96','big128','edit0','edit1','edit2'):
        folder=pa/('edits' if (pa/'edits').is_dir() and tag in ('edit1','edit2') else 'capacity')/'results'
        need((folder/'candidate.log').read_text().split()==[grid,hashes[grid],'tier'],'different host')
        checked(folder)
        path=folder/(tag+'.jsonl')
        if tag.startswith('edit'):
            rotation=int(tag[-1])
            index=76+5*rotation
            task=tasks[index]
            need((task['group'],task['rotation'],task['n'])==('edit-128K',rotation,126976),tag)
            seq=read_rows(path.read_bytes(),[task])
            check_pairs(seq,[refs[index]])
            text=b''.join(table[i] for i in seq[0]['ids'] if i not in STOPS).decode(errors='replace')
            details=dict(correct=check(task,text)['correct'],text=text)
        else:
            window=int(tag[3:])*1024
            inputs=[prompt(files[f'w{window}.ids'])]
            seq=rows(path,inputs)
            ref=HERE.parent/'receipts/live/4060-joint-paired/results'/path.name
            need(compare(rows(ref,inputs),seq) is None,tag)
            need(seq[0]['n']==window-255 and seq[0]['budget']==-256,tag)
            details=dict(filled=window)
        t=seq[0]
        capacities[tag]=dict(prompt=t['n'],choices=len(t['ids']),prompt_sha256=t['prompt'],last=t['last'],
            prefill=t['n']/t['prefill_s'],decode=(len(t['ids'])-1)/t['decode_s'],
            **details,**meters(folder,tag,True,256,seq))
    return dict(**result,capacity=capacities,
                passes_capacity=capacities['big96']['free_mib']>=TARGETS['free_mib_at_98304'],
                correct_edits=sum(v.get('correct',False) for v in capacities.values()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pa',type=Path)
    p.add_argument('study',type=Path)
    p.add_argument('vocab',type=Path)
    p.add_argument('--pairs-only',action='store_true')
    a=p.parse_args()
    data=bench(a.pa.resolve()) if a.pairs_only else check_all(a.pa.resolve(),a.study,a.vocab)
    print(json.dumps(data,indent=2,allow_nan=False))
    raise SystemExit(0 if passed(data) else 1)
