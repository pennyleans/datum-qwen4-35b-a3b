"""Compare Metal with the same pinned CUDA warmup and 128K input across the three cards."""
import argparse
from pathlib import Path
import json
from grade import read_rows
from rivals_review import bytes_from_ids, metadata, ordin
from rivals_inputs import answer
from run import HERE, TARGETS, sha
from suite import digest

LABEL = 'p131072-0'


def compare(reference, observed, device):
    for k in ['n','budget','prompt']:
        if observed[k]!=reference[k]:
            raise ValueError(f"{device}: mismatched {k}")
    if len(observed['ids'])!=len(reference['ids']):
        raise ValueError(f"{device}: answer length")
    different = next(((i,x,y) for i,(x,y) in enumerate(zip(reference['ids'],observed['ids'])) if x!=y), None)
    if different:
        i,x,y=different
        raise ValueError(f"{device}: first different choice {i+1}, expected {x}, got {y}")
    if observed['last']!=reference['last']:
        raise ValueError(f"{device}: final prompt scores differ despite identical choices")


def check(root, mac, cards):
    key,pieces=metadata(root/'frozen/local-keys.json',root/'vocab')
    rows=key['tasks'][LABEL+'.ids']
    if len(rows)!=2 or rows[0]['group']!='warmup' or (rows[1]['n'],rows[1]['budget'])!=(130817,-256):
        raise ValueError('wrong prompt or forced budget')
    if (mac/'weights').read_text().splitlines()!=[TARGETS['weights'],TARGETS['table']]:
        raise ValueError('weight pair')
    if (mac/'pins').read_bytes() != (root/'mac128/pins').read_bytes():
        raise ValueError('source or measurement changed')
    for line in (mac/'result.sha').read_text().splitlines():
        pin,name=line.split()
        if name not in ('weights','device.log','pins','output.jsonl') or sha(mac/name)!=pin:
            raise ValueError('incomplete Mac receipt')
    if {s.split()[1] for s in (mac/'result.sha').read_text().splitlines()}!={'weights','device.log','pins','output.jsonl'}:
        raise ValueError('missing pins')
    if 'device Apple M4' not in (mac/'device.log').read_text() or not (mac/'start.log').read_text().endswith('complete\n'):
        raise ValueError('unfinished or wrong Mac')
    observed=read_rows((mac/'output.jsonl').read_bytes(),rows)
    if not cards or len(set(cards))!=len(cards):
        raise ValueError('require distinct cards')
    for card in cards:
        base=root/'fetch'/(card+'x')
        if (base/'MANIFEST').read_bytes()!=(HERE/'rivals/ordinary.sha').read_bytes():
            raise ValueError('different CUDA pack')
        if 'RTX '+card+' Ti,' not in (base/'outputs/device.csv').read_text():
            raise ValueError('wrong GPU')
        _,stats=ordin(base,card,'datum',131072,LABEL,key,pieces)
        if stats['batch']!=256:
            raise ValueError('different CUDA batch')
        reference=read_rows((base/'outputs'/('datum-'+LABEL+'.jsonl')).read_bytes(),rows)
        for a,b in zip(reference,observed,strict=True):
            compare(a,b,card+' row '+str(a['row']))
    x=observed[-1]
    return dict(matched_cuda=cards,metal='Apple M4',input=x['n'],choices=len(x['ids']),
                filled=x['n']+len(x['ids'])-1, answer_sha256=digest(bytes_from_ids(x['ids'])),
                prompt_sha256=x['prompt'], last_prompt_scores_sha256=x['last'],
                decode_score_vectors_checked=0, cache=8, batch=256,
                prefill_tok_s=x['n']/x['prefill_s'], decode_tok_s=255/x['decode_s'],
                task=answer(rows[1],x['ids'],pieces))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('mac',type=Path)
    p.add_argument('cards',nargs='+',choices=('4060','5060','5070'))
    a=p.parse_args()
    print(json.dumps(check(a.root,a.mac,a.cards),indent=2,allow_nan=False))
