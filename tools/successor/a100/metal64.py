"""A separate 64K replay check. Does not fill or replace the original 128K slot."""
import argparse
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from metal_review import compare, metadata, ordin, read_rows, HERE, TARGETS, sha
from rivals_inputs import answer
from replay import need, run

def check(evidence,root):
    tag='p65536-0'
    mac=evidence/'metal'
    key,pieces=metadata(root/'frozen/local-keys.json',root/'vocab')
    expected=key['tasks'][tag+'.ids']
    need(len(expected)==2 and expected[0]['group']=='warmup' and
         (expected[1]['n'],expected[1]['budget'])==(65281,-256),tag)
    need((mac/'weights').read_text().splitlines()==[TARGETS['weights'],TARGETS['table']],'weights')
    need(sha(mac/'long.sh')=='c8e2868775737008c8b052894035a1f9fc1efa195492f33ba12ffb0ab3c94f35','Metal command')
    need((mac/'start.log').read_text().endswith('complete\n'),'incomplete Metal result')
    need(set(line.split()[1] for line in (mac/'result.sha').read_text().splitlines())==
         {'output.jsonl','device.log','weights','p65536-0.ids','long.sh'},'missing result digest')
    need(sha(root/'mac128/pins')=='a493ada6e76d93a9f668478c5213237776717728c1f3d3ba4d6aa126c51bdc94','Metal sources')
    records=read_rows((mac/'output.jsonl').read_bytes(),expected)
    names=['4060','5060','5070']
    c=run(evidence)['checks'][tag]
    need(not c['differences'] and {'depth/base','depth/tier','M4',*names}<=set(c['participants']),'missing check')
    for name in names:
        directory=root/'fetch'/(name+'x')
        need((directory/'MANIFEST').read_bytes()==(HERE/'rivals/ordinary.sha').read_bytes(),'CUDA payload')
        need('RTX '+name+' Ti,' in (directory/'outputs/device.csv').read_text(),'GPU mismatch')
        _,stats=ordin(directory,name,'datum',65536,tag,key,pieces)
        need(stats['batch']==256,'GeForce prefill batch')
        path=directory/'outputs'/f'datum-{tag}.jsonl'
        need(sha(path)==sha(evidence/'geforce'/name/path.name),'archived answer')
        for x,y in zip(read_rows(path.read_bytes(),expected),records,strict=True):
            compare(x,y,name)
    for arm in ('base','tier'):
        receipt=json.loads((evidence/'depth'/f'{arm}-{tag}.json').read_bytes())
        need(receipt['command'][2:5]==['8','65536','256'],'A100 settings')
    row=records[1]
    return dict(participants=c['participants'],positions=65536,inputs=65281,choices=256,compared_decode_vectors=0,
                kv=8,batch=256,prompt=row['prompt'],last=row['last'],mac_prefill=65281/row['prefill_s'],
                mac_decode=255/row['decode_s'],exercise=answer(expected[1],row['ids'],pieces))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('evidence',type=Path)
    parser.add_argument('archived',type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.evidence,args.archived),indent=2,allow_nan=False))
