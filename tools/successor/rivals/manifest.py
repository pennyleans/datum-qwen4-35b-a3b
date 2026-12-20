"""Assemble the public download map, content hashes and exact byte counts."""
import json
from pathlib import Path
from urllib.parse import quote
import argparse

T=Path(__file__).resolve().parent
NAMES={'Fit.gguf':'fit.gguf','K_M.gguf':'draft.gguf',
       '00001-of-00002.gguf':'ud.gguf','Q8_0.gguf_file':'q8.gguf_file'}


def build(dest,base,table):
    sources=json.loads((T/'sources.json').read_bytes())
    targets=json.loads((T.parent/'targets.json').read_bytes())
    pins={}
    sizes={}
    for repo,data in sources.items():
        for filename,p in data['files'].items():
            name,=[v for k,v in NAMES.items() if filename.endswith(k)]
            link='https://huggingface.co/'+repo+'/resolve/'+data['sha']+'/'+quote(filename)
            (dest/(name+'.cfg')).write_text('url = "'+link+'"\n')
            sizes[name]=p['size']
            pins[name]=p['sha256']
    for k,f,target in [('base.dpf',base,'weights'),('table.dpf',table,'table')]:
        pins[k]=targets[target]
        sizes[k]=f.stat().st_size
    if len(pins)!=6:raise ValueError('missing model')
    (dest/'WEIGHTS').write_text(''.join(f'{v}  {k}\n' for k,v in pins.items()))
    (dest/'SIZES').write_text(''.join(f'{k} {v}\n' for k,v in sizes.items()))
    print('model bytes',sum(sizes.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['dest','base','table']:p.add_argument(k,type=Path)
    args=p.parse_args()
    build(args.dest,args.base,args.table)
