"""Fixed public BF16 sample, independent experts and layers for fit and measurement."""
import json
import sys
import urllib.request
from pathlib import Path
from suite import digest

REV = 'c93e56b88723044caa5fb44d752795e41f7a0cc8'
URL = f'https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REV}/'


def fetch(out, samples=((12,17),(18,53),(24,91),(30,127))):
    out.mkdir(exist_ok=True)
    def get(file, start, size):
        p = out/f'{file}-{start}-{size}'
        if not p.exists():
            hdr = {'Range':f'bytes={start}-{start+size-1}'}
            with urllib.request.urlopen(urllib.request.Request(URL+file,headers=hdr), timeout=45) as r:
                if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{start+size-1}/'):
                    raise ValueError("unexpected upstream range")
                p.write_bytes(r.read(size+1))
        data = p.read_bytes()
        if len(data)!=size:
            raise ValueError("short sample")
        return data
    with urllib.request.urlopen(URL+'model.safetensors.index.json', timeout=20) as response:
        index = json.load(response)['weight_map']
    rows = []
    for layer, expert in samples:
        for proj,shape in [('gate_up_proj',[256,1024,2048]),('down_proj',[256,2048,512])]:
            key=f'model.language_model.layers.{layer}.mlp.experts.{proj}'
            file=index[key]
            n=int.from_bytes(get(file,0,8),'little')
            if n>16<<20:
                raise ValueError("unexpected header")
            t=json.loads(get(file,8,n))[key]
            width=shape[1]*shape[2]*2
            start,end=t['data_offsets']
            if t['dtype']!='BF16' or t['shape']!=shape or end-start!=shape[0]*width:
                raise ValueError("shape or type")
            data=get(file,8+n+start+width*expert,width)
            fn=f'{layer}-{expert}-{proj}.bf16'
            (out/fn).write_bytes(data)
            rows.append(dict(layer=layer,expert=expert,name=fn,shape=shape[1:],sha256=digest(data)))
            print(fn,digest(data)[:10],flush=True)
    (out/'sample.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__ == '__main__':
    fetch(Path(sys.argv[1]))
