"""Byte-for-byte parity for two complete --trace --all-logits --tokens 1 A8 passes."""
import argparse,hashlib,json,struct
from pathlib import Path

E,F,Q,K,V=6656,19968,4096,256,202048
def dims():
    out={'raw_embedding':E,'embedding':E}
    for layer in range(52):
        items={'input_norm':E,'q_proj':Q,'k_proj':K,'v_proj':K,'gate_proj':Q,'q':Q,'attn':Q,'gated':Q,
               'o':E,'post_attn':E,'ffn_norm':E,'ffn_gate':F,'ffn_up':F,'swiglu':F,'down':E,'out':E}
        out.update({f'L{layer}.{k}':v for k,v in items.items()})
    return {**out,'norm':E,'raw_logits':V,'logits':V}

def sha(b):return hashlib.sha256(b).hexdigest()
def require(ok,why):
    if not ok:raise ValueError(why)
def bind(folder,ids):
    lines=folder.with_suffix('.log').read_text().splitlines()
    fields=lines[0].split()
    require('layers=52' in fields and 'math=a8' in fields,'expected 52 layers grouped A8')
    rows=[dict(item.split('=',1) for item in row.split()) for row in lines if row.startswith('input=')]
    require(len(rows)==1,'expected one request')
    r=rows[0]
    output=folder.with_suffix('.ids').read_text().split()
    require(len(output)==1 and 0<=int(output[0])<V,'expected a single valid token')
    require(r['generated']=='1' and int(r['input'])==len(ids),'wrong counts')
    require(r['prompt_sha']==sha(struct.pack('<%dI'%len(ids),*ids)),'wrong input')
    require(r['output_sha']==sha(struct.pack('<I',int(output[0]))),'wrong output')
    require(r['logits_sha']==sha((folder/'logits.bin').read_bytes()[-4*V:]),'wrong final logits')
    return int(output[0]),lines[0]

def check(a,b,ids):
    require(ids and all(0<=x<V for x in ids),'prompt IDs')
    out1,h1=bind(a,ids);out2,h2=bind(b,ids)
    require(h1!=h2,'same run settings')
    sizes=dims()
    require({p.name for p in a.glob('*.bin')}=={p.name for p in b.glob('*.bin')}==
            {name+'.bin' for name in sizes},'missing or unexpected tensors')
    n=0;d=hashlib.sha256()
    for name,count in sizes.items():
        x=(a/(name+'.bin')).read_bytes();y=(b/(name+'.bin')).read_bytes()
        require(len(x)==len(y)==len(ids)*count*4,name+' shape')
        if x!=y:
            i=next(i//4 for i,(j,k) in enumerate(zip(x,y)) if j!=k)
            raise ValueError(f'first difference {name} token {i//count}, column {i%count}: {x[4*i:4*i+4].hex()} vs {y[4*i:4*i+4].hex()}')
        n+=len(x);d.update(name.encode()+b'\0'+x)
    require(out1==out2,'different decision')
    return dict(devices=[h1,h2],prompt=ids,tensors=len(sizes),compared_bytes=n,logits=len(ids)*V,
                selected=out1,sha256=d.hexdigest(),logits_sha256=sha(x),exact=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('left',type=Path);p.add_argument('right',type=Path);p.add_argument('prompt',type=Path)
    z=p.parse_args()
    print(json.dumps(check(z.left,z.right,list(map(int,z.prompt.read_text().split()))),indent=2))
