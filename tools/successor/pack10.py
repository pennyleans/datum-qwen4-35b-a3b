"""CPU screening only. Compare at 92 bytes per block, starting from upstream BF16.
The four-value table is shared by all projections. No runtime or weight file changes.
Related work: QuIP# (Tseng et al., 2024), https://arxiv.org/abs/2402.04396.
Here we fit four-dimensional integer centers and use Datum's existing 64-value transform.
"""
from pathlib import Path
import json
import sys
import numpy as np
from suite import digest, ROOT
sys.path.insert(0,str(ROOT/'tools'))
from quant_gt import rot, fit_scale


def pack(codes):
    # Two little-endian planes: low bytes first, then four high pairs per byte.
    if not np.issubdtype(codes.dtype, np.integer) or codes.shape[-1]!=64 or np.any((codes<0)|(codes>=1024)):
        raise ValueError("bad code")
    q=codes.reshape(-1,16,4).astype(np.uint16)
    hi=((q>>8) << np.arange(0,8,2)).sum(2,keepdims=True)
    return np.concatenate([(q&255).reshape(-1,64),hi.reshape(-1,16)],axis=1).astype(np.uint8).reshape(-1,80)


def unpack(blob):
    if blob.dtype!=np.uint8 or blob.ndim!=2 or blob.shape[1]!=80:
        raise ValueError("bad payload")
    q=np.concatenate([blob[:,:64].reshape(-1,16,4),blob[:,64:].reshape(-1,16,1)],axis=2).astype(np.uint16)
    return (q[:,:,:4] | (((q[:,:,4:] >> np.arange(0,8,2)) & 3)<<8)).reshape(-1,64)


def vector_pack(codes, bits):
    if bits==10:
        return pack(codes)
    if (bits not in (8,9) or not np.issubdtype(codes.dtype, np.integer) or codes.shape[-1]!=64
            or np.any((codes<0)|(codes>=(1<<bits)))):
        raise ValueError("invalid vector index")
    lo=codes.astype(np.uint8)
    if bits==8:
        return lo
    return np.concatenate([lo,np.packbits((codes>>8).astype(np.uint8),axis=-1,bitorder='little')],axis=-1)


def vector_unpack(blob,bits):
    if bits==10:
        return unpack(blob)
    if bits not in (8,9) or blob.dtype!=np.uint8 or blob.ndim!=2 or blob.shape[-1]!=bits*8:
        raise ValueError("invalid payload")
    if bits==8:
        return blob.astype(np.uint16)
    high=np.unpackbits(blob[:,64:],axis=-1,bitorder='little').astype(np.uint16)
    return (high<<8)|blob[:,:64]


def nearest(x, centers):
    # Work in bounded slabs. Resolve equal distances by lower index.
    data=x.reshape(-1,4)
    norm=(centers*centers).sum(1)
    out=np.empty(len(data),np.int32)
    for start in range(0,len(data),2048):
        part=data[start:start+2048]
        out[start:start+len(part)]=(norm - (part*2) @ centers.T).argmin(1)
    return out.reshape(x.shape[0],-1)


def normalize(x):
    return np.maximum(np.sqrt((x*x).mean(-1,keepdims=True)),1e-12)


def train(x,steps=12,levels=1024):
    samples=(x/normalize(x)).reshape(-1,4)
    rng=np.random.default_rng(412)
    centers=samples[rng.choice(len(samples),levels,replace=False)].copy()
    centers[0]=0
    for _ in range(steps):
        ids=nearest(samples,centers).ravel()
        weights=np.bincount(ids,minlength=levels)
        for k in range(4):
            sums=np.bincount(ids,weights=samples[:,k],minlength=levels)
            np.divide(sums,weights,out=centers[:,k],where=weights>0)
        centers[0]=0
    return np.clip(np.rint(centers*32),-127,127).astype(np.int8)


def scales(s):
    s=s.reshape(-1,8)
    d=(s.max(-1,keepdims=True)*1.05/127).astype(np.float16)
    ls=np.clip(np.rint(s/np.maximum(d.astype(np.float32),1e-14)),0,127).astype(np.int8)
    return d,ls,(d.astype(np.float32)*ls).reshape(-1,1)


def trial(x, table, fields=False):
    # Six starting scales and three rounds for the scalar comparisons, as in quant_gt.
    if type(table) is int:
        _,_,s=scales(fit_scale(x,table))
        return s*np.clip(np.rint(x/np.maximum(s,1e-12)),-table,table)
    book=table.astype(np.float32)
    rms=normalize(x)/32
    best=np.full((len(x),1),np.inf)
    chosen=rms.copy()
    for start in (.85,1.,1.15):
        s=rms*start
        for _ in range(3):
            q=book[nearest(x/np.maximum(s,1e-12),book)].reshape(-1,32)
            s=np.maximum(0,(x*q).sum(1,keepdims=True))/np.maximum((q*q).sum(1,keepdims=True),1)
        e=((x-s*q)**2).sum(1,keepdims=True)
        chosen=np.where(e<best,s,chosen)
        best=np.minimum(best,e)
    d,ls,s=scales(chosen)
    codes=nearest(x/np.maximum(s,1e-12),book).reshape(-1,64)
    bits=(len(book)-1).bit_length()
    blob=vector_pack(codes,bits)
    if not np.array_equal(vector_unpack(blob,bits),codes) or blob.nbytes+d.nbytes+ls.nbytes+2*len(d)!=(12+bits*8)*len(d):
        raise RuntimeError("packing")
    if fields:
        return d,ls,codes
    return book[vector_unpack(blob,bits)].reshape(-1,32)*s


def samples(src):
    for row in json.loads((src/'sample.json').read_text()):
        raw=(src/row['name']).read_bytes()
        if digest(raw)!=row['sha256']:
            raise ValueError("sample bytes changed")
        x=(np.frombuffer(raw,'<u2').astype(np.uint32)<<16).view(np.float32).reshape(row['shape'])
        parts=('gate','up') if x.shape[1]==2048 else ('down',)
        for label,piece in zip(parts,np.split(x,len(parts))):
            # Uniformly spaced full blocks. No common weights across train and test.
            blocks=piece.reshape(-1,256)[::16]
            yield row['layer'],label,rot(blocks).reshape(-1,32)


def run(src,dest):
    data=list(samples(src))
    train_set=np.concatenate([x for l,_,x in data if l in (12,18)])
    book=train(train_set)
    dest.mkdir(exist_ok=False)
    (dest/'codes.i8').write_bytes(book.tobytes())
    results=[]
    for l,proj,x in data:
        if l not in (24,30):
            continue
        scores={}
        for name,t in [('three',1),('five',2),('nine',4),('table',book)]:
            y=trial(x,t)
            scores[name]=float(((y-x)**2).sum(dtype=np.float64)/(x*x).sum(dtype=np.float64))
        results.append(dict(layer=l,projection=proj,weights=x.size,relative_squared_error=scores))
        print(l,proj,scores,flush=True)
    (dest/'scores.json').write_text(json.dumps(dict(fit_weights=train_set.size,book=digest(book.tobytes()),
                    source=json.loads((src/'sample.json').read_text()),rows=results),indent=2)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
