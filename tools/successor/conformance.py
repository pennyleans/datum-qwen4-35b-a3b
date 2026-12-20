"""Replay real GT1 hidden states and compare the candidate's CPU, CUDA and tensor-core paths."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from responses import catalog, read, BOOK, gg, sha, TARGETS, decode, np


def stream(a,rows,source):
    table=np.fromfile(BOOK,np.int8).reshape(512,4)
    yield table.tobytes()
    with a.model.open('rb') as f:
        for _,row in rows:
            l,e=row['layer'],row['expert']
            typ=source[f'blk.{l}.ffn_gate_exps.weight']['type']
            dev=read(a.capture,row)
            if len(dev)<32:
                raise ValueError("fewer than 32 real tokens")
            dev=dev[dev['pos'].argsort()][:32]
            yield struct.pack('<iii',l,e,typ)
            yield dev['x'].tobytes()
            yield dev['mid'].tobytes()
            for k in ('gate','up'):
                t=source[f'blk.{l}.ffn_{k}_exps.weight']
                if t['type']!=typ:
                    raise ValueError("unmatched GT1 gate and up types")
                size=t['bytes']//256
                f.seek(t['offset']+e*size)
                yield f.read(size)
            for k in ('gate','up','down'):
                raw=(a.fit/f'L{l}-E{e}-{k}.vq').read_bytes()
                if len(raw)!=84*4096:
                    raise ValueError("unexpected projection size")
                decode(np.frombuffer(raw,np.uint8).reshape(-1,84),table)
                yield raw


def check(a):
    if sha(a.model)!=TARGETS['weights']:
        raise ValueError("wrong reference")
    rows=list(catalog(a.capture))
    _,ts,_=gg.read(a.model)
    source={t['name']:t for t in ts}
    raw=b''.join(stream(a,rows,source))
    data=subprocess.check_output([a.executable,a.ptx],input=raw)
    if len(data)!=len(rows)*32*2048*4:
        raise ValueError("incomplete replay")
    hashed=lambda b:hashlib.sha256(b).hexdigest()
    return dict(experts=len(rows),inputs_per_expert=32,gt1_swiglu=len(rows)*32*512,
                vq9_swiglu=len(rows)*32*512,vq9_down=len(rows)*32*2048,
                binary=sha(a.executable),ptx=sha(a.ptx),inputs=hashed(raw),outputs=hashed(data))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('model','capture','fit','executable','ptx'):
        ap.add_argument(k,type=Path)
    print(json.dumps(check(ap.parse_args()),indent=2))
