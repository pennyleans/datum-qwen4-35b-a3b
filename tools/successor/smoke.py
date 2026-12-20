"""Verify isolation, rejection of malformed rows, INT8 and binary32 against the tiny GT model."""
import argparse
import json
from pathlib import Path
import subprocess
from suite import ROOT


def run(binary, target, kv, batch, budget, bad=False):
    toks = [list(range(1,74)), [5, 9, 3, 12], list(range(1,74))]
    data = "".join(f"{len(row)} {budget} "+' '.join(map(str,row))+'\n' for row in toks)
    command = [binary, target, str(kv), '128', str(batch), '248046','248044', str(int(not budget)),
               ROOT/'fixtures/tiny_gt.gguf', ROOT/'fixtures/tiny.gguf']
    p = subprocess.run(command, input='4 0 1 2\n' if bad else data,
                       text=True,capture_output=True,timeout=90)
    if bad:
        if p.returncode == 0 or 'short row' not in p.stderr:
            raise ValueError(p.stderr)
        return
    if p.returncode:
        raise RuntimeError(p.stderr)
    records = [json.loads(s) for s in p.stdout.splitlines()]
    keep = ['ids','last','loss_sum','hits','prompt','n','budget']
    result = [{k:r[k] for k in keep} for r in records]
    if len(result)!=3 or result[0]!=result[-1]:
        raise ValueError("reset failed")
    return result


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('binaries',type=Path)
    ap.add_argument('ptx8',type=Path)
    a=ap.parse_args()
    run(a.binaries/'cpu','2',0,1,0,bad=True)
    for kv,target in ((0,ROOT/'ptx/df_fwd.ptx'),(8,a.ptx8)):
        for budget in (0,-16):
            cpu=run(a.binaries/'cpu','2',kv,1,budget)
            for batch in (1,32,128):
                gpu=run(a.binaries/'gpu',target,kv,batch,budget)
                if cpu != gpu:
                    raise SystemExit(f"mismatch kv={kv}, budget={budget}, batch={batch}")
            print("tiny GT CPU == CUDA at batch 1, 32, 128",kv,budget,cpu[0]['last'][:12])
