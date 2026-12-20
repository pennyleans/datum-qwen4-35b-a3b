"""Run pinned questions without keys. Keep one batch per arm and receipts for replay."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
TARGETS = json.loads((HERE/'targets.json').read_text())
PINS = {x.split()[1]:x.split()[0] for x in (HERE/'PINS').read_text().splitlines()}
INPUTS = {'confirm':'confirm-2/questions.ids','dev':'dev-2/questions.ids','held':'held/loss.ids','g0':'loss.ids',
          'december':'december/questions.ids','read':'read/questions.ids'}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify_run(folder, split):
    receipt=json.loads((folder/'run.json').read_text())
    for name in (split,'held' if split=='confirm' else 'g0'):
        info=receipt['batches'][name]
        path=folder/(name+'.jsonl')
        if (info['questions']!=PINS[INPUTS[name]] or info['output']!=sha(path)
                or info['ctx']!=(2048 if name in ('held','g0') else 131072)):
            raise ValueError("wrong input, output or context")
    return receipt


# The copy-grid candidates differ in the host launch dimensions, with shared joint PTX.
COPY_GRIDS = {f'cp{i}': 'cpconfirm.manifest' for i in range(1, 7)}
COPY_MANIFEST_SHA256 = '4d5ea2c547504865927cad5d622c40ba972a4fe4d57c56b7f88b0fbf3150c312'

PLACEMENTS={'serial':'serial.manifest','overlap':'overlap/manifest','step':'step.manifest',
            'resolve':'isolate.manifest','fused':'fused.manifest','groups':'groups.manifest',
            'direct':'direct.manifest','hit':'hit.manifest','combo':'combo.manifest',
            'narrow':'narrow.manifest','compact':'compact.manifest','thin':'thin.manifest','joint':'joint.manifest',
            **COPY_GRIDS}


def check_placement(base,trial,placement):
    if placement not in PLACEMENTS:
        raise ValueError("unknown expert schedule")
    manifest=HERE/'receipts/live'/PLACEMENTS[placement]
    data=manifest.read_bytes()
    candidate='tier'
    if placement in COPY_GRIDS:
        if hashlib.sha256(data).hexdigest()!=COPY_MANIFEST_SHA256:
            raise ValueError("changed copy-grid manifest")
        candidate=placement
        for row,label in ((base,'control'),(trial,placement)):
            if (row.get('placement',label)!=label or type(row.get('kv')) is not int or
                    type(row.get('batch')) is not int or not 1<=row['batch']<=8192):
                raise ValueError("invalid copy-grid settings")
    files={k:v for v,k in (s.split() for s in data.decode().splitlines())}
    for row,exe,ptx in ((base,'base','ptx8'),(trial,candidate,'ptx')):
        required=dict(binary=files[exe],ptx=files[ptx+'/df_fwd.ptx'],
                      ptx80=files[ptx+'/df_fwd80.ptx'],backend='cuda',kv=8,
                      table=TARGETS['table'],model=TARGETS['weights'])
        if any(row.get(k)!=v for k,v in required.items()):
            raise ValueError("incorrect placement control or CUDA artifact")
    if type(base.get('batch')) is not int or base['batch']<1 or trial.get('batch')!=base['batch']:
        raise ValueError("unmatched batch")


def paired(reference,candidate,replay,split,placement=None):
    base,trial=[verify_run(f,split) for f in (reference,candidate)]
    if base['model']!=TARGETS['weights'] or base['table']!=TARGETS['table']:
        raise ValueError("incorrect GT1 reference")
    if placement is not None:
        check_placement(base,trial,placement)
    elif trial['model']==base['model'] or trial['table']!=base['table'] or base['kv']!=trial['kv']:
        raise ValueError("expected new weights, same selector and same cache")
    if replay:
        check=verify_run(replay,split)
        if any(check[k]!=trial[k] for k in ('model','table','kv')) or check['backend']==trial['backend']:
            raise ValueError("need independent backend for candidate replay")
        if check['binary']==trial['binary']:
            raise ValueError("replay binary must be independent")
    return base,trial


def main(a):
    if a.batch<1 or a.batch>8192:
        raise ValueError("batch size")
    receipt=dict(model=sha(a.model), table=sha(a.table), binary=sha(a.binary), backend=a.backend,
                 kv=a.kv, batch=a.batch, batches={})
    if a.backend=='cuda':
        target=Path(a.target)
        receipt['ptx']=sha(target)
        mma=target.with_name(target.stem+'80'+target.suffix)
        if mma.is_file():
            receipt['ptx80']=sha(mma)
    if receipt['table']!=TARGETS['table']:
        raise ValueError("wrong selector")
    a.out.mkdir()
    names={'dev':['dev','g0'], 'confirm':['confirm','held']}.get(a.split,[a.split])
    for name in names:
        path=a.root/INPUTS[name]
        if sha(path)!=PINS[INPUTS[name]]:
            raise ValueError(f"changed {name} questions")
        loss=name in ('g0','held')
        ctx=2048 if loss else 131072
        result=a.out/(name+'.jsonl')
        cmd=[a.binary.resolve(),a.target,str(a.kv),str(ctx),str(a.batch),'248046','248044',
             str(int(loss)),a.model,a.table]
        with path.open('rb') as q,result.open('xb') as out,(a.out/(name+'.log')).open('xb') as log:
            subprocess.run(cmd,stdin=q,stdout=out,stderr=log,check=True)
        if len(result.read_bytes().splitlines())!=len(path.read_bytes().splitlines()):
            raise ValueError("incomplete run")
        receipt['batches'][name]=dict(ctx=ctx,questions=PINS[INPUTS[name]],output=sha(result))
    (a.out/'run.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','out','binary','model','table'):
        p.add_argument(key,type=Path)
    p.add_argument('backend',choices=['cpu','cuda','metal'])
    p.add_argument('target',help='CPU threads, CUDA PTX or Metal library')
    p.add_argument('split',choices=['dev','confirm','december','read'])
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--kv',type=int,choices=[0,8],default=8)
    main(p.parse_args())
