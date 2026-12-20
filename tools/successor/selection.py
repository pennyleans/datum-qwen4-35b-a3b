"""Validate and summarize the small CUDA selection and dot experiments."""
import csv
import json
import math
from statistics import median

from hardware import LIVE
from run import HERE, sha

DATA=LIVE/'selection'
COUNTS=(4096,8192,16384,24576,32768)


def design(dot,modules):
    for pools in COUNTS:
        for batch in (1,64,128):
            if batch==1 and pools==(24576 if dot else 4096):continue
            for r in range(8):
                for m in (reversed(range(modules)) if r%2 else range(modules)):
                    if dot:yield (pools,pools,batch,r,m)
                    else:
                        for cells in (0,1):yield (pools,batch,m,r,cells)


def timing(path,modules,dot=False,*,joint=False):
    with path.open() as f:
        rows=csv.reader(f)
        header=','.join(next(rows))
        expected='grid,pools,batch,repeat,thin,us' if dot else 'pools,batch,module,repeat,with_cells,us'
        if joint:
            if not dot or modules!=2:raise ValueError('wrong joint setup')
            expected=expected.replace('thin','joint')
        if header!=expected:raise ValueError('bad trial header')
        result={}
        for trial,row in zip(design(dot,modules),rows,strict=True):
            if tuple(map(int,row[:-1]))!=trial:
                raise ValueError('unexpected timing order')
            us=float(row[-1])
            if not math.isfinite(us) or us<=0:raise ValueError('invalid duration')
            if dot:n,_,b,r,m=trial
            else:
                n,b,m,r,cell=trial
                if not cell:continue
            a=result.setdefault((n,b),[[0.0]*8 for _ in range(modules)])
            a[m][r]=us
    return [dict(pools=n,batch=b,median_us=list(map(median,x)),
                 paired_speedup=median(a/b for a,b in zip(x[0],x[-1],strict=True)))
            for (n,b),x in result.items()]


def manifest(file):
    rows=file.read_text().splitlines()
    pairs={k:h for h,k in (row.split() for row in rows)}
    if len(rows)!=len(pairs):raise ValueError('duplicate file in manifest')
    return pairs


def check_pins():
    old,new,thin=[manifest(LIVE/(s+'.manifest')) for s in ('narrow','compact','thin')]
    for a,b,changes in [(old,new,{'tier','ptx/df_fwd.ptx'}),(new,thin,{'tier'})]:
        if a.keys()!=b.keys() or {k for k in a if a[k]!=b[k]}!=changes:
            raise ValueError('unexpected change in kernels, inputs or controls')
    if manifest(DATA/'dotcheck.sha')['ptx/df_fwd.ptx']!=new['ptx/df_fwd.ptx']:
        raise ValueError('different dot test module')
    if manifest(DATA/'launch.sha')!=dict(dot2=thin['tier'],**{
            'thin.manifest':sha(LIVE/'thin.manifest'),'launch_panel.sh':sha(HERE/'launch_panel.sh'),
            'execute':sha(HERE/'physical.sh')}):
        raise ValueError('different follow-up build')


def evaluate_joint():
    d=LIVE/'joint'
    for_judge=manifest(d/'SHA256SUMS')
    if for_judge!={k:sha(d/k) for k in ['first.csv','first.log','modules.sha']}:
        raise ValueError('changed joint records')
    builds=manifest(d/'modules.sha')
    original=manifest(LIVE/'thin.manifest')
    if (builds['off/ptx/df_fwd.ptx']!=original['ptx/df_fwd.ptx'] or
        builds['joint-final/ptx/df_fwd80.ptx']!=original['ptx/df_fwd80.ptx'] or
        builds['joint-final/ptx/df_fwd.ptx']==original['ptx/df_fwd.ptx'] or
        builds['joint-final/tier']==original['tier']):
        raise ValueError('unexpected joint build')
    if (d/'first.log').read_text()!='matched 19001212 scores including 208227 independent CPU comparisons\n':
        raise ValueError('missing joint score checks')
    return timing(d/'first.csv',2,True,joint=True)


def evaluate():
    check_pins()
    report={}
    for name,mods in [('a',2),('b',3)]:
        if (DATA/(name+'.log')).read_text()!=f'verified {1523*mods} row selections, cells and output guards\n':
            raise ValueError('missing selection check')
        report[name]=timing(DATA/(name+'.csv'),mods)
    if (DATA/'dot.log').read_text()!='matched 76004848 scores including 832908 independent CPU comparisons\n':
        raise ValueError('missing dot check')
    report['dot']=timing(DATA/'dot.csv',2,True)
    return report


if __name__=='__main__':
    print(json.dumps(evaluate(),indent=2,allow_nan=False))
