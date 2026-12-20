"""Compare diagnostic stage dumps with the independent NumPy model."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('oracle',type=Path);p.add_argument('trace',type=Path)
a=p.parse_args()
ref=np.load(a.oracle)
report={}
for f in sorted(a.trace.glob('*.bin')):
    if f.stem not in ref.files:
        if f.stem.startswith('L') and int(f.stem[1:].split('.')[0])>=4:continue
        raise ValueError('unknown trace field '+f.stem)
    want=ref[f.stem];got=np.fromfile(f,'<f4').reshape(want.shape)
    if not np.all(np.isfinite(got)):raise ValueError(f)
    x=want.astype('float64');y=got.astype('float64')
    report[f.stem]=dict(count=x.size,equal=bool(np.array_equal(x,y)),
                       max_abs=float(abs(x-y).max()),rmse=float(np.sqrt(np.mean((x-y)**2))),
                       cosine=float((x*y).sum()/(np.linalg.norm(x)*np.linalg.norm(y))) if x.any() and y.any() else None)
    if f.stem=='logits':
        report['argmax']={'reference':np.argmax(want,axis=-1).tolist(),'runtime':np.argmax(got,axis=-1).tolist()}
if not set(['embedding','L0.out','logits','argmax'])<=set(report):raise ValueError('incomplete trace')
print(json.dumps(report,indent=2,allow_nan=False))
