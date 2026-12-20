"""Untimed companion for DFlash-2. Allow the model to emit its own stop tokens."""
from pathlib import Path
import json
import time
import sys

from speculative import DEPTHS, trial


def prompts(depth, i):
    key = f'p{depth}-{i}'
    rows = Path(key+'.ids').read_bytes().splitlines()
    warm, task = rows
    n, budget, ids = task.split(maxsplit=2)
    if int(n) != depth-255 or budget != b'-256' or len(ids.split()) != int(n):
        raise ValueError('wrong test')
    label = 'natural-'+key
    with Path(label+'.ids').open('xb') as f:
        f.write(warm+b'\n'+n+b' 256 '+ids+b'\n')
    return label


def main(end):
    Path('spec').mkdir()
    for depth in DEPTHS:
        labels = [prompts(depth, i) for i in range(3)]
        for arm in ('fit', 'stock'):
            if time.time()+60>=end:
                raise TimeoutError()
            cal = json.loads((Path('outputs')/f'fit-{arm}-{depth}.json').read_bytes())
            count = cal['cpu_moe']
            try:
                trial(arm, depth, labels, min(40,count+3) if count else 0, end)
            except (OSError, KeyError, ValueError) as exc:
                print('natural failed', arm, depth, str(exc)[:300], flush=True)


if __name__=='__main__':
    main(int(sys.argv[1]))
