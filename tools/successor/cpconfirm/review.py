"""Offline checks and predeclared selection for the 4060 Ti at a filled 64K."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

CARD = 'NVIDIA GeForce RTX 4060 Ti'
ORDER = [('c' + str(n), 'cp' + str(n)) for n in (12, 4, 1, 6, 2, 5, 3)] + [('again', 'cp12')]
PLACEMENT = 'GT1 placement original=12960399360 physical=10738532352 pinned=4429856768 metadata=330880'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def device(mode):
    # Never write or echo the raw UUID, including on malformed responses.
    rows = list(csv.reader(Path('results/device.csv').read_text().splitlines(), skipinitialspace=True))
    require(len(rows) == 2 and rows[1][0] == CARD and rows[1][2] == '16380 MiB', 'need one 16 GB 4060 Ti')
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'],
                                  stderr=subprocess.DEVNULL).strip().lower()
    require(re.fullmatch(rb'gpu-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', raw), 'missing GPU UUID')
    gpu = sha256(raw).hexdigest()
    if mode == 'paired':
        require(gpu == Path('../screen/results/gpu.log').read_text().strip(), 'different GPU')
        first = Path('../screen/results/device.csv').read_text().splitlines()[1]
        require(first.rsplit(',', 1)[0] == ', '.join(rows[1][:3]), 'changed device or driver')
    print(gpu)


def trial(folder, key, binary, ref):
    record = json.loads((folder / (key + '.jsonl')).read_bytes())
    times = [record.pop(name) for name in ('prefill_s', 'decode_s')]
    require(all(math.isfinite(t) and t > 0 for t in times), key + ' timing')
    require(record == ref, key + ' output mismatch')
    log = (folder / (key + '.log')).read_text()
    require('255 of 255 steps ran as one recorded graph' in log and CARD + ', queued 0' in log
            and 'prefill: 65281 positions, up to 128 in a pass' in log, key + ' graph/batch')
    require((PLACEMENT in log) if binary != 'base' else ('GT1 placement' not in log), key + ' placement')
    memory = list(csv.reader((folder / (key + '.csv')).read_text().splitlines()))
    require(len(memory) >= 10 and all(len(r) == 2 and all(x.strip().isdigit() for x in r) for r in memory),
            key + ' memory trace')
    return dict(name=key, binary=binary, prefill_s=times[0], decode_s=times[1],
                prefill=65281 / times[0], decode=255 / times[1],
                peak_mib=max(int(r[0]) for r in memory), free_mib=min(int(r[1]) for r in memory))


def paired_order(candidate):
    order = []
    for i in range(4):
        pair = [('base' + str(i), 'base'), ('tier' + str(i), candidate)]
        order.extend(pair[::-1] if i % 2 else pair)
    return order


def review(mode, candidate=''):
    root = Path(mode)
    folder = root / 'results'
    ref = json.loads(Path('reference.jsonl').read_bytes())
    ref.pop('prefill_s')
    ref.pop('decode_s')
    require(ref['n'] == 65281 and ref['budget'] == -256 and len(ref['ids']) == 256, 'reference depth')
    require((folder / 'pins.sha').read_bytes() == Path('manifest').read_bytes(), 'different payload')
    weights = Path('base.sha').read_bytes() + Path('table.sha').read_bytes()
    require((folder / 'weights.log').read_bytes() == weights, 'changed model or table')
    require((folder / 'choice.log').read_text().strip() == candidate, 'different candidate')
    gpu = (folder / 'gpu.log').read_text().strip()
    require(re.fullmatch('[0-9a-f]{64}', gpu), 'missing GPU hash')
    if mode == 'paired':
        require(gpu == Path('screen/results/gpu.log').read_text().strip(), 'different GPU')
    order = ORDER if mode == 'screen' else paired_order(candidate)
    log = (root / 'run.log').read_text().splitlines()
    require(log[-1] == 'panel finished 0' and [s.split(' ', 1)[1] for s in log if ' ctx ' in s] ==
            [f'{key} {arm} ctx 65536 batch 128 w65536.ids' for key, arm in order], 'wrong order or incomplete')
    rows = [trial(folder, key, arm, ref) for key, arm in order]
    report = dict(mode=mode, gpu_sha256=gpu, exact_matches=len(rows), kv=8, batch=128, ctx=65536,
                  prompt_tokens=65281, generated_tokens=256, decode_steps=255,
                  prompt_sha256=ref['prompt'], last_logits_sha256=ref['last'], trials=rows)
    if mode == 'screen':
        # Break an exact tie by smaller grid. A single trial only selects a candidate.
        best = min(rows[1:-1], key=lambda r: (r['prefill_s'], r['binary']))
        a, b = rows[0]['prefill'], rows[-1]['prefill']
        report.update(selected=best['binary'], cp12_drift_pct=100 * (b / a - 1),
                      selected_vs_cp12_pct=[100 * (best['prefill'] / x - 1) for x in (a, b)],
                      faster_than_both_controls=best['prefill'] > max(a, b))
    else:
        by_name = {r['name']: r for r in rows}
        pairs = [[by_name[arm + str(i)] for arm in ('base', 'tier')] for i in range(4)]
        ratios = [{k: b[k] / a[k] for k in ('prefill', 'decode')} for a, b in pairs[1:]]
        report.update(selected=candidate, warmup_pair=0, measured_pairs=[1, 2, 3], paired_ratios=ratios,
                      median_paired_ratio={k: median(r[k] for r in ratios) for k in ('prefill', 'decode')},
                      median_rates={arm: {k: median(pair[i][k] for pair in pairs[1:]) for k in ('prefill', 'decode')}
                                    for i, arm in enumerate(('base', candidate))},
                      peak_mib={arm: max(pair[i]['peak_mib'] for pair in pairs)
                                for i, arm in enumerate(('base', candidate))})
    return report


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'device':
        device(sys.argv[2])
    else:
        if action in ('select', 'paired'):
            screen = review('screen')
            require(screen == json.loads(Path('screen/report.json').read_bytes()), 'changed screen')
            require(sys.argv[2] == screen['selected'], 'use the selected candidate')
        if action in ('screen', 'paired'):
            print(json.dumps(review(*sys.argv[1:]), indent=2, allow_nan=False))
        else:
            require(action == 'select', 'unknown action')
