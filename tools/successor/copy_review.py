"""Review the 4060 Ti prefill copy grid screen separately from the four earlier pairs."""
import csv
from datetime import datetime
import json
from statistics import median

from grade import read_rows
from hardware import LIVE, source
from live_panel import check_pairs, meters, repeated, verify_files
from narrow import trial_order
from qualify import full_window
from run import HERE, sha
from selection import manifest

SCAN = (('c12', 12), ('c4', 4), ('c32', 32), ('c8', 8), ('c20', 20), ('again', 12))
PAIRED = LIVE / '4060-joint-paired'
COPIES = LIVE / '4060-copies'
# Freeze the local receipts, including the index files that list all the individual measurements.
PINS = {
    'copies.manifest': '6f5d0fa185b17096de9bade6dd8832704741b8462b6ac13b83b8be85f5603bb3',
    'joint.manifest': 'ccd25a4708c4044736d0aa9f03cd5d329b0340f80e8f1456a4be795ae97dc4e8',
    '4060-copies/results/SHA256SUMS': '4605b4fc7072257b479de876e605e296004a19a9e03c8b103eb7c20969314dd8',
    '4060-joint-paired/results/SHA256SUMS': 'e49ff8a797273cf6a5584b4d4d7a8ed3af7f58da68e394b543dd4d4a44e867ac',
}


def order(log):
    times, observed, plan = [], [], []
    for name, blocks in SCAN:
        plan += [f'{name} cp{blocks} ctx 65536 batch 128 w65536.ids',
                 f'{name} exit 0', f'match {name} reference']
    for line in log.splitlines():
        if ' ctx ' in line:
            stamp, trial = line.split(' ', 1)
            times.append(datetime.strptime(stamp, '%Y-%m-%dT%H:%M:%SZ'))
            observed.append(trial)
        elif not line.startswith(('card memory:', 'launches per step ')):
            observed.append(line)
    if observed != plan + ['panel finished 0', 'finished 0'] or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('unexpected copy order, clock or outcome')


def pins():
    for path, expected in PINS.items():
        if sha(LIVE / path) != expected:
            raise ValueError('changed receipt index ' + path)
    paired = source(PAIRED, '4060', 'joint')
    scan = COPIES / 'results'
    verify_files(scan)
    trial_order((PAIRED / 'run.log').read_text(), 0)
    order((COPIES / 'run.log').read_text())
    reference = source(LIVE / '4060', '4060', 'serial') / 'base0.jsonl'
    joint = manifest(paired / 'pins.sha')
    new = manifest(scan / 'pins.sha')
    if ((scan / 'pins.sha').read_bytes() != (LIVE / 'copies.manifest').read_bytes()
            or new['cp12'] != joint['tier'] or new['reference.jsonl'] != sha(reference)
            or new['execute'] != sha(HERE / 'physical.sh') or new['follow'] != sha(HERE / 'copy_panel.sh')
            or any(new[k] != joint[k] for k in ('w65536.ids', 'ptx/df_fwd.ptx', 'ptx/df_fwd80.ptx'))):
        raise ValueError('changed control, runner, PTX, reference or input')
    for folder, files in ((paired, joint), (scan, new)):
        if ((folder / 'paired.log').read_text().strip() != '128' or
                (folder / 'manifest.log').read_text().splitlines() != [k + ': OK' for k in files]):
            raise ValueError('batch or manifest check differs')
    device = (scan / 'device.csv').read_bytes()
    if (device != (paired / 'device.csv').read_bytes() or
            {p.stem for p in scan.glob('*.jsonl')} != {name for name, _ in SCAN}):
        raise ValueError('device metadata or trial set differs')
    return paired, scan, reference, new


def measure(raw, task, reference):
    rows = read_rows(raw, [task])
    check_pairs(rows, reference)
    r = rows[0]
    return dict(prefill_s=r['prefill_s'], decode_s=r['decode_s'],
                **full_window(r, task, 64), last=r['last'])


def pct(value, baseline):
    return 100 * (value / baseline - 1)


def compare(samples, paired):
    if [(r['name'], r['blocks']) for r in samples] != list(SCAN):
        raise ValueError('incomplete copy scan')
    controls = samples[0], samples[-1]
    middle = {key: median(r[key] for r in controls) for key in ('prefill', 'decode')}
    drift = {key: pct(controls[1][key], controls[0][key]) for key in ('prefill', 'decode', 'prefill_s', 'decode_s')}
    base = paired['median']['base']
    rows = [dict(r, prefill_pct_vs_cp12=pct(r['prefill'], middle['prefill']),
                 decode_pct_vs_cp12=pct(r['decode'], middle['decode']),
                 prefill_pct_vs_prior_base=pct(r['prefill'], base['prefill']),
                 decode_pct_vs_prior_base=pct(r['decode'], base['decode'])) for r in samples]
    best = max(rows[1:-1], key=lambda r: r['prefill'])
    return dict(cp12_midpoint=middle, cp12_end_vs_start_pct=drift, trials=rows,
                fastest_alternative=best['name'],
                faster_than_both_cp12=all(best['prefill'] > c['prefill'] for c in controls),
                seconds_to_prior_base=best['prefill_s'] - best['prompt'] / base['prefill'])


def inspect():
    paired, scan, reference, new = pins()
    task = dict(n=65281, budget=-256, prompt=json.loads(reference.read_bytes())['prompt'])
    ref = read_rows(reference.read_bytes(), [task])

    def trial(folder, name):
        raw = (folder / (name + '.jsonl')).read_bytes()
        result = measure(raw, task, ref)
        return dict(name=name, **result, **meters(folder, name, not name.startswith('base'), 128, ref))

    pairs = [[trial(paired, arm + str(i)) for arm in ('base', 'tier')] for i in range(4)]
    stats = repeated(pairs)  # Pair zero is a warmup. Keep the paired ratios distinct from median rates.
    if stats != json.loads((PAIRED / 'report.json').read_bytes())['stats']:
        raise ValueError('paired report differs from raw timings')
    samples = [dict(blocks=b, **trial(scan, name)) for name, b in SCAN]
    if any(r['placement_bytes'] != pairs[0][1]['placement_bytes'] for r in samples + [p[1] for p in pairs]):
        raise ValueError('expert placement differs')
    device = list(csv.reader((scan / 'device.csv').read_text().splitlines(), skipinitialspace=True))[1]
    return dict(screen_only=True, device=device, ctx=65536, batch=128, kv=8,
                prompt_tokens=task['n'], forced_outputs=256, timed_decode_steps=255,
                evidence=dict(reference_sha256=new['reference.jsonl'], prompt_sha256=task['prompt'],
                              last_logits_sha256=samples[0]['last'], output_ids_sha256=samples[0]['picks'],
                              exact_matches=len(samples) + sum(map(len, pairs)), manifests=PINS),
                earlier_pairs=dict(warmup=0, measured=[1, 2, 3], stats=stats,
                                   latency_s={r['name']: dict(prefill=r['prefill_s'], decode=r['decode_s'])
                                              for pair in pairs for r in pair}),
                scan=compare(samples, stats),
                limitations=['One unpaired trial per alternative in fixed order.',
                             'The scan does not include a fresh weight checksum or a hardware UUID.',
                             'Earlier control medians are contextual. The screen cannot establish parity.'])


if __name__ == '__main__':
    print(json.dumps(inspect(), indent=2, allow_nan=False))
