"""Review offline DFlash-2 results beside ordinary trials from the same card."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

from grade import STOPS
from rivals.physical import CLIENT, DEPTHS
from rivals_inputs import answer
from rivals_review import bytes_from_ids, metadata, ordin, read_data
from suite import digest

# The standalone collector imports physical.py from its own directory.
sys.path.insert(0, str(Path(__file__).resolve().parent/'rivals'))
try:
    from speculative import command
finally:
    sys.path.pop(0)

INVALID = (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, AttributeError)
RATES = ('prefill', 'decode', 'ttft_s')


def positive(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
        raise ValueError('invalid timing or rate')
    return x


def settings(root, arm, depth):
    cal = read_data(root/'outputs'/f'fit-{arm}-{depth}.json')
    count = cal['cpu_moe']
    if (type(count) is not int or not 0 <= count <= 40 or
            cal['ctx'] != depth or cal['margin_mib'] != 320):
        raise ValueError('invalid ordinary calibration')
    prefix = min(40, count+3) if count else 0
    meta = read_data(root/'spec'/f'{arm}-{depth}.json')
    if (meta['arm'] != arm or meta['depth'] != depth or
            meta['args'] != command(arm, depth, prefix)):
        raise ValueError('wrong DFlash-2 setup')
    return dict(cpu_moe=prefix, ordinary_cpu_moe=count, same_offload=prefix == count,
                kv='q8_0', ple='CPU', draft_max=3, allocated=depth+256)


def memory(file):
    with file.open() as f:
        samples = [(int(used), int(free)) for used, free in csv.reader(f)]
    if len(samples) < 10 or any(u <= 0 or f < 0 for u, f in samples):
        raise ValueError('incomplete VRAM samples')
    return dict(peak_mib=max(u for u, f in samples), free_mib=min(f for u, f in samples),
                samples=len(samples))


def row(task, raw, vocab):
    if (type(raw['n']) is not int or type(raw['budget']) is not int or
            any(raw[k] != task[k] for k in ('n', 'budget', 'prompt'))):
        raise ValueError('misaligned prompt')
    n, budget, ids, t = task['n'], task['budget'], raw['ids'], raw['timings']
    if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < len(vocab) for i in ids):
        raise ValueError('invalid answer IDs')
    if (len(ids) > abs(budget) or (budget < 0 and len(ids) != -budget) or
            (budget > 0 and (STOPS.intersection(ids[:-1]) or
                             (len(ids) < budget and ids[-1] not in STOPS)))):
        raise ValueError('truncated or continued generation')
    for field, expected in [('cache_n', 0), ('prompt_n', n), ('predicted_n', len(ids))]:
        if type(t[field]) is not int or t[field] != expected:
            raise ValueError('cached or inconsistent '+field)
    proposed, accepted = t.get('draft_n', 0), t.get('draft_n_accepted', 0)
    if (type(proposed) is not int or type(accepted) is not int or
            ('draft_n' in t) != ('draft_n_accepted' in t) or not 0 <= accepted <= proposed):
        raise ValueError('invalid draft counts')
    if budget < 0 and accepted >= len(ids):
        raise ValueError('more accepted draft tokens than decode steps')
    if budget < 0 and not proposed:
        raise ValueError('no draft tokens on fixed-length run')
    return dict(cache_n=t['cache_n'], prompt_n=n, predicted_n=len(ids),
                draft_n=proposed, draft_n_accepted=accepted,
                ttft_s=positive(raw['ttft_s']) if budget<0 else None, prefill=positive(n*1000/positive(t['prompt_ms'])),
                decode=positive((len(ids)-1)*1000/positive(t['predicted_ms'])) if len(ids)>1 else None)


def drafts(rows):
    proposed = sum(x['draft_n'] for x in rows)
    accepted = sum(x['draft_n_accepted'] for x in rows)
    return dict(draft_n=proposed, draft_n_accepted=accepted,
                acceptance=accepted/proposed if proposed else None)


def result(file, tasks, vocab, depth, coding):
    obj = read_data(file)
    raw = obj['rows']
    if len(raw) != (13 if coding else 2) or tasks[0]['group'] != 'warmup':
        raise ValueError('incomplete trial')
    # Validate warmups as well, but exclude them from every measured total.
    measurements = [row(t, r, vocab) for t, r in zip(tasks, raw, strict=True)][1:]
    scores = [answer(t, r['ids'], vocab) for t, r in zip(tasks[1:], raw[1:])]
    host = obj.get('host') or {}
    stats = {}
    for name, key in [('rss_mib', 'VmHWM'), ('current_rss_mib', 'VmRSS')]:
        value = host.get(key)
        stats[name] = value/1024 if type(value) is int and value > 0 else None
    if coding:
        return dict(stats, **drafts(measurements), code=[x['correct'] for x in scores],
                    cache_n=0, no_draft_rows=[i for i, x in enumerate(measurements) if not x['draft_n']])
    x = measurements[0]
    if x['predicted_n'] != 256 or x['prompt_n']+255 != depth:
        raise ValueError('wrong filled depth')
    return dict(stats, **x, **scores[0], filled_depth=depth,
                choices=digest(bytes_from_ids(raw[1]['ids'])))


def summary(trials):
    if len(trials) != 3:
        return None
    return dict(**drafts(trials), cache_n=sum(x['cache_n'] for x in trials),
                medians={k:median(x[k] for x in trials) for k in RATES},
                correct=sum(x['correct'] for x in trials), recall=sum(x['recall'] for x in trials),
                patch=sum(x['patch'] for x in trials))


def compare(trials, ordinary):
    if len(trials) != 3 or len(ordinary) != 3:
        return None
    pairs = [(x, ordinary[label]) for label, x in trials.items()]
    return dict(ordinary_medians={k:median(y[k] for x, y in pairs) for k in RATES},
                paired_ratio={k:median(x[k]/y[k] for x, y in pairs) for k in ('prefill', 'decode')},
                identical_choices=sum(x['choices'] == y['choices'] for x, y in pairs),
                losses={k:[i for i, (x, y) in enumerate(pairs) if y[k] and not x[k]]
                        for k in ('correct', 'recall', 'patch')})


def diagnostic(root, arm, depth):
    # The trial can exit before writing a .result file.
    run = root/'run.log'
    if run.is_file():
        prefix = (f'draft failed {arm} {depth} ',f'row failed {arm} p{depth}-') + ((f'row failed {arm} coding ',) if depth==4096 else ())
        with run.open(errors='replace') as f:
            for line in f:
                if line.startswith(prefix):
                    return line.strip()[:360]
    log = root/'spec'/f'{arm}-{depth}.log'
    if log.is_file():
        with log.open(errors='replace') as f:
            hints = (line.strip()[:360] for line in f if any(
                p in line.lower() for p in ('error', 'failed', 'out of memory', 'exception')))
            return next(hints, None)


def review(root, card, keys, vocab):
    with (root/'outputs/device.csv').open() as f:
        device = list(csv.reader(f, skipinitialspace=True))
    if (len(device) != 2 or len(device[1]) < 3 or not device[1][0].endswith('RTX '+card+' Ti')
            or abs(int(device[1][2].split()[0])-16384) > 512):
        raise ValueError('wrong physical GPU')
    groups, errors, warnings = {}, {}, {}
    for depth in DEPTHS:
        for arm in CLIENT:
            name = f'{arm}-{depth}'
            spec, ordinary = {}, {}
            group = groups[name] = dict(spec=spec, ordinary=ordinary)
            try:
                group['settings'] = settings(root, arm, depth)
            except INVALID as exc:
                errors[name] = str(exc)
            try:
                group['vram'] = memory(root/'spec'/(name+'.csv'))
            except INVALID as exc:
                warnings[name] = str(exc)
            labels = (['coding'] if depth == 4096 else []) + [f'p{depth}-{i}' for i in range(3)]
            for label in labels:
                key = arm+'-'+label
                try:
                    _, base = ordin(root, card, arm, depth, label, keys, vocab)
                    if 'error' in base:
                        raise ValueError(f"exit {base['error']}")
                    if label != 'coding':
                        for k in RATES:
                            positive(base[k])
                        ordinary[label] = base
                    else:
                        group['ordinary_code'] = base
                except INVALID as exc:
                    errors['ordinary/'+key] = str(exc)
                if name in errors:
                    continue
                try:
                    trial = result(root/'spec'/(key+'.result'), keys['tasks'][label+'.ids'],
                                   vocab, depth, label == 'coding')
                    if trial['rss_mib'] is None:
                        warnings[key] = 'missing server high-water RSS'
                    if label == 'coding':
                        group['spec_code'] = trial
                        if trial['no_draft_rows']:
                            warnings['draft/'+key] = 'coding rows without verified draft activity'
                        if 'ordinary_code' in group:
                            group['code_losses'] = [i for i, (x, y) in enumerate(zip(
                                trial['code'], group['ordinary_code']['code'])) if y and not x]
                    else:
                        spec[label] = trial
                except INVALID as exc:
                    errors['spec/'+key] = str(exc)
            group['fixed_panel_valid'] = len(spec) == 3
            group['summary'] = summary(list(spec.values()))
            group['comparison'] = compare(spec, ordinary)
            if not group['fixed_panel_valid'] or (depth == 4096 and 'spec_code' not in group):
                try:
                    group['diagnostic'] = diagnostic(root, arm, depth)
                except OSError as exc:
                    warnings['log/'+name] = str(exc)
    return dict(gpu=device[1], errors=errors, warnings=warnings, groups=groups,
                notes=['Rates are tokens/s. Decode excludes the first pick. Timed panels exclude coding and warmups.',
                       'DFlash-2 requires matching launch arguments, draft activity and zero prompt cache on fixed runs.',
                       'TTFT is streamed HTTP for DFlash-2 and in-process for ordinary.',
                       'Ratios are medians of matched DFlash-2 / ordinary prompts, measured separately. CPU offload may differ.',
                       'DFlash-2 VRAM spans the server session. RSS is cumulative high-water memory, current RSS is sampled after each file.'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('device', choices=('4060', '5060', '5070'))
    p.add_argument('keys', type=Path)
    p.add_argument('pieces', type=Path)
    args = p.parse_args()
    try:
        report = review(args.root, args.device, *metadata(args.keys, args.pieces))
    except INVALID as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    if report['errors']:
        raise SystemExit(1)
