"""Paired comparisons. A gain in one subject cannot erase a loss in another."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median, stdev
import math

from grade import read_rows


def pairs(base, test):
    if not base or base.keys() != test.keys():
        raise ValueError("missing or extra tasks")
    if any(type(v) is not bool for v in (*base.values(), *test.values())):
        raise ValueError("expected graded booleans")
    wins = sorted(k for k in base if test[k] and not base[k])
    losses = sorted(k for k in base if not test[k] and base[k])
    return dict(total=len(base), baseline=sum(base.values()), candidate=sum(test.values()),
                wins=wins, losses=losses, delta_pp=100*(len(wins)-len(losses))/len(base))


def report(a, b):
    for key in ('version','split','pilot','questions','keys'):
        if a[key] != b[key]:
            raise ValueError("incompatible panels")
    if not a['rows'] or len(a['rows']) != len(b['rows']):
        raise ValueError("missing trials")
    groups, seen = defaultdict(list), set()
    for x,y in zip(a['rows'],b['rows']):
        if any(x[k] != y[k] for k in ('prompt','n','task','group','budget')) or x['task'] in seen:
            raise ValueError("unpaired task")
        seen.add(x['task'])
        groups[x['group']].append((x,y))
    result = {}
    for name, rows in groups.items():
        for metric in (key for key in ('correct','recall','patch','content') if key in rows[0][0]):
            group = name if metric == 'correct' else f"{name}/{metric}"
            result[group] = pairs(*({r[i]['task']: r[i][metric] for r in rows} for i in (0,1)))
    return result


def likelihood(keys, a, b):
    tasks = keys['tasks']
    if len({t['prompt'] for t in tasks}) != len(tasks):
        raise ValueError("duplicate likelihood row")
    base, test = read_rows(a, tasks), read_rows(b, tasks)
    groups = defaultdict(list)
    for task, x, y in zip(tasks, base, test):
        n = x['n']-1
        datum = (n, x['loss_sum']/n, y['loss_sum']/n, x['hits'], y['hits'])
        groups['overall'].append(datum)
        groups[task['group']].append(datum)
    result = {}
    for name, rows in groups.items():
        n = sum(r[0] for r in rows)
        orig, trial = [sum(r[0]*r[i] for r in rows)/n for i in (1,2)]
        # Independent unit for uncertainty is the document, not the token.
        changes = [r[2]-r[1] for r in rows]
        result[name] = dict(documents=len(rows), predictions=n, baseline=orig, candidate=trial,
                            hit_delta=sum(r[4]-r[3] for r in rows), relative_pct=100*(trial/orig-1),
                            mean_doc_delta=mean(changes), worst_doc_delta=max(changes),
                            doc_se=stdev(changes)/math.sqrt(len(rows)) if len(rows)>1 else None)
    return result


def performance(a,b):
    # Interleaved runs. Equal inputs, batches, contexts, hardware and work.
    for key in ('device','host','batch','ctx','cache','prompt','prompt_tokens','steps','total_mib','driver'):
        if a[key] != b[key]:
            raise ValueError(f"unmatched {key}")
    if a['steps'] < 255 or len(a['trials']) != len(b['trials']) or len(a['trials']) < 4:
        raise ValueError("need warmup and three complete trials")
    for run in (a,b):
        if run['prompt_tokens'] + run['steps'] > run['ctx']:
            raise ValueError("overlength prompt")
        if any(not math.isfinite(t[k]) or t[k] <= 0 for t in run['trials']
               for k in ('prefill','decode','peak_mib')):
            raise ValueError("missing measurement")
        if len({t['picks'] for t in run['trials']}) != 1:
            raise ValueError("nondeterministic trials")
    def peak(r):
        return max(t['peak_mib'] for t in r['trials'])
    rates = {k:median([t[k]/s[k] for s,t in zip(a['trials'][1:], b['trials'][1:])])
             for k in ('prefill','decode')}
    return dict(saved_mib=peak(a)-peak(b), free_mib=b['total_mib']-peak(b), ratios=rates,
                no_slowdown=min(rates.values()) >= 1)


def official(path, bench):
    r = json.loads(path.read_text())[bench]
    def passed(v):
        if bench == 'lcb':
            return v
        if not isinstance(v,list) or len(v)!=2 or not all(s in ('pass','fail','timeout') for s in v):
            raise ValueError("unrecognized EvalPlus record")
        return v == ['pass','pass']
    v = {k:passed(x) for k,x in r['per_task'].items()}
    if r['tasks'] != len(v) or sum(v.values()) != r['plus']:
        raise ValueError("incomplete score file")
    return v


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("he","mbpp","lcb","loss","exam","speed"))
    p.add_argument("reference",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--keys",type=Path)
    args = p.parse_args()
    files = args.reference, args.candidate
    if args.mode == 'loss':
        if not args.keys:
            p.error("--keys required for loss")
        result = likelihood(json.loads(args.keys.read_text()), *(f.read_bytes() for f in files))
    elif args.mode in ('exam','speed'):
        result = (report if args.mode == 'exam' else performance)(*(json.loads(f.read_text()) for f in files))
    else:
        for suffix in ('.ids','.tasks'):
            prompts = [f.parent/(args.mode+suffix) for f in files]
            if not prompts[0].stat().st_size or prompts[0].read_bytes() != prompts[1].read_bytes():
                raise ValueError("different benchmark inputs")
        grades = [official(f,args.mode) for f in files]
        names = prompts[0].read_text().splitlines()
        if len(names) != len(set(names)) or set(names) != grades[0].keys():
            raise ValueError("missing official tasks")
        result = pairs(*grades)
    print(json.dumps(result,indent=2,allow_nan=False))
