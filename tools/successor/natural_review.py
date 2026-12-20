"""Grade untimed DFlash-2 responses with natural stops. Compare fixed rows separately."""
import argparse
from pathlib import Path
import json
from spec_review import row, settings, INVALID
from rivals.physical import CLIENT, DEPTHS
from rivals_inputs import answer
from rivals_review import bytes_from_ids, metadata, ordin, read_data
from suite import digest


def grade(root, card, keys, vocab):
    natural = root/'natural'
    programs = {}
    issues = {}
    for depth in DEPTHS:
        for arm in CLIENT:
            group = f'{arm}-{depth}'
            report = programs[group] = dict(samples=[])
            try:
                expected = settings(root, arm, depth)
                if expected != settings(natural, arm, depth):
                    raise ValueError('mismatched draft settings')
                report['settings'] = expected
            except INVALID as exc:
                issues[group] = str(exc)
                continue
            for i in range(3):
                label = f'p{depth}-{i}'
                key = f'{arm}-natural-{label}'
                try:
                    tasks = keys['tasks'][label+'.ids']
                    warm, test = tasks
                    if warm['group']!='warmup' or test['n']+255!=depth or test['budget']!=-256:
                        raise ValueError('misaligned prompt')
                    test = dict(test, budget=256)
                    initial, raw = read_data(natural/'spec'/(key+'.result'))['rows']
                    row(warm, initial, vocab)
                    stats = row(test, raw, vocab)
                    if (not stats['draft_n'] or stats['draft_n_accepted'] >= stats['predicted_n']
                            or raw['ttft_s'] is not None):
                        raise ValueError('invalid or inactive draft')
                    _, ordinary = ordin(root, card, arm, depth, label, keys, vocab)
                    fixed = read_data(root/'spec'/f'{arm}-{label}.result')['rows'][1]
                    row(tasks[1], fixed, vocab)
                    ids = raw['ids']
                    score = answer(test, ids, vocab)
                    report['samples'].append(dict(index=i, n=test['n'], tokens=len(ids),
                        choices=digest(bytes_from_ids(ids)), **score, ordinary_correct=ordinary['correct'],
                        fixed_prefix_equal=(fixed['ids'][:score['length']]==ids[:score['length']]),
                        proposed=stats['draft_n'], accepted=stats['draft_n_accepted']))
                except INVALID as exc:
                    issues[key] = str(exc)
            if len(report['samples']) == 3:
                report['totals']={k:sum(x[k] for x in report['samples']) for k in
                                  ['correct','recall','patch','ordinary_correct','fixed_prefix_equal','stopped']}
    return dict(groups=programs, errors=issues, protocol='Natural stopping, max 256 IDs. Untimed. Input lengths match the speed run.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('device',choices=('4060','5060','5070'))
    p.add_argument('keys',type=Path)
    p.add_argument('pieces',type=Path)
    a=p.parse_args()
    report=grade(a.root,a.device,*metadata(a.keys,a.pieces))
    print(json.dumps(report,indent=2,allow_nan=False))
    if report['errors']:
        raise SystemExit(1)
