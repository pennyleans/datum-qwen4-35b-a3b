"""Check shifted continuations against a cold run, including top-two margins."""
import argparse
import json
import math
from pathlib import Path
from compare_prefill import check, parse, digest


def records(base, prompts, rows):
    log = base.with_suffix('.log').read_text().splitlines()
    check(log and log[0].startswith('device=') and
          any(line.startswith('weights verified in ') for line in log), 'missing device or weights')
    entries = [dict(field.split('=', 1) for field in line.split())
               for line in log if line.startswith('input=')]
    margins = [list(map(float, line.split()[1:])) for line in log if line.startswith('margins ')]
    check(len(entries) == len(rows) == len(prompts) == len(margins) > 0, 'row counts')
    for i, (prompt, out, row, gaps) in enumerate(zip(prompts, rows, entries, margins)):
        check(int(row['input']) == len(prompt) == int(row['restored']) + int(row['suffix']),
              f'input length {i}')
        check(int(row['generated']) == len(out) == len(gaps), f'output length {i}')
        check(digest(prompt) == row['prompt_sha'] and digest(out) == row['output_sha'], 'digest')
        check(all(math.isfinite(g) and g >= 0 for g in gaps), 'invalid margin')
        step = gaps.index(min(gaps))
        check(int(row['min_step']) == step and gaps[step] == float(row['margin'])
              and int(row['top']) == out[step], 'minimum margin')
        for key in ['restore_s', 'suffix_s', 'first_s', 'decode_s']:
            x = float(row[key])
            check(math.isfinite(x) and x >= 0, 'invalid time')
    return log[0], entries, margins


def compare(prompts, cold, resumed_prompts, resumed, index=-1):
    xs = parse(prompts)
    full = parse(cold.with_suffix('.ids'))
    source, base, margins = records(cold, xs, full)
    check(int(base[index]['restored']) == 0, 'expected cold control')
    targets = parse(resumed_prompts)
    answers = parse(resumed.with_suffix('.ids'))
    device, runs, gaps = records(resumed, targets, answers)
    ref = full[index]
    covered = set()
    seen = set()
    details = []
    for i, (x, answer, row, actual) in enumerate(zip(targets, answers, runs, gaps)):
        n = len(xs[index])
        offset = len(x) - n
        end = offset + len(answer)
        check(0 <= offset < end <= len(ref), 'continuation bounds')
        check(int(row['restored']) == n and x == xs[index] + ref[:offset], 'wrong branch')
        check(offset not in seen, 'duplicate offset')
        seen.add(offset)
        expected = ref[offset:end]
        check(answer == expected, f'changed output in row {i}')
        check(actual == margins[index][offset:end], f'changed margin in row {i}')
        if not offset:
            check(row['logits_sha'] == base[index]['logits_sha'], 'changed prefix logits')
        covered.update(range(offset, end))
        details.append(dict(offset=offset, compared=len(answer),
                            restore_s=float(row['restore_s']), first_s=float(row['first_s'])))
    check(len(covered) == len(ref), 'missing output positions')
    stop = next((i + 1 for i, t in enumerate(ref) if t in (200001, 200008)), len(ref))
    valid = margins[index][:stop]
    return dict(source=source, device=device, prompt=len(xs[index]), exact=True,
                distinct_positions=len(covered), comparisons=sum(map(len, answers)),
                through_first_stop=stop, min_margin_through_stop=min(valid),
                min_margin_step=valid.index(min(valid)), branches=details)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['prompts', 'cold', 'resumed_prompts', 'resumed']:
        p.add_argument(name, type=Path)
    p.add_argument('--index', type=int, default=-1)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2, allow_nan=False))
