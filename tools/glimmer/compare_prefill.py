"""Compare paired Glimmer logs, input IDs, last prompt logits and all output IDs."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(seq):
    check(seq and all(0 <= x < 202048 for x in seq), 'empty or invalid token stream')
    return sha256(struct.pack(f'<{len(seq)}I', *seq)).hexdigest()


def parse(file):
    return [list(map(int, row.split())) for row in file.read_text().splitlines()]


def read(base, inputs):
    log = base.with_suffix('.log').read_text().splitlines()
    check(log and log[0].startswith('device=') and ' layers=52 ' in log[0], 'runtime header')
    check(any(x.startswith('weights verified in ') for x in log), 'missing weight verification')
    out = parse(base.with_suffix('.ids'))
    replies = [dict(k.split('=', 1) for k in row.split()) for row in log if row.startswith('input=')]
    for prompt, ids, r in zip(inputs, out, replies, strict=True):
        check((len(prompt), len(ids)) == (int(r['input']), int(r['generated'])), 'token count')
        check(digest(prompt) == r['prompt_sha'] and digest(ids) == r['output_sha'], 'token digest')
        check(re.fullmatch('[a-f0-9]{64}', r['logits_sha']), 'invalid logit digest')
        for n, seconds, rate in [(len(prompt), 'prefill_s', 'prompt_tps'),
                                 (len(ids) - 1, 'decode_s', 'decode_tps')]:
            elapsed = float(r[seconds])
            check(n > 0 and math.isfinite(elapsed) and elapsed > 0, 'invalid timing')
            check(math.isclose(n / elapsed, float(r[rate]), rel_tol=1e-5), 'invalid rate')
    return log[0], out, replies


def rates(records):
    return {phase: sum(int(r[count]) - adjust for r in records) /
            sum(float(r[phase + '_s']) for r in records)
            for phase, count, adjust in [('prefill', 'input', 0), ('decode', 'generated', 1)]}


def compare(prompts, ref, trial):
    inputs = parse(prompts)
    check(inputs, 'empty workload')
    hh, a, x = read(ref, inputs)
    th, b, y = read(trial, inputs)
    check(hh == th, 'device or runtime setting changed')
    rows = []
    for i, (u, v, p, q) in enumerate(zip(a, b, x, y, strict=True)):
        delta = next((j for j, (l, r) in enumerate(zip(u, v)) if l != r),
                     min(len(u), len(v)) if len(u) != len(v) else None)
        rows.append(dict(row=i + 1, prompt=len(inputs[i]), generated=len(u),
                         first_difference=delta, logits_equal=p['logits_sha'] == q['logits_sha'],
                         before=rates([p]), after=rates([q])))
    return dict(header=hh, input_sha256=sha256(prompts.read_bytes()).hexdigest(),
                exact=all(r['first_difference'] is None and r['logits_equal'] for r in rows),
                generated=sum(map(len, a)), rows=rows, before=rates(x), after=rates(y))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('inputs', 'reference', 'trial'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = compare(args.inputs, args.reference, args.trial)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report['exact']:
        raise SystemExit(1)
