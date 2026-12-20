"""Score a single greedy attempt. Interpret a bounded arithmetic subset, never run model code."""
import argparse
import ast
from collections import defaultdict
import json
import math
import operator
import re
from pathlib import Path
import subprocess

from suite import digest, prompt_hash

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
STOPS = {248046, 248044}


def arithmetic(expr):
    if type(expr) is not str or not 0 < len(expr) <= 180 or '#' in expr:
        raise ValueError("expression")
    tree = ast.parse(expr, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 48:
        raise ValueError("expression too large")

    def calc(node, n):
        if isinstance(node, ast.Name) and node.id == 'n':
            return n
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 1000000:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -calc(node.operand, n)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            v = OPS[type(node.op)](calc(node.left, n), calc(node.right, n))
            if v.bit_length() <= 63:
                return v
        raise ValueError("outside the arithmetic subset")
    return lambda n: calc(tree.body, n)


def unique(items):
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("duplicate field")
    return obj


def content(group, text, expected):
    """Secondary diagnostic only. This cannot turn a strict failure into a pass."""
    if group in ('math', 'japanese', 'french'):
        m = re.search(r'(?<![-+\d.])(?:\*\*)?([0-9]+)(?:\*\*)?$', text)
        return m is not None and int(m.group(1)) == expected
    if group == 'reasoning':
        return text in (expected, f"**{expected}**")
    if group == 'instructions':
        if text.startswith('```json') and text.endswith('```'):
            text = text[7:-3].strip()
        try:
            value = json.loads(text, object_pairs_hook=unique)
            if isinstance(value, dict) and len(value)==1:
                value = next(iter(value.values()))
            return (type(value) is list and all(type(v) in (int,str) and str(v).isdecimal() for v in value)
                    and [int(v) for v in value] == expected)
        except (ValueError, RecursionError):
            return False
    return False


def check(task, text):
    key, group = task['expected'], task['group']
    text = text.strip()
    result = {'correct': False}
    if group in ('math', 'french', 'japanese', 'reasoning', 'instructions'):
        result['content'] = content(group, text, key)
    if group.startswith('edit-'):
        result.update(recall=False, patch=False)
    try:
        if group == 'code':
            fn = arithmetic(text)
            if 'pack' in key:
                size = key['pack']
                result['correct'] = all(fn(n) == (n+size-1)//size for n in range(0, 10*size+1))
            else:
                a,b,c = key['a'],key['b'],key['c']
                def oracle(n):
                    whole, rem = divmod(n,a)
                    return ((n*a+b-1)//b, (60*n+b)//a, (-a*n)%b, (b+c*n)%a,
                            ((n+c+a-1)//a)*a, whole*b+rem*c)[key['variant']]
                result['correct'] = all(fn(n)==oracle(n) for n in [*range(3*max(a,b)+1),10007,999983])
        elif group.startswith('edit-'):
            obj = json.loads(text, object_pairs_hook=unique)
            if type(obj) is not dict or set(obj) != {'build','expr'}:
                return result
            result['recall'] = type(obj['build']) is int and obj['build'] == key['build']
            fn = arithmetic(obj['expr'])
            result['patch'] = all(fn(n) == (n*key['scale'] + key['offset']) % key['mod']
                                  for n in range(-key['mod'], 2*key['mod']+1))
            result['correct'] = result['recall'] and result['patch']
        elif group == 'instructions':
            answer = json.loads(text)
            result['correct'] = (type(answer) is list and all(type(v) is int for v in answer)
                                 and answer == key)
        else:
            result['correct'] = text == str(key)
    except (ValueError, ArithmeticError, SyntaxError, RecursionError):
        pass
    return result


def read_rows(raw, tasks):
    rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
    if len(rows) != len(tasks):
        raise ValueError(f"incomplete batch: {len(rows)} of {len(tasks)}")
    for i, (r, t) in enumerate(zip(rows, tasks)):
        if r['row'] != i or any(r[k] != t[k] for k in ('prompt', 'n', 'budget')):
            raise ValueError(f"misaligned prompt {i}")
        ids = r['ids']
        if any(type(v) is not int or v < 0 or v >= 248320 for v in ids):
            raise ValueError("invalid answer ID")
        if any(not math.isfinite(r[k]) or r[k] < 0 for k in ('loss_sum','prefill_s','decode_s')):
            raise ValueError("invalid measurement")
        count = abs(t['budget'])
        if t['budget'] > 0:
            if not ids or len(ids) > count or (len(ids) < count and ids[-1] not in STOPS) or STOPS.intersection(ids[:-1]):
                raise ValueError("truncated or continued generation")
        elif len(ids) != count:
            raise ValueError("wrong fixed length")
        if not count and (r['hits'] not in range(r['n']) or r['loss_sum'] <= 0):
            raise ValueError("invalid likelihood")
        if len(bytes.fromhex(r['last'])) != 32:
            raise ValueError("invalid digest")
    return rows


def grade(pack, raw, pieces, pilot=False):
    meta = json.loads((pack/'keys.json').read_text())
    data = (pack/'questions.ids').read_bytes()
    if meta['questions'] != digest(data):
        raise ValueError("changed question file")
    tasks = meta['tasks']
    lines = data.splitlines()
    if len(lines) != len(tasks):
        raise ValueError("question count")
    for t, line in zip(tasks, lines):
        n, k, *ids = map(int, line.split())
        if len(ids) != n or n != t['n'] or k != t['budget'] or prompt_hash(ids) != t['prompt']:
            raise ValueError("invalid question")
    if pilot:
        if meta['split'] != 'dev':
            raise ValueError("cannot subsample confirmation")
        tasks = [t for t in tasks if not t.get('rotation',0)]
    rows = read_rows(raw, tasks)
    if tasks[-1]['group'] != 'reset' or any(rows[0][k] != rows[-1][k] for k in ('prompt','last','ids')):
        raise ValueError("state leaked across tasks")
    scores = []
    groups = defaultdict(lambda: [0,0])
    for t,r in zip(tasks[:-1],rows[:-1]):
        ids = r['ids']
        decoded = b''.join(pieces[v] for v in ids if v not in STOPS).decode(errors='replace')
        scored = check(t, decoded)
        counts = groups[t['group']]
        counts[0] += scored['correct']
        counts[1] += 1
        scores.append(dict(task=t['task'], group=t['group'], answer=decoded, **scored, **r))
    return dict(version=meta['version'], split=meta['split'], pilot=pilot, questions=meta['questions'],
                keys=digest((pack/'keys.json').read_bytes()), raw=digest(raw), groups=groups, rows=scores)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('tok','model','pack','raw','out'):
        ap.add_argument(key, type=Path)
    ap.add_argument('--pilot', action='store_true')
    a = ap.parse_args()
    pieces = [bytes.fromhex(s) for s in subprocess.check_output(
              [a.tok.resolve(),a.model,'pieces','1']).decode().splitlines()]
    result = grade(a.pack, a.raw.read_bytes(), pieces, a.pilot)
    a.out.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(result['groups']))
