"""Check a saved Glimmer prefix against a trusted cold record, without CUDA."""
from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
import struct

from verify_resume import records, check, digest, parse


def verify(path, prompts, cold, index=-1):
    inputs = parse(prompts)
    replies = parse(cold.with_suffix('.ids'))
    _, rows, margins = records(cold, inputs, replies)
    ids = inputs[index]
    row = rows[index]
    n = len(ids)
    check(int(row['restored']) == 0 and 1 <= n <= 131072, 'expected a cold record')
    files = json.loads(Path(__file__).with_name('pins.json').read_bytes())['files']
    header = b'GLIMKV01 A8-F32 G4-32 LBF16-2048 LE 52\n'
    for shard in range(1, 4):
        name = f'model-{shard:05d}-of-00004.safetensors'
        header += files[name]['digest'].encode('ascii') + b'\n'
    header += struct.pack('<I', n) + digest(ids).encode('ascii')
    cache = 39 * min(n, 2048) * 2 * 256 * 2 + 13 * n * 16 * 20
    total = len(header) + cache + 202048 * 4
    check(path.stat().st_size == total, 'wrong image length')
    h = hashlib.sha256()
    with path.open('rb') as f:
        check(f.read(len(header)) == header, 'wrong format, model or prefix')
        h.update(header)
        while cache:
            chunk = f.read(min(cache, 1 << 20))
            check(bool(chunk), 'truncated cache')
            h.update(chunk)
            cache -= len(chunk)
        logits = f.read(202048 * 4)
        check(len(logits) == 202048 * 4 and not f.read(1), 'wrong logit count')
        h.update(logits)
    pin = h.hexdigest()
    saved = [s.split()[0][6:] for s in cold.with_suffix('.log').read_text().splitlines()
             if s.startswith('saved=')]
    check(len(saved) == len(rows) and saved[index] == pin, 'cold snapshot digest')
    check(path.name == pin+'.gkv', 'image filename')
    check(hashlib.sha256(logits).hexdigest() == row['logits_sha'], 'boundary logits')
    values = struct.unpack('<202048f', logits)
    check(all(map(math.isfinite, values)), 'non-finite score')
    best = max(range(len(values)), key=values.__getitem__)
    second = max(v for i, v in enumerate(values) if i != best)
    gap, = struct.unpack('<f', struct.pack('<f', values[best] - second))
    check(best == replies[index][0], 'first choice')
    check(float(format(gap, '.9g')) == margins[index][0], 'first margin')
    return dict(tokens=n, bytes=total, sha256=pin, logits=202048, first_gap=gap)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ['path', 'prompts', 'cold']:
        parser.add_argument(key, type=Path)
    parser.add_argument('--index', type=int, default=-1)
    print(json.dumps(verify(**vars(parser.parse_args())), allow_nan=False))
