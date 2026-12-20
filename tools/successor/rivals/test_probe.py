"""CPU-only smoke test. Run from the build directory with a freshly compiled fixture and probe."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path.cwd()
probe = root / 'bin/stock-probe'
env = {k: v for k, v in os.environ.items() if not k.startswith('STOCK_')}
env.update(STOCK_THREADS='2', STOCK_UBATCH='32')


def run(data, stops=(0, 1), kv=8, split=False, error=None, **options):
    args = [probe, 'cpu', str(kv), '256', '64', *map(str, stops), '0', 'model.gguf']
    if split:
        args.append('ple.gguf')
    p = subprocess.run(args, input=data, text=True, capture_output=True, env={**env, **options})
    if error is not None:
        assert p.returncode == 3 and error in p.stderr and not p.stdout, p.stderr[-500:]
        return
    assert p.returncode == 0, p.stderr[-500:]
    return [json.loads(line) for line in p.stdout.splitlines()]


def test():
    subprocess.run([root / 'bin/fixture'], stderr=subprocess.PIPE, check=True)
    forced = '4 -6 1 2 3 4\n'
    many = '251 -6 ' + ' '.join(str(i % 128) for i in range(251)) + '\n'
    for kv in (8, 0):
        a, b, c, d = run(many + forced + many + forced, kv=kv)
        for index, row in enumerate([a, b, c, d]):
            assert row['row'] == index and row['budget'] == -6
            assert row['kv'] == ('q8_0' if kv else 'f16') and row['device'] == 'CPU'
            assert len(row['ids']) == 6 and row['decode_tokens'] == 5
            assert row['ttft_s'] == row['prefill_s'] > 0 and row['decode_s'] > 0
            assert row['peak_rss_kib'] >= row['rss_kib'] > 0
            assert row['ubatch'] == 32 and row['batch'] == 64
        for key in ('prompt', 'ids', 'last'):
            assert a[key] == c[key] and b[key] == d[key]
        assert a['n'] == 251 and b['n'] == 4
        assert b['prompt'] == hashlib.sha256(struct.pack('<4i', 1, 2, 3, 4)).hexdigest()
        first = b['ids'][0]
        for stops in [(first, (first + 1) % 128), ((first + 1) % 128, first)]:
            pos, neg = run('4 6 1 2 3 4\n' + forced, stops=stops, kv=kv, split=True, STOCK_CPU_MOE='2')
            assert pos['ids'] == [first] and pos['decode_tokens'] == 0
            assert neg['ids'] == b['ids'] and neg['last'] == b['last']
        print('PASS', b['kv'], 'reset, context limit, prompt hash, timing, RSS, external PLE, stop IDs, forced EOS')
    Path('0.txt').write_bytes(b'A')
    assert run('1 1 65', STOCK_TEXT_DIR='.')[0]['text_verified']
    run('1 1 66', STOCK_TEXT_DIR='.', error='tokenization mismatch')
    run('', error='empty or broken')
    run('1 0 0', error='length or mode')
    run('1 257 0', error='length or mode')
    run('1 -1 128', error='refused: token')
    run('2 -1 0', error='short row')
    run('2 -1 0 1', STOCK_CPU_MOE='5', error='expert layer count')
    trial = run('', STOCK_ESTIMATE='1')[0]
    assert trial['projected_host_bytes'] > 0 and trial['layers'] == 4
    dump = subprocess.run([probe, 'pieces', 'model.gguf'], capture_output=True, check=True)
    assert len(dump.stdout.splitlines()) == trial['vocab'] == 128
    print('PASS text verification, bad inputs, no-alloc estimates, vocabulary dump')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        os.chdir(tmp)
        try:
            test()
        finally:
            os.chdir(root)
