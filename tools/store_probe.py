#!/usr/bin/env python3
"""How a stored start (datum --store, a .dst file) packs: its state split into parts by the model's header,
each part's precision checked and its lossless compression measured (ratio and MB/s), raw and as byte planes.

usage: store_probe.py FILE.dst MODEL.gguf [LEVELS]   (LEVELS: zstd levels, default 1,3,9,19)

zstd from the zstandard module or the zstd program; zlib and lzma (stdlib) always. Reads only; writes nothing."""
import hashlib, lzma, os, shutil, struct, subprocess, sys, time, zlib
from array import array
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite

def meta(path):
    kv = {k: v[1] if t == 9 else v for k, t, v in gguf_lite.read(path)[0]}     # an array as (type, values)
    g = lambda k, d=None: kv.get('qwen4exp.' + k, d)
    n_layer = g('block_count') - g('nextn_predict_layers', 0)
    rl = g('attention.recurrent_layers')
    recr = [bool(rl[i]) if i < len(rl) else False for i in range(n_layer)] if rl is not None else \
           [(i + 1) % g('full_attention_interval', 4) != 0 for i in range(n_layer)]
    kpool = max(g('attention.compress_ratios'))
    pl = g('ple.layers') or []
    return dict(n_layer=n_layer, recr=recr, kpool=kpool, E=g('embedding_length'), hc=g('hyper_connection.count'),
                nkv=g('attention.head_count_kv'), hd=g('attention.key_length'), idx=g('attention.indexer.key_length'),
                S=g('ssm.state_size'), nk=g('ssm.group_count'), nvh=g('ssm.time_step_rank'), dc=g('ssm.conv_kernel'),
                ple_layer=pl[0] if pl else -1, ple_kern=g('ple.conv_kernel', 0), ple_ngram=g('ple.ngram_size', 0))

def parts(m, layout, pos, n_state):
    """(name, offset, bytes) of each part of the state, in file order; padding as its own part."""
    S, cd, hcd = m['S'], 2 * m['S'] * m['nk'] + m['S'] * m['nvh'], m['hc'] * m['E']
    cs, st = 4 * (m['dc'] - 1) * cd, 4 * m['nvh'] * S * S
    ph = 4 * (m['ple_kern'] - 1) * m['ple_ngram'] * hcd if m['ple_layer'] >= 0 else 0
    out, at = [], 0
    def put(name, n, pad=False):
        nonlocal at
        out.append((name, at, n)); at += n
        r = (n + 255) // 256 * 256 - n if pad else 0
        if r: out.append(('pad', at, r)); at += r
    card = layout == 'card'
    for il in range(m['n_layer']):
        if m['recr'][il]:
            if card: put('gdn conv', cs, True); put('gdn state', st, True)
            else: put('gdn state', st); put('gdn conv', cs)
        if card and il == m['ple_layer']: put('ple history', ph, True)
    if not card and ph: put('ple history', ph)
    put('residual streams', 4 * hcd)
    if card:
        r = (at + 255) // 256 * 256 - at
        if r: put('pad', r)
    pools = pos // m['kpool'] + 1
    for il in range(m['n_layer']):
        if m['recr'][il]: continue
        put('qsa k', 4 * pos * m['nkv'] * m['hd']); put('qsa v', 4 * pos * m['nkv'] * m['hd'])
        put('qsa index keys', 4 * pos * m['idx']); put('qsa pooled keys', 4 * pools * m['idx'])
    put('rope positions', 4 * (3 * pos + 1))
    if at != n_state: raise SystemExit(f'the parts take {at} bytes, the state {n_state}: another model or layout')
    return out

def zstd_codec(level):
    try:
        import zstandard
        c, d = zstandard.ZstdCompressor(level=level, threads=-1), zstandard.ZstdDecompressor()
        return c.compress, d.decompress
    except ImportError:
        if not shutil.which('zstd'): return None
        run = lambda a, b: subprocess.run(['zstd', '-q', '-c', '-T0'] + a, input=b, stdout=subprocess.PIPE, check=True).stdout
        return (lambda b: run([f'-{level}'] + (['--ultra'] if level > 19 else []), b)), (lambda b: run(['-d'], b))

def planes(b):
    """f32 as four byte planes: high bytes (sign, exponent) first."""
    n = len(b) // 4
    return b''.join(b[k::4] for k in (3, 2, 1, 0)) + b[4 * n:]

def measure(name, b, codecs):
    row = [name, f'{len(b) / 2**20:9.1f}']
    for cname, (comp, dec), split in codecs:
        x = planes(b) if split else b
        t0 = time.perf_counter(); z = comp(x); t1 = time.perf_counter(); y = dec(z); t2 = time.perf_counter()
        assert y == x, cname
        row.append(f'{len(b) / max(len(z), 1):5.2f}x {len(b) / 1e6 / max(t1 - t0, 1e-9):6.0f}/{len(b) / 1e6 / max(t2 - t1, 1e-9):6.0f}')
    return row

def precision(b):
    a = array('I'); a.frombytes(b[:len(b) // 4 * 4])
    if not len(a): return ''
    zero = sum(1 for v in a if v == 0)
    bf16 = sum(1 for v in a if v & 0xFFFF == 0)
    exps = {(v >> 23) & 0xFF for v in a}
    return f'zero {100 * zero / len(a):.1f}%, bf16-exact {100 * bf16 / len(a):.1f}%, {len(exps)} exponents'

def main():
    if len(sys.argv) < 3: raise SystemExit(__doc__)
    levels = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '1,3,9,19').split(',')]
    raw = open(sys.argv[1], 'rb').read()
    if raw[:8] != b'DATUMST1': raise SystemExit('not a stored start')
    head = struct.unpack_from('<II16s32s32s32siiQQ', raw, 8)
    layout, pos, n_state, n_cells = head[2].rstrip(b'\0').decode(), head[6], head[8], head[9]
    state = raw[160 + n_cells:]
    if len(state) != n_state: raise SystemExit('the file is cut short')
    m = meta(sys.argv[2])
    codecs = []
    for lv in levels:
        c = zstd_codec(lv)
        if c: codecs += [(f'zstd -{lv}', c, False), (f'zstd -{lv} planes', c, True)]
    if not codecs: print('note: no zstd (pip install zstandard, or the zstd program); zlib and lzma only')
    codecs += [('zlib -6 planes', (lambda b: zlib.compress(b, 6), zlib.decompress), True),
               ('lzma -1 planes', (lambda b: lzma.compress(b, preset=1), lzma.decompress), True)]
    print(f'{sys.argv[1]}: layout {layout}, {pos} positions, state {n_state / 2**20:.1f} MiB, cells {n_cells / 2**10:.1f} KiB')
    groups = {}
    for name, off, n in parts(m, layout, pos, n_state):
        groups.setdefault(name, []).append(state[off:off + n])
    print('part | MiB | ' + ' | '.join(c[0] for c in codecs) + '   (ratio, MB/s pack/unpack)')
    total = []
    for name, bs in groups.items():
        b = b''.join(bs)
        total.append(b)
        print(' | '.join(measure(name, b, codecs)) + ('' if name in ('pad', 'rope positions') else f'   [{precision(b)}]'))
    print(' | '.join(measure('all', b''.join(total), codecs)))
    print('state sha256', hashlib.sha256(state).hexdigest())

if __name__ == '__main__':
    main()
