#!/usr/bin/env python3
# Cut M1 fixtures out of a GGUF: whole small tensors or one expert slice.
# usage: extract_fixtures.py GGUF OUTDIR
import struct, sys, os, hashlib, json
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rs(f):
    n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf8', 'replace')
def rv(f, t):
    if t == 8: return rs(f)
    if t == 9:
        et, = struct.unpack('<I', f.read(4)); n, = struct.unpack('<Q', f.read(8))
        if et == 8:
            for _ in range(n): rs(f)
            return None
        f.seek(struct.calcsize(T[et]) * n, 1); return None
    return struct.unpack('<' + T[t], f.read(struct.calcsize(T[t])))[0]
def index(path):
    f = open(path, 'rb'); assert f.read(4) == b'GGUF'
    ver, = struct.unpack('<I', f.read(4)); nt, nk = struct.unpack('<QQ', f.read(16))
    align = 32
    for _ in range(nk):
        k = rs(f); t, = struct.unpack('<I', f.read(4)); v = rv(f, t)
        if k == 'general.alignment': align = v
    ti = {}
    for _ in range(nt):
        n = rs(f); nd, = struct.unpack('<I', f.read(4))
        dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd)); ty, off = struct.unpack('<IQ', f.read(12))
        ti[n] = (dims, ty, off)
    base = (f.tell() + align - 1) // align * align
    return f, ti, base
# type id -> (name, block elements, block bytes)
BLK = {0:('F32',1,4), 1:('F16',1,2), 30:('BF16',1,2), 12:('Q4_K',256,144), 23:('IQ4_XS',256,136), 8:('Q8_0',32,34)}
# (tensor, expert index or None)
WANT = [('blk.0.ffn_up_exps.weight', 7), ('blk.0.ffn_down_exps.weight', 7),
        ('blk.11.indexer.k_proj.weight', None), ('blk.0.ffn_gate_inp.weight', None)]
def main():
    path, out = sys.argv[1], sys.argv[2]
    f, ti, base = index(path)
    man = {'gguf': os.path.basename(path), 'gguf_bytes': os.path.getsize(path), 'fixtures': []}
    for name, ex in WANT:
        dims, ty, off = ti[name]; tn, be, bb = BLK[ty]
        n0 = dims[0]; rows = dims[1] if len(dims) > 1 else 1
        per = (n0 // be) * bb * rows            # bytes of one 2-D slice
        start = base + off + (per * ex if ex is not None else 0)
        f.seek(start); data = f.read(per); assert len(data) == per
        fn = name.replace('.weight', '').replace('.', '_') + ('_e%d' % ex if ex is not None else '') + '.' + tn.lower()
        open(os.path.join(out, fn), 'wb').write(data)
        man['fixtures'].append({'file': fn, 'tensor': name, 'type': tn, 'dims': list(dims), 'expert': ex,
                                'n_in': n0, 'n_out': rows, 'offset': start, 'bytes': per,
                                'sha256': hashlib.sha256(data).hexdigest()})
    json.dump(man, open(os.path.join(out, 'MANIFEST.json'), 'w'), indent=1)
    print(json.dumps(man, indent=1))
main()
