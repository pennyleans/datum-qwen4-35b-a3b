#!/usr/bin/env python3
# Dump a GGUF header: every key and the tensor table. No tensor data is read.
# usage: dump_header.py GGUF [GGUF ...] OUT.json
# Arrays longer than 64 elements are summarized (type, length, SHA-256, first 8 elements).
import struct, sys, os, hashlib, json
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
TN = {0:'u8',1:'i8',2:'u16',3:'i16',4:'u32',5:'i32',6:'f32',7:'bool',8:'str',9:'arr',10:'u64',11:'i64',12:'f64'}
GT = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',
      13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',
      22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0'}
def rb(f, n):
    b = f.read(n)
    if len(b) != n: raise SystemExit('short read')
    return b
def rs(f):
    n, = struct.unpack('<Q', rb(f, 8)); return rb(f, n)
def rv(f, t):
    if t == 8: return rs(f).decode('utf8', 'replace')
    if t == 9:
        et, = struct.unpack('<I', rb(f, 4)); n, = struct.unpack('<Q', rb(f, 8))
        h = hashlib.sha256(); head = []
        for i in range(n):
            if et == 8:
                b = rs(f); h.update(struct.pack('<Q', len(b)) + b); v = b.decode('utf8', 'replace')
            else:
                b = rb(f, struct.calcsize(T[et])); h.update(b); v = struct.unpack('<' + T[et], b)[0]
            if n <= 64 or i < 8: head.append(v)
        if n <= 64: return head
        return {'array': TN[et], 'len': n, 'sha256': h.hexdigest(), 'first': head}
    return struct.unpack('<' + T[t], rb(f, struct.calcsize(T[t])))[0]
def header(path):
    f = open(path, 'rb')
    if rb(f, 4) != b'GGUF': raise SystemExit(path + ': not GGUF')
    ver, = struct.unpack('<I', rb(f, 4)); nt, nk = struct.unpack('<QQ', rb(f, 16))
    kv = {}; types = {}
    for _ in range(nk):
        k = rs(f).decode('utf8'); t, = struct.unpack('<I', rb(f, 4)); kv[k] = rv(f, t); types[k] = TN[t]
    align = kv.get('general.alignment', 32)
    ts = []
    for _ in range(nt):
        n = rs(f).decode('utf8'); nd, = struct.unpack('<I', rb(f, 4))
        dims = struct.unpack('<' + 'Q' * nd, rb(f, 8 * nd)); ty, off = struct.unpack('<IQ', rb(f, 12))
        ts.append([n, GT.get(ty, str(ty)), list(dims), off])
    base = (f.tell() + align - 1) // align * align
    return {'file': os.path.basename(path), 'bytes': os.path.getsize(path), 'version': ver,
            'data_base': base, 'kv': kv, 'kv_types': types, 'tensors': ts}
def main():
    if len(sys.argv) < 3: raise SystemExit(__doc__ or 'usage: dump_header.py GGUF [GGUF ...] OUT.json')
    out = [header(p) for p in sys.argv[1:-1]]
    with open(sys.argv[-1], 'w', newline='\n') as o:
        o.write('[\n')
        for i, h in enumerate(out):
            ts = h.pop('tensors')
            o.write(json.dumps(h, indent=1, sort_keys=True, ensure_ascii=True)[:-2])
            o.write(',\n "tensors": [\n')
            o.write(',\n'.join('  ' + json.dumps(t, ensure_ascii=True) for t in ts))
            o.write('\n ]\n}' + (',\n' if i + 1 < len(out) else '\n'))
        o.write(']\n')
    for h in out: print(h['file'], h['bytes'], 'bytes,', len(h['kv']), 'keys')
main()
