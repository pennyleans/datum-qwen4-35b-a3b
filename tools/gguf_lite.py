#!/usr/bin/env python3
"""A small GGUF (version 3) reader and writer that knows the edition 3 type ids of Datum (LAW.md L-2b).
gguf-py has no such ids, so the edition 3 tools write their files with this module instead.

Reader: read(path) gives (kvs, tensors, data_start); kvs is a list of (key, type, value) in file order,
tensors a list of dicts {name, ne, type, offset, bytes} with absolute file offsets. Arrays come back as
(elem_type, list) and strings as str.
Writer: Writer(path, alignment).kv(key, type, value) ... .tensor(name, ne, type, data) ... .close().
Tensor data may be bytes or a callable that writes into the open file, for data streamed from another file."""
import struct

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
_FMT = {U8: 'B', I8: 'b', U16: 'H', I16: 'h', U32: 'I', I32: 'i', F32: 'f', BOOL: '?', U64: 'Q', I64: 'q', F64: 'd'}
# bytes per block and elements per block, by GGUF type id (the types Datum reads, plus edition 3)
BLOCK = {0: (4, 1), 1: (2, 1), 30: (2, 1), 8: (34, 32), 12: (144, 256), 13: (176, 256), 14: (210, 256), 23: (136, 256),
         1001: (64, 256), 1002: (116, 256), 1003: (32, 128), 1004: (60, 128), 1005: (72, 128)}
GT1_XS, GT2_XS, GT1_E128, GT2_E128, GT4_E128 = 1001, 1002, 1003, 1004, 1005


def nbytes(ttype, ne):
    b, e = BLOCK[ttype]
    rows = 1
    for x in ne[1:]: rows *= x
    if ne[0] % e: raise ValueError(f"row of {ne[0]} is not whole blocks of {e}")
    return ne[0] // e * b * rows


class _R:
    def __init__(self, f): self.f = f
    def take(self, fmt):
        n = struct.calcsize('<' + fmt); b = self.f.read(n)
        if len(b) != n: raise ValueError('short read')
        return struct.unpack('<' + fmt, b)
    def s(self):
        n, = self.take('Q'); b = self.f.read(n)
        if len(b) != n: raise ValueError('short read')
        return b.decode('utf-8')
    def val(self, t):
        if t == STR: return self.s()
        if t == ARR:
            et, n = self.take('I') + self.take('Q')
            return (et, [self.val(et) for _ in range(n)])
        return self.take(_FMT[t])[0]


def read(path):
    with open(path, 'rb') as f:
        r = _R(f)
        if f.read(4) != b'GGUF': raise ValueError(f'{path}: not GGUF')
        ver, = r.take('I')
        if ver != 3: raise ValueError(f'{path}: GGUF version {ver}')
        nt, nk = r.take('QQ')
        kvs = []
        for _ in range(nk):
            k = r.s(); t, = r.take('I'); kvs.append((k, t, r.val(t)))
        tensors = []
        for _ in range(nt):
            name = r.s(); nd, = r.take('I'); ne = list(r.take('Q' * nd)); t, = r.take('I'); off, = r.take('Q')
            tensors.append({'name': name, 'ne': ne, 'type': t, 'offset': off})
        align = next((v for k, t, v in kvs if k == 'general.alignment'), 32)
        start = (f.tell() + align - 1) // align * align
        for t in tensors:
            t['offset'] += start
            t['bytes'] = nbytes(t['type'], t['ne']) if t['type'] in BLOCK else None
    return kvs, tensors, start


class Writer:
    def __init__(self, path, alignment=64):
        self.path, self.align = path, alignment
        self.kvs = [('general.alignment', U32, alignment)]
        self.tensors = []

    def kv(self, key, t, value):
        if any(k == key for k, _, _ in self.kvs): raise ValueError(f'key {key} twice')
        self.kvs.append((key, t, value)); return self

    def tensor(self, name, ne, ttype, data, nbytes_=None):
        n = nbytes(ttype, ne) if nbytes_ is None else nbytes_
        if isinstance(data, (bytes, bytearray, memoryview)) and len(data) != n:
            raise ValueError(f'{name}: {len(data)} bytes, want {n}')
        self.tensors.append((name, list(ne), ttype, data, n)); return self

    @staticmethod
    def _s(b): b = b.encode('utf-8'); return struct.pack('<Q', len(b)) + b

    def _v(self, t, v):
        if t == STR: return self._s(v)
        if t == ARR:
            et, items = v
            return struct.pack('<IQ', et, len(items)) + b''.join(self._v(et, x) for x in items)
        return struct.pack('<' + _FMT[t], v)

    def close(self):
        head = b'GGUF' + struct.pack('<IQQ', 3, len(self.tensors), len(self.kvs))
        for k, t, v in self.kvs: head += self._s(k) + struct.pack('<I', t) + self._v(t, v)
        off, offs = 0, []
        for name, ne, tt, data, n in self.tensors:
            offs.append(off); off = (off + n + self.align - 1) // self.align * self.align
        for (name, ne, tt, data, n), o in zip(self.tensors, offs):
            head += self._s(name) + struct.pack('<I', len(ne)) + struct.pack('<' + 'Q' * len(ne), *ne) + struct.pack('<IQ', tt, o)
        with open(self.path, 'wb') as f:
            f.write(head)
            f.write(b'\0' * ((-len(head)) % self.align))
            base = f.tell()
            for (name, ne, tt, data, n), o in zip(self.tensors, offs):
                f.write(b'\0' * (base + o - f.tell()))
                if callable(data): data(f)
                else: f.write(data)
                if f.tell() != base + o + n: raise ValueError(f'{name}: wrote {f.tell() - base - o} bytes, want {n}')
            f.write(b'\0' * ((-(f.tell() - base)) % self.align))
        return base, offs
