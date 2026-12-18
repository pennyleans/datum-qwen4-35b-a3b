#!/usr/bin/env python3
"""Mod fixtures (LAW.md L-9) for fixtures/tiny_gt.gguf in front of fixtures/tiny.gguf. A mod goes in front of
both and names tiny_gt.gguf's SHA-256 as its base; patch.mod.gguf, which also writes router rows into
tiny.gguf, pins that file as the set's second (engram_sha256):  m2 ... A.mod.gguf [B.mod.gguf ...] tiny_gt.gguf tiny.gguf

  OUT/birth.mod.gguf     splice, layers 0 2 4 6, 3 experts each: down all zero, every margin +inf
  OUT/out.mod.gguf       splice, the same layers and router rows as in.mod.gguf, real down, margins 1e6
  OUT/in.mod.gguf        splice, layers 0 2 4 6, 3 experts each, margin 0: experts enter
  OUT/patch.mod.gguf     patch, layers 1 2 7, experts 1 and 5 in the banks' own types (layer 2's bank is
                         a merged gate and up); layer 7 also patches the two router rows
  OUT/wrongtype.mod.gguf patch, layer 0, with GT1_XS gate and up where the bank holds GT2_XS: refused
  OUT/scales.mod.gguf    patch, layers 0 2 3: new block scales (d, ls) for whole base experts (layer 0 all of them,
                         layers 2 and 3 experts 2 and 6); layer 2 also patches expert 3 whole
  OUT/scales_patch.mod.gguf  patch: the same experts whole, the base's blocks with those scales written in (and
                         expert 3): the same logits as scales.mod.gguf
  OUT/scales_iq.mod.gguf patch, layer 4 (IQ4_XS bank): scales, refused
  OUT/scales_nodown.mod.gguf, OUT/scales_noids.mod.gguf  scales.mod.gguf without layer 2's down bank, without layer
                         3's scale_ids: refused
  OUT/mod_patch.equiv    the byte copies that give the base patch.mod.gguf patches: per line the target
                         (tiny_gt.gguf or tiny.gguf), its offset, the offset in patch.mod.gguf, the length
                         (multiples of 32)
  OUT/mod.refuse         byte patches of in.mod.gguf and patch.mod.gguf, one refusal each: file, name,
                         offset, bytes (decimal, comma separated), the text the refusal must contain
Layer 4 of the base has IQ4_XS experts and no rotation, layer 6 a Q8_0 down: spliced experts there
still read H_64 x and H_64 h, so the per-expert rotation is on the path.
usage: make_tiny_mod.py OUT_DIR [TINY_GT.gguf [TINY.gguf]]    (numpy only)"""
import hashlib, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite as G
import gt_codec as C

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fixtures')
out = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, 'tiny_gt.gguf')
tiny = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, 'tiny.gguf')
A = 'qwen4exp'
kv0 = {k: v for k, t, v in G.read(tiny)[0]}
E, NE = kv0[f'{A}.embedding_length'], kv0[f'{A}.expert_count']
kvb, tb, _ = G.read(base)
F = {k: v for k, t, v in kvb}[f'{A}.expert_feed_forward_length']
TB = {t['name']: t for t in tb}
T0 = {t['name']: t for t in G.read(tiny)[1]}
base_sha = hashlib.sha256(open(base, 'rb').read()).hexdigest()
tiny_sha = hashlib.sha256(open(tiny, 'rb').read()).hexdigest()
rng = np.random.default_rng(9)
os.makedirs(out, exist_ok=True)


def gt(ttype, rows, n_in, zero=False):
    W = np.zeros((rows, n_in)) if zero else C.fwht64_f64(rng.standard_normal((rows, n_in)) / np.sqrt(n_in))
    return C.quantize_bytes(ttype, W.reshape(-1, C.N[ttype])).tobytes()


def router(il, k):
    """k router rows with the spread of layer il's own rows, binary32"""
    t = T0[f'blk.{il}.ffn_gate_inp.weight']
    with open(tiny, 'rb') as f: f.seek(t['offset']); r = np.frombuffer(f.read(t['bytes']), np.float32)
    return (rng.standard_normal((k, E)) * r.std()).astype(np.float32)


def head(path, mode, layers, name, engram=False):
    w = G.Writer(path)
    w.kv('datum.gt.law_edition', G.U32, 3)
    w.kv('datum.mod.version', G.U32, 1)
    w.kv('datum.mod.name', G.STR, name)
    w.kv('datum.mod.base_sha256', G.STR, base_sha)
    if engram:                                   # the set's second file (here tiny.gguf, which holds the routers)
        w.kv('datum.mod.engram_sha256', G.STR, tiny_sha)
    w.kv('datum.mod.mode', G.STR, mode)
    w.kv('datum.mod.layers', G.ARR, (G.U32, layers))
    return w


def splice(name, K, margin, zero_down, routers=None):
    layers = [0, 2, 4, 6]
    w = head(os.path.join(out, f'{name}.mod.gguf'), 'splice', layers, f'tiny-{name}')
    rows = routers or {il: router(il, K) for il in layers}
    for il in layers:
        p = f'blk.{il}.mod.'
        w.tensor(p + 'ffn_gate_inp.weight', [E, K], 0, rows[il].tobytes())
        w.tensor(p + 'gate_margin', [K], 0, np.full(K, margin, np.float32).tobytes())
        w.tensor(p + 'ffn_gate_exps.weight', [E, F, K], 1002, gt(1002, F * K, E))
        w.tensor(p + 'ffn_up_exps.weight', [E, F, K], 1001, gt(1001, F * K, E))
        w.tensor(p + 'ffn_down_exps.weight', [F, E, K], 1002, gt(1002, E * K, F, zero_down))
    w.close()
    return rows


splice('birth', 3, np.inf, True)
rows_in = splice('in', 3, 0.0, False)
splice('out', 3, 1e6, False, rows_in)

# patch: the banks' own types; equiv lines give the same bytes written into copies of the base files
IDS = [1, 5]
w = head(os.path.join(out, 'patch.mod.gguf'), 'patch', [1, 2, 7], 'tiny-patch', engram=True)
parts = []                                       # (target, base tensor, base offset in it, mod tensor, mod offset, length)
for il in (1, 2, 7):
    p, b = f'blk.{il}.mod.', f'blk.{il}.'
    merged = b + 'ffn_gate_up_exps.weight' in TB
    gtype = TB[b + ('ffn_gate_up_exps.weight' if merged else 'ffn_gate_exps.weight')]['type']
    dtype = TB[b + 'ffn_down_exps.weight']['type']
    rg, rd = C.BYTES[gtype] * E // 256, C.BYTES[dtype] * F // 256
    w.tensor(p + 'expert_ids', [len(IDS)], 26, np.array(IDS, np.int32).tobytes(), nbytes_=4 * len(IDS))
    w.tensor(p + 'ffn_gate_exps.weight', [E, F, len(IDS)], gtype, gt(gtype, F * len(IDS), E))
    w.tensor(p + 'ffn_up_exps.weight', [E, F, len(IDS)], gtype, gt(gtype, F * len(IDS), E))
    w.tensor(p + 'ffn_down_exps.weight', [F, E, len(IDS)], dtype, gt(dtype, E * len(IDS), F))
    for k, e in enumerate(IDS):
        if merged:
            parts.append(('tiny_gt.gguf', b + 'ffn_gate_up_exps.weight', e * 2 * F * rg, p + 'ffn_gate_exps.weight', k * F * rg, F * rg))
            parts.append(('tiny_gt.gguf', b + 'ffn_gate_up_exps.weight', (e * 2 + 1) * F * rg, p + 'ffn_up_exps.weight', k * F * rg, F * rg))
        else:
            parts.append(('tiny_gt.gguf', b + 'ffn_gate_exps.weight', e * F * rg, p + 'ffn_gate_exps.weight', k * F * rg, F * rg))
            parts.append(('tiny_gt.gguf', b + 'ffn_up_exps.weight', e * F * rg, p + 'ffn_up_exps.weight', k * F * rg, F * rg))
        parts.append(('tiny_gt.gguf', b + 'ffn_down_exps.weight', e * E * rd, p + 'ffn_down_exps.weight', k * E * rd, E * rd))
    if il == 7:
        w.tensor(p + 'ffn_gate_inp.weight', [E, len(IDS)], 0, router(il, len(IDS)).tobytes())
        for k, e in enumerate(IDS):
            parts.append(('tiny.gguf', b + 'ffn_gate_inp.weight', e * E * 4, p + 'ffn_gate_inp.weight', k * E * 4, E * 4))
w.close()
TP = {t['name']: t for t in G.read(os.path.join(out, 'patch.mod.gguf'))[1]}
with open(os.path.join(out, 'mod_patch.equiv'), 'w') as f:
    for tgt, bt, bo, pt, po, n in parts:
        at = (TB if tgt == 'tiny_gt.gguf' else T0)[bt]['offset'] + bo      # in the target file
        mo = TP[pt]['offset'] + po                                         # in patch.mod.gguf
        assert at % 32 == 0 and mo % 32 == 0 and n % 32 == 0
        f.write(f'{tgt} {at} {mo} {n}\n')

# a patch whose types differ from the bank's (layer 0 holds GT2_XS gate and up)
w = head(os.path.join(out, 'wrongtype.mod.gguf'), 'patch', [0], 'tiny-wrongtype')
w.tensor('blk.0.mod.expert_ids', [1], 26, np.array([3], np.int32).tobytes(), nbytes_=4)
w.tensor('blk.0.mod.ffn_gate_exps.weight', [E, F, 1], 1001, gt(1001, F, E))
w.tensor('blk.0.mod.ffn_up_exps.weight', [E, F, 1], 1001, gt(1001, F, E))
w.tensor('blk.0.mod.ffn_down_exps.weight', [F, E, 1], 1002, gt(1002, E, F))
w.close()

# scales (L-9): records of 10 bytes (d, ls[8]) per block, in the order of the expert's rows
SC = {0: list(range(NE)), 2: [2, 6], 3: [2, 6]}
WH = {2: [3]}


def base_rows(name, row0, rows, n_in, ttype):
    t = TB[name]; rb = C.BYTES[ttype] * n_in // 256
    with open(base, 'rb') as f: f.seek(t['offset'] + row0 * rb); return f.read(rows * rb)


def rescale(ttype, raw):
    """new canonical scales for the blocks of raw: (records [nb, 10], the blocks with them written in)"""
    bb = C.BYTES[ttype]; nb = len(raw) // bb
    b = np.frombuffer(raw, np.uint8).reshape(nb, bb).copy()
    d = b[:, 0:2].copy().view(np.float16).reshape(nb).astype(np.float32)
    d2 = (d * rng.uniform(0.8, 1.25, nb)).astype(np.float16)
    ls = b[:, 4:12].copy().view(np.int8).astype(np.int32)
    ls2 = np.clip(ls + rng.integers(-3, 4, ls.shape), -127, 127).astype(np.int8)
    assert np.all(np.isfinite(d2)) and not np.any(np.signbit(d2))
    rec = np.concatenate([d2.view(np.uint8).reshape(nb, 2), ls2.view(np.uint8)], 1)
    b[:, 0:2] = rec[:, 0:2]; b[:, 4:12] = rec[:, 2:10]
    return rec.tobytes(), b.tobytes()


class Keep:                                       # the tensors of scales.mod.gguf, written once all exist
    def __init__(self): self.t = []
    def tensor(self, *a, **k): self.t.append((a, k))
    def write(self, name, drop=()):
        w = head(os.path.join(out, name), 'patch', sorted(SC), 'tiny-scales')
        for a, k in self.t:
            if a[0] not in drop: w.tensor(*a, **k)
        w.close()


ws = Keep()
wp = head(os.path.join(out, 'scales_patch.mod.gguf'), 'patch', sorted(SC), 'tiny-scales-patch')
for il in sorted(SC):
    p, b = f'blk.{il}.mod.', f'blk.{il}.'
    merged = b + 'ffn_gate_up_exps.weight' in TB
    gname = b + ('ffn_gate_up_exps.weight' if merged else 'ffn_gate_exps.weight')
    uname = b + ('ffn_gate_up_exps.weight' if merged else 'ffn_up_exps.weight')
    gtype, utype, dtype = TB[gname]['type'], TB[uname]['type'], TB[b + 'ffn_down_exps.weight']['type']
    whole = {e: (gt(gtype, F, E), gt(utype, F, E), gt(dtype, E, F)) for e in WH.get(il, [])}
    rec, full = ([], [], []), {}
    for e in SC[il]:
        g0, u0 = (2 * e * F, (2 * e + 1) * F) if merged else (e * F, e * F)
        parts = [rescale(gtype, base_rows(gname, g0, F, E, gtype)), rescale(utype, base_rows(uname, u0, F, E, utype)),
                 rescale(dtype, base_rows(b + 'ffn_down_exps.weight', e * E, E, F, dtype))]
        for j in range(3): rec[j].append(parts[j][0])
        full[e] = tuple(x[1] for x in parts)
    if whole:
        ids = sorted(whole)
        ws.tensor(p + 'expert_ids', [len(ids)], 26, np.array(ids, np.int32).tobytes(), nbytes_=4 * len(ids))
        ws.tensor(p + 'ffn_gate_exps.weight', [E, F, len(ids)], gtype, b''.join(whole[e][0] for e in ids))
        ws.tensor(p + 'ffn_up_exps.weight', [E, F, len(ids)], utype, b''.join(whole[e][1] for e in ids))
        ws.tensor(p + 'ffn_down_exps.weight', [F, E, len(ids)], dtype, b''.join(whole[e][2] for e in ids))
    S = len(SC[il])
    ws.tensor(p + 'scale_ids', [S], 26, np.array(SC[il], np.int32).tobytes(), nbytes_=4 * S)
    ws.tensor(p + 'ffn_gate_exps.scales', [10 * E // 256, F, S], 24, b''.join(rec[0]), nbytes_=10 * E // 256 * F * S)
    ws.tensor(p + 'ffn_up_exps.scales', [10 * E // 256, F, S], 24, b''.join(rec[1]), nbytes_=10 * E // 256 * F * S)
    ws.tensor(p + 'ffn_down_exps.scales', [10 * F // 256, E, S], 24, b''.join(rec[2]), nbytes_=10 * F // 256 * E * S)
    full.update(whole)
    ids = sorted(full)
    wp.tensor(p + 'expert_ids', [len(ids)], 26, np.array(ids, np.int32).tobytes(), nbytes_=4 * len(ids))
    wp.tensor(p + 'ffn_gate_exps.weight', [E, F, len(ids)], gtype, b''.join(full[e][0] for e in ids))
    wp.tensor(p + 'ffn_up_exps.weight', [E, F, len(ids)], utype, b''.join(full[e][1] for e in ids))
    wp.tensor(p + 'ffn_down_exps.weight', [F, E, len(ids)], dtype, b''.join(full[e][2] for e in ids))
ws.write('scales.mod.gguf'); wp.close()
ws.write('scales_nodown.mod.gguf', {'blk.2.mod.ffn_down_exps.weight'})   # whole experts without their down bank: refused
ws.write('scales_noids.mod.gguf', {'blk.3.mod.scale_ids'})               # .scales without scale_ids: refused

# scales on a bank that is not GT1_XS or GT2_XS (layer 4: IQ4_XS)
w = head(os.path.join(out, 'scales_iq.mod.gguf'), 'patch', [4], 'tiny-scales-iq')
w.tensor('blk.4.mod.scale_ids', [1], 26, np.array([2], np.int32).tobytes(), nbytes_=4)
for nm, a, r in (('gate', E, F), ('up', E, F), ('down', F, E)):
    w.tensor(f'blk.4.mod.ffn_{nm}_exps.scales', [10 * a // 256, r, 1], 24, bytes(10 * a // 256 * r), nbytes_=10 * a // 256 * r)
w.close()

# refusal cases: byte patches
cases = []
for fn in ('in.mod.gguf', 'patch.mod.gguf', 'scales.mod.gguf'):
    raw = open(os.path.join(out, fn), 'rb').read()
    TT = {t['name']: t for t in G.read(os.path.join(out, fn))[1]}

    def kv_at(key):                                    # offset of the key's value
        i = raw.index(struct.pack('<Q', len(key)) + key.encode())
        return i + 8 + len(key) + 4

    def info_at(name):                                 # offset of the tensor's data offset field
        i = raw.index(struct.pack('<Q', len(name)) + name.encode())
        nd, = struct.unpack_from('<I', raw, i + 8 + len(name))
        return i + 8 + len(name) + 4 + 8 * nd + 4

    def name_at(name): return raw.index(struct.pack('<Q', len(name)) + name.encode()) + 8 + len(name) - 1
    def f32(x): return list(struct.pack('<f', x))
    if fn == 'in.mod.gguf':
        sha = kv_at('datum.mod.base_sha256') + 8
        mg = TT['blk.2.mod.gate_margin']['offset']
        ri = TT['blk.4.mod.ffn_gate_inp.weight']['offset']
        gd = TT['blk.0.mod.ffn_gate_exps.weight']['offset']
        lay = kv_at('datum.mod.layers') + 12
        cases += [
            (fn, 'base_sha256', sha, [ord('0') if raw[sha] != ord('0') else ord('1')], "is not the base file's SHA-256"),
            (fn, 'base_sha256_upper', sha + 1, [ord('A')], '64 lowercase hex digits'),
            (fn, 'version', kv_at('datum.mod.version'), [2], 'datum.mod.version is not 1'),
            (fn, 'law_edition', kv_at('datum.gt.law_edition'), [2], 'datum.gt.law_edition is not 3'),
            (fn, 'name_key', kv_at('datum.mod.name') - 5, [ord('X')], 'datum.mod.name missing'),
            (fn, 'mode', kv_at('datum.mod.mode') + 8 + 5, [ord('f')], 'is not patch or splice'),
            (fn, 'layers_order', lay + 4, [0], 'strictly ascending in 0 .. n_layer - 1'),
            (fn, 'layers_range', lay + 12, [99], 'strictly ascending in 0 .. n_layer - 1'),
            (fn, 'margin_negative', mg, f32(-1.0), 'a margin is negative'),
            (fn, 'margin_nan', mg + 4, f32(float('nan')), 'a margin is negative'),
            (fn, 'margin_minus_zero', mg + 8, f32(-0.0), 'a margin is negative'),
            (fn, 'margin_minus_inf', mg, f32(float('-inf')), 'a margin is negative'),
            (fn, 'router_inf', ri + 40, f32(float('inf')), 'non-finite or -0.0 router weight'),
            (fn, 'd_minus_zero', gd, [0, 0x80], 'L-8b rule 1'),
            (fn, 'stray_tensor', name_at('blk.6.mod.gate_margin'), [ord('X')], 'is not a part of'),
            (fn, 'alignment', info_at('blk.0.mod.ffn_gate_inp.weight'), [32], 'multiple of 64 bytes'),
        ]
    elif fn == 'scales.mod.gguf':
        si = TT['blk.2.mod.scale_ids']['offset']
        gs = TT['blk.3.mod.ffn_gate_exps.scales']['offset']
        ds = TT['blk.0.mod.ffn_down_exps.scales']['offset']
        cases += [
            (fn, 'scale_d_negative', gs + 1, [raw[gs + 1] | 0x80], 'L-8b rule 1'),
            (fn, 'scale_d_inf', ds + 10, [0, 0x7c], 'L-8b rule 1'),
            (fn, 'scale_ls_min', ds + 10 * 7 + 5, [0x80], 'L-8b rule 3'),
            (fn, 'scale_ids_order', si + 4, [2], 'scale_ids are not strictly ascending'),
            (fn, 'scale_ids_range', si + 4, [NE], 'scale_ids are not strictly ascending'),
            (fn, 'scale_and_whole', si, [3], 'is in both expert_ids and scale_ids'),
            (fn, 'scale_stray', name_at('blk.3.mod.ffn_up_exps.scales'), [ord('X')], 'is not a part of'),
        ]
    else:
        ids = TT['blk.2.mod.expert_ids']['offset']
        cases += [
            (fn, 'ids_order', ids + 4, [1], 'expert_ids are not strictly ascending'),
            (fn, 'ids_range', ids + 4, [NE], 'expert_ids are not strictly ascending'),
            (fn, 'ids_negative', ids, [255, 255, 255, 255], 'expert_ids are not strictly ascending'),
            (fn, 'engram_sha256', kv_at('datum.mod.engram_sha256') + 8, [ord('0') if raw[kv_at('datum.mod.engram_sha256') + 8] != ord('0') else ord('1')], "is not the second file's SHA-256"),
            (fn, 'engram_unpinned', kv_at('datum.mod.engram_sha256') - 5, [ord('X')], 'a patch writes into a file the mod does not pin'),
        ]
with open(os.path.join(out, 'mod.refuse'), 'w') as f:
    for fn, name, off, b, want in cases:
        f.write(f"{fn} {name} {off} {','.join(str(x) for x in b)} {want}\n")
print('wrote', out, 'base', base_sha[:8])
