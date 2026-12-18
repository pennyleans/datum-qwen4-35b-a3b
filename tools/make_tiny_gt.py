#!/usr/bin/env python3
"""Edition 3 fixtures for machines without the model (LAW.md L-2b, L-5b, L-8b; spec 9.1 rule 5).
Writes two small GGUF files that go in front of fixtures/tiny.gguf in a file set (the set's first file wins
a key or a tensor name, df_gguf.h), and the list of refusal cases check.sh makes from the first one.

  OUT/tiny_gt.gguf      the routed experts of all 8 layers with n_ff_exp 256, and the n-gram table as
                        DF_GT1_E128 with 2 heads of 128 (rows stored rotated by H_64). Layer by layer:
                          0 gate, up GT2_XS; down GT2_XS        4 gate, up IQ4_XS; down IQ4_XS (no rotation)
                          1 gate, up GT1_XS; down GT2_XS        5 gate, up IQ4_XS; down GT2_XS
                          2 gate_up merged GT1_XS; down GT2_XS  6 gate, up GT1_XS; down Q8_0
                          3 gate, up GT1_XS; down GT1_XS        7 gate, up GT1_XS; down GT2_XS
                        Edition 3 expert tensors are stored rotated (L-5b). It also holds a byte-equal copy of
                        blk.0.ffn_gate_inp_shexp.weight, so one refusal case can retype it.
  OUT/tiny_gt_e2.gguf   the same n-gram table as DF_GT2_E128
  OUT/tiny_gt_e4.gguf   the same n-gram table as DF_GT4_E128
  OUT/tiny_gt.refuse    one line per refusal case: name, offset, bytes (decimal, comma separated), and the
                        text the refusal must contain
  OUT/tiny_gt_e4.refuse the same for tiny_gt_e4.gguf
With `wide` (TINY.gguf a model of the real widths, tools/make_tiny.py ... wide top8): OUT/tiny_gt.gguf alone,
the experts at the model's own n_ff_exp and no n-gram table, so the packed expert kernels of a pass
(2048 inputs to gate and up, 512 to down) run. `mixed` changes layers 0..3 to IQ4_XS gate and up with
GT2_XS down; GT1_XS gate and up with Q8_0 down; GT2_XS with GT1_XS down; merged GT2_XS with GT2_XS down.
usage: make_tiny_gt.py OUT_DIR [TINY.gguf [wide [mixed]]]    (numpy only)"""
import hashlib, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite as G
import gt_codec as C

out = sys.argv[1]
tiny = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fixtures', 'tiny.gguf')
MODE = sys.argv[3:]
WIDE = 'wide' in MODE
if any(m not in ('wide', 'mixed') for m in MODE) or ('mixed' in MODE and not WIDE):
    sys.exit('usage: make_tiny_gt.py OUT_DIR [TINY.gguf [wide [mixed]]]')
kvs, tens, _ = G.read(tiny)
kv = {k: v for k, t, v in kvs}
A = 'qwen4exp'
E, NE, NL = kv[f'{A}.embedding_length'], kv[f'{A}.expert_count'], kv[f'{A}.block_count']
FF, PD, VOC = kv[f'{A}.expert_feed_forward_length'] if WIDE else 256, 128, [101, 103]
rng = np.random.default_rng(3)
src_sha = hashlib.sha256(open(tiny, 'rb').read()).hexdigest()


def keys(w):
    if not WIDE:
        w.kv(f'{A}.expert_feed_forward_length', G.U32, FF)
        w.kv(f'{A}.embedding_length_per_layer_input', G.U32, PD)
        w.kv(f'{A}.ple.heads_per_ngram', G.U32, 1)
        w.kv(f'{A}.ple.head_offsets', G.ARR, (G.U64, [0, VOC[0]]))
        w.kv(f'{A}.ple.head_vocab_sizes', G.ARR, (G.U64, VOC))
    w.kv('datum.gt.law_edition', G.U32, 3)
    w.kv('datum.gt.hadamard_block', G.U32, 64)
    w.kv('datum.gt.routed_hadamard', G.BOOL, True)
    w.kv('datum.gt.engram_hadamard', G.BOOL, not WIDE)
    w.kv('datum.gt.source_sha256', G.STR, src_sha)


def half(x): return np.asarray(x, np.float16).view(np.uint8).reshape(-1, 2)


def gt(ttype, rows, n_in, rotate, sd=None):
    sd = sd or 1.0 / np.sqrt(n_in)
    W = rng.standard_normal((rows, n_in)) * sd
    if rotate: W = C.fwht64_f64(W)
    return C.quantize_bytes(ttype, W.reshape(-1, C.N[ttype])).tobytes()


def stock(ttype, rows, n_in, sd=None):
    sd = sd or 1.0 / np.sqrt(n_in)
    if ttype == 23:
        b = rng.integers(0, 256, (rows * n_in // 256, 136), dtype=np.uint8)
        b[:, 0:2] = half(rng.uniform(0.5, 1.5, len(b)) * sd / 1200.0)
    else:
        b = np.zeros((rows * n_in // 32, 34), np.uint8)
        b[:, 0:2] = half(rng.uniform(0.5, 1.5, len(b)) * sd / 60.0)
        b[:, 2:] = rng.integers(-127, 128, (len(b), 32), dtype=np.int8).view(np.uint8)
    return b.tobytes()


rows = VOC[0] + VOC[1]
table = C.fwht64_f64(rng.standard_normal((rows, PD)) * 0.5)
plan = {0: ('s', 1002, 1002), 1: ('s', 1001, 1002), 2: ('m', 1001, 1002), 3: ('s', 1001, 1001),
        4: ('s', 23, 23), 5: ('s', 23, 1002), 6: ('s', 1001, 8), 7: ('s', 1001, 1002)}
if 'mixed' in MODE: plan.update({0: ('s', 23, 1002), 1: ('s', 1001, 8), 2: ('s', 1002, 1001), 3: ('m', 1002, 1002)})
os.makedirs(out, exist_ok=True)
w = G.Writer(os.path.join(out, 'tiny_gt.gguf'))
keys(w)
if not WIDE: w.tensor('per_layer_token_embd.weight', [PD, rows], 1003, C.quantize_bytes(1003, table).tobytes())
shex = next(t for t in tens if t['name'] == 'blk.0.ffn_gate_inp_shexp.weight')
with open(tiny, 'rb') as f: f.seek(shex['offset']); shex_bytes = f.read(shex['bytes'])
w.tensor(shex['name'], shex['ne'], shex['type'], shex_bytes)
for il in range(NL):
    form, gu, dn = plan[il]
    p = f'blk.{il}.'
    make = (lambda r, n: gt(gu, r, n, True)) if gu > 1000 else (lambda r, n: stock(gu, r, n))
    if form == 'm':
        w.tensor(p + 'ffn_gate_up_exps.weight', [E, 2 * FF, NE], gu, b''.join(make(2 * FF, E) for _ in range(NE)))
    else:
        w.tensor(p + 'ffn_gate_exps.weight', [E, FF, NE], gu, make(FF * NE, E))
        w.tensor(p + 'ffn_up_exps.weight', [E, FF, NE], gu, make(FF * NE, E))
    w.tensor(p + 'ffn_down_exps.weight', [FF, E, NE], dn, gt(dn, E * NE, FF, True) if dn > 1000 else stock(dn, E * NE, FF))
base, offs = w.close()
if WIDE: sys.exit(0)

w2 = G.Writer(os.path.join(out, 'tiny_gt_e2.gguf'))
keys(w2)
w2.tensor('per_layer_token_embd.weight', [PD, rows], 1004, C.quantize_bytes(1004, table).tobytes())
w2.close()
w4 = G.Writer(os.path.join(out, 'tiny_gt_e4.gguf'))
keys(w4)
w4.tensor('per_layer_token_embd.weight', [PD, rows], 1005, C.quantize_bytes(1005, table).tobytes())
w4.close()

# refusal cases: byte patches of tiny_gt.gguf
path = os.path.join(out, 'tiny_gt.gguf')
raw = open(path, 'rb').read()
_, t2, _ = G.read(path)
T = {t['name']: t for t in t2}
g1 = T['blk.1.ffn_gate_exps.weight']['offset']      # a GT1_XS block
tb = T['per_layer_token_embd.weight']['offset']       # a GT1_E128 row


def kv_value_at(key):
    i = raw.index(struct.pack('<Q', len(key)) + key.encode())
    return i + 8 + len(key) + 4


def info_at(name):                                     # offset of the tensor's type field in the table
    i = raw.index(struct.pack('<Q', len(name)) + name.encode())
    nd, = struct.unpack_from('<I', raw, i + 8 + len(name))
    return i + 8 + len(name) + 4 + 8 * nd


cases = [
    ('d_negative', g1 + 1, [0xBC], 'L-8b rule 1'),
    ('d_infinite', g1 + 1, [0x7C], 'L-8b rule 1'),
    ('reserved_zero', g1 + 2, [1], 'L-8b rule 2'),
    ('ls_minus_128', g1 + 4, [0x80], 'L-8b rule 3'),
    ('pt5_no_code', g1 + 12, [0x7A], 'L-8b rule 4'),
    ('pt5_no_code_high', g1 + 12, [0x86], 'L-8b rule 4'),
    ('padding_xs', g1 + 12 + 51, [2], 'L-8b rule 5'),
    ('padding_e128', tb + 6 + 25, [14], 'L-8b rule 5'),
    ('law_edition', kv_value_at('datum.gt.law_edition'), [2], 'datum.gt.law_edition is not 3'),
    ('hadamard_block', kv_value_at('datum.gt.hadamard_block'), [32], 'datum.gt.hadamard_block is not 64'),
    ('outside_experts', info_at('blk.0.ffn_gate_inp_shexp.weight'), [0xE9, 0x03], 'outside the routed experts'),
    ('alignment', info_at('per_layer_token_embd.weight') + 4, [raw[info_at('per_layer_token_embd.weight') + 4] + 2], 'multiple of 4 bytes'),
]
with open(os.path.join(out, 'tiny_gt.refuse'), 'w') as f:
    for name, off, b, want in cases:
        f.write(f"{name} {off} {','.join(str(x) for x in b)} {want}\n")
_, t4, _ = G.read(os.path.join(out, 'tiny_gt_e4.gguf'))
t4 = {t['name']: t for t in t4}['per_layer_token_embd.weight']['offset']     # a GT4_E128 row
r4 = open(os.path.join(out, 'tiny_gt_e4.gguf'), 'rb').read()
with open(os.path.join(out, 'tiny_gt_e4.refuse'), 'w') as f:
    f.write(f"nibble_no_code {t4 + 8} {r4[t4 + 8] & 0xF0} L-8b rule 6\n")
    f.write(f"nibble_no_code_high {t4 + 71} {r4[t4 + 71] & 0x0F} L-8b rule 6\n")
    f.write(f"reserved_zero_e4 {t4 + 2} 1 L-8b rule 2\n")
print('wrote', out)
