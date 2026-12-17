#!/usr/bin/env python3
"""MTP fixture for machines without the model (GRAPH.md "MTP block"; spec 7.3).
Writes OUT/tiny_mtp.gguf, a file that goes in front of fixtures/tiny.gguf in a file set (the set's first
file wins a key or a tensor name, df_gguf.h). It makes the set's block_count one more and sets
nextn_predict_layers to 1, so layer index 8 is the MTP block: a byte-equal copy of the QSA layer blk.3
under the name blk.8, and the nextn tensors (eh_proj, enorm, hnorm and the head mixer) from a fixed seed,
in binary32.
usage: make_tiny_mtp.py OUT_DIR [TINY.gguf]    (numpy only)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite as G

out = sys.argv[1]
tiny = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fixtures', 'tiny.gguf')
kvs, tens, _ = G.read(tiny)
kv = {k: v for k, t, v in kvs}
A = 'qwen4exp'
E, HC, LR, NL = kv[f'{A}.embedding_length'], kv[f'{A}.hyper_connection.count'], kv[f'{A}.hyper_connection.low_rank'], kv[f'{A}.block_count']
SRC = 3                                                    # a QSA layer of tiny.gguf
rng = np.random.default_rng(40)


def f32(*shape, sd=1.0, mean=0.0):
    return (mean + sd * rng.standard_normal(shape)).astype('<f4').tobytes()


w = G.Writer(os.path.join(out, 'tiny_mtp.gguf'))
w.kv(f'{A}.block_count', G.U32, NL + 1)
w.kv(f'{A}.nextn_predict_layers', G.U32, 1)
with open(tiny, 'rb') as f:
    for t in tens:
        p = f'blk.{SRC}.'
        if not t['name'].startswith(p): continue
        f.seek(t['offset'])
        w.tensor(f'blk.{NL}.' + t['name'][len(p):], t['ne'], t['type'], f.read(t['bytes']))
w.tensor(f'blk.{NL}.nextn.eh_proj.weight', [2 * E, E], 0, f32(E, 2 * E, sd=(2 * E) ** -0.5))
w.tensor(f'blk.{NL}.nextn.enorm.weight', [E], 0, f32(E, sd=0.05, mean=1.0))
w.tensor(f'blk.{NL}.nextn.hnorm.weight', [HC * E], 0, f32(HC * E, sd=0.05, mean=1.0))
w.tensor(f'blk.{NL}.nextn.hc_head_norm.weight', [HC * E], 0, f32(HC * E, sd=0.05, mean=1.0))
w.tensor(f'blk.{NL}.nextn.hc_head_down.weight', [HC * E, LR], 0, f32(LR, HC * E, sd=(HC * E) ** -0.5))
w.tensor(f'blk.{NL}.nextn.hc_head_up.weight', [LR, HC * E], 0, f32(HC * E, LR, sd=LR ** -0.5))
w.close()
