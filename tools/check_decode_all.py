#!/usr/bin/env python3
"""Witness check of every weight decoder against gguf-py, on random blocks with sane scales.
usage: check_decode_all.py DUMP_MATH_BINARY [BLOCKS]     (pip install gguf numpy, or PYTHONPATH=<llama.cpp>/gguf-py)"""
import os, subprocess, sys, tempfile
import numpy as np
from gguf import quants, GGMLQuantizationType as T

tool = sys.argv[1]
nb = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
rng = np.random.default_rng(3)
def half(x): return np.asarray(x, dtype=np.float16).view(np.uint8).reshape(-1, 2)
ok = True
for qt, n, size in [(T.Q8_0, 32, 34), (T.Q4_K, 256, 144), (T.Q5_K, 256, 176), (T.Q6_K, 256, 210),
                    (T.IQ4_XS, 256, 136), (T.BF16, 256, 512), (T.F16, 256, 512)]:
    b = rng.integers(0, 256, (nb, size), dtype=np.uint8)
    u = rng.uniform(1e-4, 1e-2, nb)
    if qt == T.Q8_0: b[:, 0:2] = half(u)
    if qt in (T.Q4_K, T.Q5_K): b[:, 0:2] = half(u); b[:, 2:4] = half(u * 7.0)
    if qt == T.Q6_K: b[:, 208:210] = half(u)
    if qt == T.IQ4_XS: b[:, 0:2] = half(u)
    if qt == T.F16:      # keep finite: clear the exponent's top bit
        b[:, 1::2] &= 0xbf
    if qt == T.BF16:
        b[:, 1::2] &= 0xbf
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "in"), os.path.join(d, "out")
        b.tofile(src)
        subprocess.run([tool, "decode", str(int(qt)), str(n), src, out], check=True)
        mine = np.fromfile(out, dtype=np.float32)
    ref = quants.dequantize(b, qt).astype(np.float32).ravel()
    same = int((mine.view(np.uint32) == ref.view(np.uint32)).sum())
    print(f"{qt.name}: {mine.size} weights, {same} bit-equal to gguf-py")
    ok &= same == mine.size == ref.size
sys.exit(0 if ok else 1)
