#!/usr/bin/env python3
"""Witness check: the C block decoders against gguf-py's reader (pip install gguf numpy).
usage: check_decode.py FIXTURE_DIR DUMP_DECODE_BINARY"""
import subprocess, sys, tempfile, os
import numpy as np
from gguf import quants, GGMLQuantizationType as T

fx, tool = sys.argv[1], sys.argv[2]
ok = True
for name, kind, qt in [("blk_0_ffn_up_exps_e7.iq4_xs", "iq4_xs", T.IQ4_XS), ("blk_0_ffn_down_exps_e7.q4_k", "q4_k", T.Q4_K)]:
    raw = np.fromfile(os.path.join(fx, name), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "w.f32")
        subprocess.run([tool, kind, os.path.join(fx, name), out], check=True)
        mine = np.fromfile(out, dtype=np.float32)
    ref = quants.dequantize(raw, qt).astype(np.float32).ravel()
    same = int((mine.view(np.uint32) == ref.view(np.uint32)).sum())
    ulp = np.abs(mine.view(np.int32).astype(np.int64) - ref.view(np.int32).astype(np.int64)).max()
    print(f"{kind}: {mine.size} weights, {same} bit-equal to gguf-py, largest gap {ulp} ulp")
    # IQ4_XS has the same operation order in both readers. Q4_K differs by design:
    # the law fuses d*sc*q - dmin*m into one rounding, gguf-py rounds twice.
    ok &= (same == mine.size) if kind == "iq4_xs" else (ulp <= 1)
sys.exit(0 if ok else 1)
