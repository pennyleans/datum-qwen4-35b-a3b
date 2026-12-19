"""Compare two image-row files ("n_tokens n_embd" line, then binary32 rows): vis.c against tools/stock_vis.cpp.
usage: python3 tools/cmp_vis.py OURS.dat STOCK.dat
Prints the largest absolute difference, the relative L2 error of the whole, and the lowest cosine of a row."""
import sys

import numpy as np


def load(p):
    b = open(p, "rb").read()
    i = b.index(b"\n")
    n, e = map(int, b[:i].split())
    return np.frombuffer(b[i + 1:], dtype="<f4").reshape(n, e)


a, s = load(sys.argv[1]), load(sys.argv[2])
if a.shape != s.shape:
    print(f"FAIL: shapes {a.shape} and {s.shape}")
    sys.exit(1)
a64, s64 = a.astype(np.float64), s.astype(np.float64)
rel = np.linalg.norm(a64 - s64) / np.linalg.norm(s64)
cos = (a64 * s64).sum(1) / (np.linalg.norm(a64, axis=1) * np.linalg.norm(s64, axis=1))
print(f"rows {a.shape[0]} of {a.shape[1]}: max |diff| {np.abs(a64 - s64).max():.4g}, relative L2 {rel:.4g}, "
      f"lowest row cosine {cos.min():.6f}, max |stock| {np.abs(s64).max():.4g}")
