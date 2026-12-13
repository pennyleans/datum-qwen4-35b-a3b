#!/usr/bin/env python3
"""Compare two files of binary32 logits, position by position.
usage: cmp_logits.py A.bin B.bin VOCAB [TOL]
Prints the worst relative rms gap, the worst absolute gap, how many positions agree on the argmax,
the KL divergence of the next-token distributions and a line per position whose top token moved.
With TOL, exit status 1 when the worst relative rms gap exceeds it."""
import os
import sys
import numpy as np

v = int(sys.argv[3])
na, nb = os.path.getsize(sys.argv[1]), os.path.getsize(sys.argv[2])
if na != nb or na % (4 * v):
    sys.exit(f"refused: sizes {na // 4} and {nb // 4} with vocab {v}")
if na == 0:
    sys.exit("refused: an empty file or a non-finite value in the logits")
a = np.memmap(sys.argv[1], np.float32, "r")
b = np.memmap(sys.argv[2], np.float32, "r")
a = a.reshape(-1, v)
b = b.reshape(-1, v)
n = a.shape[0]
# How far the two next-token distributions are apart (B is the reference): KL(B || A) in nats, and for the
# positions whose top token moved, the probability B gave its own top token and the one A picked.
def logp(z):
    z = z - z.max()
    return z - np.log(np.exp(z).sum())
rel, gap, kl, moved = np.empty(n), np.empty(n), np.empty(n), []
for i in range(n):      # a row at a time: the files do not have to fit in memory
    x, y = a[i].astype(np.float64), b[i].astype(np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        sys.exit("refused: an empty file or a non-finite value in the logits")
    with np.errstate(divide="ignore", invalid="ignore"):
        rel[i] = np.sqrt(((x - y) ** 2).sum() / (y ** 2).sum())
    gap[i] = np.abs(x - y).max()
    la, lb = logp(x), logp(y)
    kl[i] = (np.exp(lb) * (lb - la)).sum()
    ta, tb = int(x.argmax()), int(y.argmax())
    if ta != tb:
        moved.append(f"  moved at {i}: B picks {tb} (p {np.exp(lb[tb]):.3f}), A picks {ta} (B gave it p {np.exp(lb[ta]):.3f})")
w = int(rel.argmax())
print(f"positions {n}, worst rel rms {rel.max():.3e} at {w}, worst abs gap {gap.max():.3e}, "
      f"median rel rms {np.median(rel):.3e}, argmax equal {n - len(moved)} of {n}")
print(f"KL(B||A) mean {kl.mean():.3e}, median {np.median(kl):.3e}, worst {kl.max():.3e} at {int(kl.argmax())}")
for line in moved:
    print(line)
if not np.isfinite(rel).all():
    sys.exit("refused: the relative gap is not finite (a reference position of all zeros)")
if len(sys.argv) > 4 and not rel.max() <= float(sys.argv[4]):
    sys.exit(1)
