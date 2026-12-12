#!/usr/bin/env python3
"""Score next-token logits against the text itself.
usage: nll.py IDS VOCAB A.bin [B.bin ...]
IDS is the token file the logits were made from; row t of a logits file is the distribution of token t + 1.
For each file: mean negative log-likelihood of the token that actually follows (nats), its perplexity, and
how often the top token is that token. For every file after the first: the paired difference of the
mean against the first file, with its standard error. Unlike cmp_logits.py this has a ground truth."""
import sys
import numpy as np

ids = np.array(open(sys.argv[1]).read().split(), dtype=np.int64)
v = int(sys.argv[2])
base = None
for path in sys.argv[3:]:
    a = np.memmap(path, np.float32, "r")
    if a.size == 0 or a.size % v:
        sys.exit(f"refused: {path} has {a.size} values, not a multiple of vocab {v}")
    a = a.reshape(-1, v)
    n = min(a.shape[0], ids.size - 1)
    if n < 1 or ids[: n + 1].max() >= v or ids.min() < 0:
        sys.exit(f"refused: {path} and the ids do not fit each other")
    nll = np.empty(n)
    hit = 0
    for t in range(n):
        z = a[t].astype(np.float64)
        if not np.isfinite(z).all():
            sys.exit(f"refused: a non-finite logit in {path} at position {t}")
        m = z.max()
        nll[t] = m + np.log(np.exp(z - m).sum()) - z[ids[t + 1]]
        hit += int(z.argmax() == ids[t + 1])
    line = f"{path}: positions {n}, mean NLL {nll.mean():.4f} nats, perplexity {np.exp(nll.mean()):.3f}, top token right at {hit} of {n}"
    if base is None:
        base = nll
    elif base.size == n:
        d = nll - base
        line += f"; against the first file {d.mean():+.4f} nats (standard error {d.std(ddof=1) / np.sqrt(n):.4f})"
    print(line)
