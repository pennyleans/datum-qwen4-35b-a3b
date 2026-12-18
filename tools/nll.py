#!/usr/bin/env python3
"""Score next-token logits against the text itself.
usage: nll.py [--save DIR] IDS VOCAB A [B ...]
IDS is the token file the logits were made from; row t of a logits file is the distribution of token t + 1.
A file with one id per line (fixtures/p1.ids) is one text. A file with several ids on a line holds one text
per line, each from position 0 (m3 --seqs): the rows come text after text, and a text's last row, which has
no next token, is skipped.
For each file: mean negative log-likelihood of the token that actually follows (nats), its perplexity, and
how often the top token is that token. For every file after the first: the paired difference of the
mean against the first file, with its standard error. Unlike cmp_logits.py this has a ground truth.
A logits file is read row by row, so it may be a pipe (m2 --logits FIFO) and never sit on disk.
--save DIR writes each file's per-position scores to DIR/NAME.npz; an argument ending in .npz is read back
as scores, so runs made at different times compare without their logits."""
import os, sys
import numpy as np

args = sys.argv[1:]
save = None
if args[:1] == ["--save"]:
    save = args[1]; args = args[2:]
    os.makedirs(save, exist_ok=True)
lines = [l.split() for l in open(args[0])]
lines = [l for l in lines if l]
texts = [np.array(l, dtype=np.int64) for l in lines] if any(len(l) > 1 for l in lines) else [np.array(sum(lines, []), dtype=np.int64)]
ids = np.concatenate(texts)
v = int(args[1])
if ids.min() < 0 or ids.max() >= v:
    sys.exit("refused: the ids do not fit the vocabulary")


def score(path):
    if path.endswith(".npz"):
        z = np.load(path)
        return z["nll"], z["hit"]
    nll, hit = [], []
    with open(path, "rb") as f:
        for k, q in enumerate(texts):
            for t in range(q.size - 1 if k == len(texts) - 1 else q.size):
                b = f.read(4 * v)
                if not b and len(texts) == 1: break
                if len(b) != 4 * v:
                    sys.exit(f"refused: {path} ends inside a row of vocab {v}" if b else f"refused: {path} ends at text {k + 1}, row {t}")
                if t == q.size - 1: continue        # a text's last row: no next token in that text
                z = np.frombuffer(b, np.float32).astype(np.float64)
                if not np.isfinite(z).all():
                    sys.exit(f"refused: a non-finite logit in {path} at text {k + 1}, position {t}")
                m = z.max()
                nll.append(m + np.log(np.exp(z - m).sum()) - z[q[t + 1]])
                hit.append(z.argmax() == q[t + 1])
        while f.read(1 << 20): pass         # the last row has no next token; let a pipe's writer finish
    if not nll: sys.exit(f"refused: {path} has no rows")
    return np.array(nll), np.array(hit, bool)


base = None
for path in args[2:]:
    nll, hit = score(path)
    n = nll.size
    if save and not path.endswith(".npz"):
        np.savez(os.path.join(save, os.path.basename(path) + ".npz"), nll=nll, hit=hit)
    line = f"{path}: positions {n}, mean NLL {nll.mean():.4f} nats, perplexity {np.exp(nll.mean()):.3f}, top token right at {int(hit.sum())} of {n}"
    if base is None:
        base = nll
    elif base.size == n:
        d = nll - base
        line += f"; against the first file {d.mean():+.4f} nats (standard error {d.std(ddof=1) / np.sqrt(n):.4f})"
    print(line)
