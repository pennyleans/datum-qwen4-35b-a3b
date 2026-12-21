#!/usr/bin/env python3
"""Read src/route_probe.c outputs.

  route_stats.py score [--split N] BASE.score OTHER.score [OTHER.score ...]
      Each against BASE, paired position by position (the same texts): mean NLL difference (OTHER minus
      BASE) with its standard error clustered by text, the same on the odd and the even texts alone, the
      hit rate difference, and how many positions and texts change their pick. --split N: also for texts
      0 .. N-1 and N on alone (held-out text first, then code).
  route_stats.py census A.census [B.census]
      Per layer for A: the mean probability mass of its top 8, of ranks 9 to 12 and 13 to 16, and the
      median gap between ranks 8 and 9. With B (the same texts): how much of B's top 8 lies in A's top 8,
      12 and 16, by count and by B's probability mass.
Needs numpy."""
import sys
import numpy as np


def read_score(path):
    a = np.loadtxt(path, dtype=np.float64, ndmin=2)
    return a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2], a[:, 3].astype(np.int64), a[:, 4].astype(np.int64)


def clustered(d, text):
    ids, inv = np.unique(text, return_inverse=True)
    s = np.bincount(inv, weights=d); n = np.bincount(inv).astype(np.float64)
    mean = s.sum() / n.sum()
    r = s - n * mean                                  # each text's sum of residuals
    k = len(ids)
    se = np.sqrt(k / (k - 1) * (r ** 2).sum()) / n.sum() if k > 1 else float("nan")
    return mean, se


def score(base, others, split=None):
    if split is None: return score1(base, others, None)
    for name, sel in (("all", None), (f"texts 0..{split - 1}", lambda t: t < split), (f"texts {split}..", lambda t: t >= split)):
        print(f"-- {name}"); score1(base, others, sel)


def score1(base, others, sel):
    t0, p0, n0, h0, k0 = read_score(base)
    keep = sel(t0) if sel else np.ones(len(t0), bool)
    t0, p0, n0, h0, k0 = t0[keep], p0[keep], n0[keep], h0[keep], k0[keep]
    print(f"base {base}: {len(n0)} positions, {len(np.unique(t0))} texts, mean nll {n0.mean():.6f}, hit {h0.mean():.4f}")
    for o in others:
        t, p, n, h, k = read_score(o)
        keep = sel(t) if sel else np.ones(len(t), bool)
        t, p, n, h, k = t[keep], p[keep], n[keep], h[keep], k[keep]
        if not (np.array_equal(t, t0) and np.array_equal(p, p0)): raise SystemExit(f"refused: {o} scores other positions")
        d = n - n0
        m, se = clustered(d, t)
        odd, even = t % 2 == 1, t % 2 == 0
        mo, so = clustered(d[odd], t[odd]); me, sv = clustered(d[even], t[even])
        moved = k != k0
        print(f"{o}: nll {n.mean():.6f}  delta {m:+.6f} (SE {se:.6f}, z {m / se:+.1f})  odd {mo:+.6f} ({so:.6f})  even {me:+.6f} ({sv:.6f})  "
              f"hit {h.mean() - h0.mean():+.4f}  picks moved {moved.mean():.4f} of positions, {len(np.unique(t[moved]))} of {len(np.unique(t))} texts")


def read_census(path):
    with open(path, "rb") as f:
        head = f.readline().split()
        if head[0] != b"ROUTE1": raise SystemExit(f"refused: {path} is not a census")
        L, NE, K = int(head[1]), int(head[2]), int(head[3])
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    rec = raw.reshape(-1, L, K * 5)
    ids = rec[:, :, :K].astype(np.int64)
    pr = rec[:, :, K:].copy().view("<f4").reshape(-1, L, K).astype(np.float64)
    return ids, pr


def census(a, b=None):
    ia, pa = read_census(a)
    P, L, K = pa.shape
    print(f"{a}: {P} positions, {L} layers")
    ib = pb = None
    if b:
        ib, pb = read_census(b)
        if ib.shape != ia.shape: raise SystemExit("refused: the censuses hold other positions")
    print("layer  top8   r9-12  r13-16  gap8-9" + ("   recall8 n/mass   in12 n/mass   in16 n/mass" if b else ""))
    for l in range(L):
        p = pa[:, l]
        line = f"{l:5d}  {p[:, :8].sum(1).mean():.3f}  {p[:, 8:12].sum(1).mean():.3f}  {p[:, 12:16].sum(1).mean():.3f}  {np.median(p[:, 7] - p[:, 8]):.4f}"
        if b:
            for top in (8, 12, 16):
                inn = (ib[:, l, :8, None] == ia[:, l, None, :top]).any(2)
                w = pb[:, l, :8]
                line += f"   {inn.mean():.3f}/{(w * inn).sum() / w.sum():.3f}"
        print(line)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:2] and a[0] == "score" and a[1] == "--split" and len(a) >= 5: score(a[3], a[4:], int(a[2]))
    elif a[:1] == ["score"] and len(a) >= 3: score(a[1], a[2:])
    elif a[:1] == ["census"] and len(a) in (2, 3): census(*a[1:])
    else: raise SystemExit(__doc__)
