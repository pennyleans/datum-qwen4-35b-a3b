"""What tolerance checks say about two logits files, beside the exact check (byte-equal rows).
usage: python3 tools/fault_tol.py VOCAB GOOD.logits FAULT.logits [LABEL]   (rows of VOCAB binary32, one per position)
Prints one line per verdict. KL(good || fault) uses the softmax of each row in binary64."""
import sys
import numpy as np

V = int(sys.argv[1]); a = np.fromfile(sys.argv[2], dtype="<f4"); b = np.fromfile(sys.argv[3], dtype="<f4")
label = sys.argv[4] if len(sys.argv) > 4 else sys.argv[3]
assert a.size == b.size and a.size % V == 0, "logits files differ in size or are not rows of VOCAB"
a = a.reshape(-1, V); b = b.reshape(-1, V); P = a.shape[0]
same = np.all(a.view("<u4") == b.view("<u4"), axis=1)
first = int(np.argmin(same)) if not same.all() else -1
d = np.abs(a.astype(np.float64) - b.astype(np.float64))
rel = np.sqrt((d ** 2).sum(1)) / np.sqrt((a.astype(np.float64) ** 2).sum(1))
top = a.argmax(1) == b.argmax(1)
def lsm(x):
    x = x.astype(np.float64); m = x.max(1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
la, lb = lsm(a), lsm(b)
kl = (np.exp(la) * (la - lb)).sum(1)
def close(rt, at): return bool(np.all(d <= at + rt * np.abs(b.astype(np.float64))))
print(f"{label}: {P} positions; byte-equal rows {int(same.sum())}; first row that differs {first}")
print(f"{label}: exact check (Datum): {'PASS' if first < 0 else 'FAIL, names position %d' % first}")
print(f"{label}: top-1 agree at {int(top.sum())} of {P}: {'PASS' if top.all() else 'FAIL'}")
print(f"{label}: allclose rtol 1e-2 atol 1e-2: {'PASS' if close(1e-2, 1e-2) else 'FAIL'}; rtol 1e-3 atol 1e-3: {'PASS' if close(1e-3, 1e-3) else 'FAIL'}; rtol 1e-5 atol 1e-6: {'PASS' if close(1e-5, 1e-6) else 'FAIL'}")
print(f"{label}: max abs gap {d.max():.3e}; relative rms gap median {np.median(rel):.3e} max {rel.max():.3e}")
print(f"{label}: KL(good||fault) mean {kl.mean():.3e} max {kl.max():.3e} (compare stock's own Mean KLD, one token a decode against one batch)")
