#!/usr/bin/env python3
"""Witness of L-7 sampling (edition 3.2, draft): a second implementation of df_sample, written from the law's
words, run on the logits m2 wrote with --logits and compared with the picks it printed.
usage: check_sample.py M2_LOG LOGITS.bin VOCAB SEED TEMP TOP_K TOP_P DRAWS     (pip install numpy)
M2_LOG holds m2's "pos P token T -> sample ID" lines; LOGITS.bin every fed position's binary32 logits, in order.
binary32 +, -, *, / are numpy's (one rounding each); fma is exact in fractions, then one rounding."""
import sys
from fractions import Fraction
import numpy as np

f32 = np.float32
M64 = (1 << 64) - 1


def r32(q):
    """a rational to the nearest binary32 (ties to even); normal range only, which exp's arguments keep to"""
    if q == 0: return f32(0.0)
    s, m = (-1, -q) if q < 0 else (1, q)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if Fraction(2) ** e > m: e -= 1
    v = m * Fraction(2) ** (23 - e)
    n = v.numerator // v.denominator
    rem = v - n
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n & 1): n += 1
    return f32(s * float(Fraction(n) * Fraction(2) ** (e - 23)))


def fma(a, b, c): return r32(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def h(x): return f32(float.fromhex(x))


def exp1(x):
    """L-6 exp, step by step"""
    if not x > f32(-104.0): return f32(0.0)
    if x >= f32(89.0): return f32(np.inf)
    kf = np.rint(f32(x * h("0x1.715476p+0")))
    r = fma(kf, h("-0x1.63p-1"), x)
    r = fma(kf, h("0x1.bd0106p-13"), r)
    p = h("0x1.a0d2cep-13")
    for c in ("0x1.6e879cp-10", "0x1.111210p-7", "0x1.555382p-5", "0x1.555554p-3", "0x1p-1"):
        p = fma(p, r, h(c))
    p = fma(p, f32(r * r), r)
    p = f32(p + f32(1.0))
    k = int(kf); k1 = ((k + 256) >> 1) - 128; k2 = k - k1
    return f32(f32(p * f32(2.0 ** k1)) * f32(2.0 ** k2))


def counter(seed, i):
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def sample(lg, seed, temp, top_k, top_p, pos):
    order = sorted(range(len(lg)), key=lambda j: (-float(lg[j]), j))[:top_k]     # L-7: larger first, then lower id
    w = []
    for j in order:
        e = exp1(f32(f32(lg[j] - lg[order[0]]) / temp))
        w.append(1 << 24 if e >= 1 else int(f32(e * f32(2.0 ** 24))))
    keep, m = 0, 0
    while keep * 1000000 < top_p * sum(w): keep += w[m]; m += 1
    u = ((counter(seed, pos) >> 32) * keep) >> 32
    for j, wi in zip(order, w):
        if u < wi: return j
        u -= wi


def main():
    log, lbin, V, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    temp = f32(f32(round(float(sys.argv[5]) * 1e6)) / f32(1e6))
    top_k, top_p = int(sys.argv[6]), round(float(sys.argv[7]) * 1e6)
    rows = np.fromfile(lbin, dtype="<f4").reshape(-1, V)
    picks = [(int(t[1]), int(t[6])) for t in (l.split() for l in open(log)) if t[:1] == ["pos"] and t[5] == "sample"]
    if len(picks) != int(sys.argv[8]): sys.exit(f"{len(picks)} sample lines in {log}, expected {sys.argv[8]}")
    for pos, got in picks:
        want = sample(rows[pos], seed, temp, top_k, top_p, pos + 1)
        if want != got: sys.exit(f"position {pos}: m2 drew {got}, the law gives {want}")
    print(f"{len(picks)} draws equal the law's")


main()
