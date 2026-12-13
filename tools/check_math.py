#!/usr/bin/env python3
"""Witness check of the pinned elementwise functions (LAW.md L-6) against mpmath at 400 bits.
sin and cos must be the correctly rounded binary32 values; the others must stay inside their bounds.
usage: check_math.py DUMP_MATH_BINARY [full]     (pip install mpmath numpy; "full" runs the long input set)"""
import random, struct, subprocess, sys
import mpmath
import numpy as np
from mpmath import mpf

mpmath.mp.prec = 400
tool, full = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "full"
random.seed(7)
def f2u(f): return struct.unpack('<I', struct.pack('<f', f))[0]
def u2f(u): return struct.unpack('<f', struct.pack('<I', u))[0]

def split(v):
    """exponent e (clamped to the subnormal range) and v scaled so that one unit is one ulp"""
    e = max(mpmath.frexp(abs(v))[1] - 1, -126)
    return e, abs(v) * mpf(2) ** (23 - e)

def r32(v):
    """mpf to binary32 bits, round to nearest even, subnormals kept"""
    if v == 0: return 0
    sgn = 0x80000000 if v < 0 else 0
    e, q = split(v)
    fl = int(mpmath.floor(q)); fr = q - fl
    if fr > 0.5 or (fr == 0.5 and (fl & 1)): fl += 1
    if fl == 1 << 24: fl >>= 1; e += 1
    if fl < 1 << 23: return sgn | fl
    return sgn | ((e + 127) << 23) | (fl & 0x7fffff)

def ulps(got_bits, v):
    """distance of a binary32 result from the true value, in ulps of the true value"""
    if v == 0: return 0.0 if (got_bits & 0x7fffffff) == 0 else float('inf')
    e, _ = split(v)
    return float(abs(mpf(u2f(got_bits)) - v) * mpf(2) ** (23 - e))

def run(fn, us):
    out = subprocess.run([tool, fn], input='\n'.join('%08x' % u for u in us) + '\n', capture_output=True, text=True, check=True).stdout
    return [tuple(int(p, 16) if i != 1 else int(p) for i, p in enumerate(l.split())) for l in out.splitlines()]

ok = True

# sin, cos
us = set()
for _ in range(60000 if full else 8000):
    us.add((random.getrandbits(1) << 31) | (random.randint(127 - 45, 127 + 31) << 23) | random.getrandbits(23))
for k in range(1, 40000 if full else 4000):                 # floats next to multiples of pi/2
    u = f2u(float(k * mpmath.pi / 2))
    us.update((u - 1, u, u + 1))
for _ in range(3000 if full else 300):
    v = float(random.randint(1, 2 ** 33) * mpmath.pi / 2)
    if v < 2.0 ** 32: us.add(f2u(v))
step = np.float32(struct.unpack('<f', struct.pack('<I', 0x3f1ab32b))[0])   # the pinned RoPE base step
for pos in list(range(0, 3000 if full else 300)) + [65535, 131071, 262143, 262144, 1000003]:
    th = np.float32(pos)
    for _ in range(32):
        us.add(f2u(float(th))); th = np.float32(th * step)
us.update((0, 0x80000000, 1, 0x00800000, 0x3f800000, 0x4f7fffff, 0x4f800000, 0x7f800000, 0x7fc00000, f2u(2.0 ** -40), f2u(2.0 ** -40) - 1))
us = sorted(us)
bad = refused = 0
for u, r, s, c in run('sincos', us):
    x = u2f(u)
    if x != x or abs(x) >= 2.0 ** 32:
        refused += 1; bad += r == 0; continue
    es = u if x == 0 else r32(mpmath.sin(mpf(x)))
    bad += r != 0 or s != es or c != r32(mpmath.cos(mpf(x)))
print(f"sin, cos: {len(us)} inputs, {bad} wrong, {refused} refused as outside the domain")
ok &= bad == 0

# the bounded functions
def rand_in(lo, hi, n): return [f2u(float(np.float32(random.uniform(lo, hi)))) for _ in range(n)]
def rand_exp(emin, emax, n, sign=False):
    return [((random.getrandbits(1) << 31) if sign else 0) | (random.randint(127 + emin, 127 + emax) << 23) | random.getrandbits(23) for _ in range(n)]
n = 100000 if full else 10000
cases = [
    ("log1p", rand_in(0.0, 1.0, n) + rand_exp(-40, -1, n) + [0, 0x3f800000], lambda x: mpmath.log1p(x), 1.0),
    ("softplus", rand_in(-40.0, 40.0, n) + rand_exp(-30, 5, n, True), lambda x: mpmath.log1p(mpmath.exp(x)), 2.0),
    ("sigmoid", rand_in(-80.0, 80.0, n) + rand_exp(-30, 6, n, True), lambda x: 1 / (1 + mpmath.exp(-x)), 3.0),
    ("silu", rand_in(-80.0, 80.0, n) + rand_exp(-30, 6, n, True), lambda x: x / (1 + mpmath.exp(-x)), 3.0),
]
for fn, us, ref, bound in cases:
    us = [u for u in us if abs(u2f(u)) <= 80.0]
    worst = max(ulps(y, ref(mpf(u2f(u)))) for u, _, y, _ in run(fn, us))
    print(f"{fn}: {len(us)} inputs, worst {worst:.3f} ulp (bound {bound})")
    ok &= worst <= bound
sys.exit(0 if ok else 1)
