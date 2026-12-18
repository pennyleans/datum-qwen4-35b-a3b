#!/usr/bin/env python3
"""Edition 3 block codec (LAW.md L-2b, L-5b) in numpy: PT5 packing, the four block layouts, decoding with
the law's binary32 steps, the H_64 transform, and a round-to-nearest quantizer with least-squares scales.
The converter (tools/quant_gt.py) adds error feedback on top; this module only maps numbers to bytes.

Layouts per block: GT1_XS 64 B (d, reserved_zero, ls[8], qs[52]); GT2_XS 116 B (d, reserved_zero, ls[8],
lo[52], hi[52]); GT1_E128 32 B (d, ls[4], qs[26]); GT2_E128 60 B (d, reserved_zero, ls[4], lo[26], hi[26]);
GT4_E128 72 B (d, reserved_zero, ls[4], qs[64]: weight j is nibble u - 8, low for even j, high for odd)."""
import numpy as np

GT1_XS, GT2_XS, GT1_E128, GT2_E128, GT4_E128 = 1001, 1002, 1003, 1004, 1005
N = {GT1_XS: 256, GT2_XS: 256, GT1_E128: 128, GT2_E128: 128, GT4_E128: 128}          # weights per block
LEVELS = {GT1_XS: 1, GT2_XS: 4, GT1_E128: 1, GT2_E128: 4, GT4_E128: 7}             # largest |w|
BYTES = {GT1_XS: 64, GT2_XS: 116, GT1_E128: 32, GT2_E128: 60, GT4_E128: 72}
_P3 = np.array([1, 3, 9, 27, 81], np.int32)


def fwht64(x):
    """(1/8) H_64 on each run of 64 of the last axis, in binary32, stage by stage as df_fwht64_f32."""
    v = np.array(x, np.float32, copy=True)
    sh = v.shape
    v = v.reshape(-1, sh[-1] // 64, 64)
    s = 1
    while s < 64:
        v = v.reshape(v.shape[0], v.shape[1], 64 // (2 * s), 2, s)
        a, b = v[:, :, :, 0, :].copy(), v[:, :, :, 1, :].copy()
        v[:, :, :, 0, :] = a + b
        v[:, :, :, 1, :] = a - b
        v = v.reshape(v.shape[0], v.shape[1], 64)
        s *= 2
    return (v * np.float32(0.125)).reshape(sh)


def fwht64_f64(x):
    """The same transform in binary64, for the converter (outside the law)."""
    v = np.array(x, np.float64, copy=True)
    sh = v.shape
    v = v.reshape(-1, 64)
    h = 1
    while h < 64:
        v = v.reshape(-1, 64 // (2 * h), 2, h)
        a, b = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
        v[:, :, 0, :], v[:, :, 1, :] = a + b, a - b
        v = v.reshape(-1, 64)
        h *= 2
    return (v * 0.125).reshape(sh)


def pack_pt5(t):
    """trits [..., n] in {-1, 0, 1} -> PT5 bytes [..., ceil(n / 5)] (uint8), padding trits 0."""
    t = np.asarray(t, np.int32)
    n = t.shape[-1]; pad = (-n) % 5
    if pad: t = np.concatenate([t, np.zeros(t.shape[:-1] + (pad,), np.int32)], -1)
    b = (t.reshape(t.shape[:-1] + (-1, 5)) * _P3).sum(-1)
    return b.astype(np.int8).view(np.uint8)


def unpack_pt5(b, n):
    u = b.view(np.int8).astype(np.int32) + 121
    out = np.empty(b.shape + (5,), np.int32)
    for i in range(5): out[..., i] = u % 3 - 1; u //= 3
    return out.reshape(b.shape[:-1] + (-1,))[..., :n]


def split9(w):
    """w in -4 .. 4 -> (t_hi, t_lo) with w = 3 t_hi + t_lo, both balanced trits."""
    w = np.asarray(w, np.int32)
    lo = (w + 1) % 3 - 1
    return (w - lo) // 3, lo


def encode(ttype, d, ls, w):
    """d [nb] float16, ls [nb, n/32] int, w [nb, n] int in -LEVELS .. LEVELS -> bytes [nb, BYTES]."""
    nb, n = w.shape
    d = np.asarray(d, np.float16).view(np.uint8).reshape(nb, 2)
    ls = np.asarray(ls, np.int8).view(np.uint8).reshape(nb, n // 32)
    z2 = np.zeros((nb, 2), np.uint8)
    if LEVELS[ttype] == 1:
        planes = [pack_pt5(w)]
    elif LEVELS[ttype] == 7:
        u = (np.asarray(w, np.int32) + 8).astype(np.uint8)
        planes = [u[:, 0::2] | (u[:, 1::2] << 4)]
    else:
        hi, lo = split9(w); planes = [pack_pt5(lo), pack_pt5(hi)]
    parts = [d] + ([z2] if ttype != GT1_E128 else []) + [ls] + planes
    out = np.concatenate(parts, 1)
    assert out.shape[1] == BYTES[ttype]
    return np.ascontiguousarray(out)


def fields(ttype, blocks):
    """bytes [nb, BYTES] -> (d float32 [nb], ls int [nb, n/32], w int [nb, n])"""
    n = N[ttype]; g = n // 32; nq = (n + 4) // 5
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
    o = 2 if ttype == GT1_E128 else 4
    ls = blocks[:, o:o + g].view(np.int8).astype(np.int32)
    o += g
    if LEVELS[ttype] == 7:
        b = blocks[:, o:o + n // 2].astype(np.int32)
        return d, ls, np.stack([(b & 15) - 8, (b >> 4) - 8], -1).reshape(-1, n)
    w = unpack_pt5(blocks[:, o:o + nq], n)
    if LEVELS[ttype] == 4: w = w + 3 * unpack_pt5(blocks[:, o + nq:o + 2 * nq], n)
    return d, ls, w


def decode(ttype, blocks):
    """the law's decode: (d * ls) * w in binary32 -> float32 [nb, n]"""
    d, ls, w = fields(ttype, blocks)
    s = (d[:, None] * ls.astype(np.float32)).astype(np.float32)
    return (np.repeat(s, 32, 1) * w.astype(np.float32)).astype(np.float32)


def _snap(x, s, lv):
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(s > 0, np.rint(x / s), 0)
    return np.clip(t, -lv, lv)


def quantize(ttype, W, iters=4, imp=None):
    """Round to nearest with least-squares scales. W [nb, n] (rows of whole blocks, already rotated if the
    tensor is rotated); imp: optional per-weight importance [nb, n] (diagonal of a Hessian) for the scales.
    Returns (d float16 [nb], ls int8 [nb, n/32], w int [nb, n])."""
    W = np.asarray(W, np.float64)
    nb, n = W.shape; g = n // 32; lv = LEVELS[ttype]
    X = W.reshape(nb, g, 32)
    H = np.ones_like(X) if imp is None else np.asarray(imp, np.float64).reshape(nb, g, 32)
    # a scale per run: start from max |x| / lv, try a few shrinks, keep the best by weighted error
    amax = np.abs(X).max(-1)
    best_a = amax / lv; best_e = np.full((nb, g), np.inf)
    for f in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.42, 0.35):
        a = amax / lv * f
        for _ in range(iters):
            t = _snap(X, a[..., None], lv)
            num, den = (H * X * t).sum(-1), (H * t * t).sum(-1)
            a = np.where(den > 0, num / np.where(den > 0, den, 1), 0)
        t = _snap(X, a[..., None], lv)
        e = (H * (X - a[..., None] * t) ** 2).sum(-1)
        m = e < best_e; best_e[m] = e[m]; best_a[m] = a[m]
    a = np.abs(best_a)
    # d: one binary16 per block with every |ls| <= 127; then integer ls, then the trits again
    d = (a.max(-1) / 127).astype(np.float16)
    d = np.where(d.astype(np.float64) * 127 < a.max(-1) - 1e-30, np.nextafter(d, np.float16(np.inf)), d).astype(np.float16)
    df = d.astype(np.float32).astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        ls = np.where(df[:, None] > 0, np.rint(a / df[:, None]), 0)
    ls = np.clip(ls, 0, 127)
    s = (d.astype(np.float32)[:, None] * ls.astype(np.float32)).astype(np.float64)
    t = _snap(X, s[..., None], lv)
    return d, ls.astype(np.int8), t.reshape(nb, n).astype(np.int32)


def quantize_bytes(ttype, W, **kw):
    d, ls, w = quantize(ttype, W, **kw)
    return encode(ttype, d, ls, w)
