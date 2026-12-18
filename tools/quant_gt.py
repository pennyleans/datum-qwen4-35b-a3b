#!/usr/bin/env python3
"""Edition 3 converter (spec section 6), the slice gate G0 needs: routed experts of chosen layers and the
n-gram table. Outside the law (6.2 rule 1): binary64 is allowed and the output need not repeat across
machines; the files it writes are pinned by SHA-256 afterwards. numpy only.

  quant_gt.py layers --layers 0,1 --ids CALIB.ids --model PART1.gguf [--table TABLE.gguf_file]
                     --gtcal BUILD/gtcal --out DIR [--threads N] [--seq 2048] [--rev REV | --upstream DIR]
                     [--ptx PTX --batch B] [--group G] [--lite] [--polish SWEEPS] [--gate-up gt1|gt2|up2]
      For each group of G layers (the MTP block, layer n_layer, always alone): fetch the BF16 experts of the
      upstream checkpoint by HTTP range (no file on disk; --upstream reads a local copy), check each against
      the stock tensor of the same name (correlation > 0.98 per expert, else stop), gather rotated input and
      SwiGLU Grams from the stock model over CALIB.ids (one tap pass per group; --ptx taps on the card with
      gtcal tap-card in passes of B positions), quantize gate and up to GT1_XS (--gate-up gt2: both GT2_XS; up2: up
      alone GT2_XS) and down to GT2_XS with error
      feedback (GPTQ) and a discrete polish, and write DIR/blk.L.gt.gguf, an overlay that goes in front of the
      stock files, and DIR/blk.L.json. --lite also writes DIR/blk.L.down1.gguf, down as GT1_XS. A layer whose
      json exists is skipped, so a stopped run resumes. The next group's fetch runs beside this group's work.
      Memory: about 9 GB per layer of a group, and the next group's weights (about 5 GB a layer).
  quant_gt.py pack --model PART1.gguf --overlays DIR --out FILE [--lite] [--keep-gt2 0,1] [--stock gate_up:LAYERS]
                   [--stock down:LAYERS]
      One file from the stock file and the overlays: every routed expert tensor from DIR, the rest copied
      byte for byte. --lite takes down from blk.L.down1.gguf, except on the --keep-gt2 layers. --stock (any
      number of times) keeps the stock gate and up, or down, of LAYERS (a comma list of L or L-M, or all): a
      probe of where the loss lies. Down was fit on the stock gate and up, so the probe is the converter's own.
  quant_gt.py table --model PART1.gguf --table TABLE.gguf_file --out FILE [--type 1003|1004|1005] [--threads N] [--rows N]
      [--gtcal GTCAL]
      The n-gram table from its Q8_0 rows: rotate each run of 64 by H_64 and round to GT1_E128 (or GT2_E128, GT4_E128).
      With --gtcal the rows come from gtcal table (src/gtcal.c), the same bytes in C.

Every overlay carries datum.gt.law_edition 3, hadamard_block 64, routed_hadamard and engram_hadamard true,
and source_sha256 of PART1.gguf (--source-sha256 to skip hashing a file already hashed)."""
import argparse, concurrent.futures, errno, hashlib, json, os, subprocess, sys, time, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite as G
import gt_codec as C

REPO = "Qwen/Qwen4-35B-A3B"
HF = "https://huggingface.co/{repo}/resolve/{rev}/{path}"
TAU = 2048.0           # 6.1: shrinkage of a routed Gram toward the shared one
DAMP = 0.01            # 6.1: lambda = 0.01 mean(diag)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def blas():
    """numpy and its BLAS: another BLAS rounds the float steps differently, so the receipt names it"""
    try: b = np.show_config(mode="dicts")["Build Dependencies"]["blas"]; return f"numpy {np.__version__}, {b['name']} {b.get('version', '')}".strip()
    except Exception: return f"numpy {np.__version__}"


# ---- upstream BF16 by HTTP range (6.2 rule 3: nothing on disk) ----
def get(url, a=None, b=None, tries=6):
    for k in range(tries):
        try:
            rq = urllib.request.Request(url, headers={"User-Agent": "datum-quant-gt"})
            if a is not None: rq.add_header("Range", f"bytes={a}-{b}")
            with urllib.request.urlopen(rq, timeout=120) as r:
                data = r.read()
            if a is not None and len(data) != b - a + 1: raise IOError(f"short range {len(data)}")
            return data
        except Exception as e:
            if k == tries - 1: raise
            log(f"retry {k + 1}: {e}"); time.sleep(2 ** k)


class Upstream:
    def __init__(self, rev, root=None):
        self.rev, self.root = rev, root
        self.index = json.loads(self.get("model.safetensors.index.json"))["weight_map"]
        self.heads = {}

    def get(self, path, a=None, b=None):
        """bytes a..b (inclusive) of a checkpoint file, or all of it"""
        if self.root is None: return get(HF.format(repo=REPO, rev=self.rev, path=path), a, b)
        with open(os.path.join(self.root, path), "rb") as f:
            if a is None: return f.read()
            f.seek(a); return f.read(b - a + 1)

    def tensor(self, name):
        if name not in self.index: raise SystemExit(f"refused: the checkpoint has no tensor {name}")
        shard = self.index[name]
        if shard not in self.heads:
            n = int.from_bytes(self.get(shard, 0, 7), "little")
            self.heads[shard] = (8 + n, json.loads(self.get(shard, 8, 8 + n - 1)))
        base, h = self.heads[shard]
        t = h[name]
        if t["dtype"] != "BF16": raise SystemExit(f"refused: {name} is {t['dtype']}, not BF16")
        a, b = t["data_offsets"]
        buf = bytearray(b - a); step = 64 << 20
        for o in range(0, b - a, step):
            e = min(o + step, b - a)
            buf[o:e] = self.get(shard, base + a + o, base + a + e - 1)
        u = np.frombuffer(buf, np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(t["shape"])


# ---- the stock file ----
def header(path):
    kvs, ts, _ = G.read(path)
    return {k: v for k, _, v in kvs}, {t["name"]: t for t in ts}


def stock_rows(gtcal, name, files, rows_per_e, cols):
    """decoded stock tensor, [n_expert, rows_per_e, cols] float32, through gtcal decode"""
    p = subprocess.run([gtcal, "decode", name] + files, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(p.stdout, np.float32).reshape(-1, rows_per_e, cols)


def corr(a, b):
    """correlation of each expert's weights, one expert at a time"""
    out = np.empty(a.shape[0])
    for e in range(a.shape[0]):
        x = a[e].astype(np.float64).ravel(); y = b[e].astype(np.float64).ravel()
        x -= x.mean(); y -= y.mean()
        out[e] = (x @ y) / np.sqrt((x @ x) * (y @ y))
    return out


def up_names(l, n_layer):
    """upstream names of a layer's routed experts (llama.cpp 60caf033b, conversion/qwen.py: mtp.layers.0 is blk.n_layer)"""
    p = f"model.language_model.layers.{l}.mlp.experts." if l < n_layer else f"mtp.layers.{l - n_layer}.mlp.experts."
    return p + "gate_up_proj", p + "down_proj"


# ---- Grams from the stock model (6.1 pass 1, one pass for every listed layer) ----
def rot(x, dtype=np.float32):
    """(1/8) H_64 on runs of 64 of the last axis, binary64 arithmetic, in slices of the first axis"""
    x = np.asarray(x); out = np.empty(x.shape, dtype); k = max(1, (1 << 25) // max(1, x[0].size))
    for i in range(0, x.shape[0], k): out[i:i + k] = C.fwht64_f64(x[i:i + k])
    return out


def grams(args, layers):
    L = ",".join(map(str, layers))
    if args.ptx: cmd = [args.gtcal, "tap-card", L, str(args.seq), str(args.batch), args.ids, args.ptx] + args.files
    else: cmd = [args.gtcal, "tap", L, str(args.seq), str(args.threads), args.ids] + args.files
    log("taps:", " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 24)
    hd = p.stdout.readline().split()
    if hd[0] != b"GTCAL1": raise SystemExit("refused: gtcal header")
    E, F, U, nl = map(int, hd[1:5]); tl = list(map(int, hd[5:5 + nl]))
    if tl != sorted(layers): raise SystemExit("refused: gtcal layers")
    rec = E + U * (2 + F); per_tok = nl * rec
    S = {l: dict(sh=np.zeros((E, E), np.float64), gi=None, gm=None, n=None, N=0) for l in tl}
    NE = None; T = 8 * args.seq; seen = 0
    while True:
        raw = p.stdout.read(T * per_tok * 4)
        if not raw: break
        if len(raw) % (per_tok * 4): raise SystemExit("refused: a cut record from gtcal")
        R = np.frombuffer(raw, np.float32).reshape(-1, nl, rec)
        t = R.shape[0]; seen += t
        for j, l in enumerate(tl):
            s = S[l]
            X = rot(R[:, j, :E])
            P = R[:, j, E:].reshape(t, U, 2 + F)
            ids = P[:, :, 0].astype(np.int64).reshape(-1)
            Hm = rot(P[:, :, 2:]).reshape(t * U, F)
            if NE is None: NE = args.n_expert
            if s["gi"] is None:
                s["gi"] = np.zeros((NE, E, E), np.float32); s["gm"] = np.zeros((NE, F, F), np.float32); s["n"] = np.zeros(NE, np.int64)
            s["sh"] += (X.T @ X).astype(np.float64); s["N"] += t
            tok = np.repeat(np.arange(t), U)
            order = np.argsort(ids, kind="stable"); ids_s = ids[order]
            bounds = np.searchsorted(ids_s, np.arange(NE + 1))
            for e in range(NE):
                a, b = bounds[e], bounds[e + 1]
                if a == b: continue
                sel = order[a:b]
                Xe = X[tok[sel]]; He = Hm[sel]
                s["gi"][e] += Xe.T @ Xe; s["gm"][e] += He.T @ He; s["n"][e] += b - a
        log(f"grams: {seen} tokens")
    if p.wait() != 0: raise SystemExit("refused: gtcal failed")
    if not seen: raise SystemExit(f"refused: no calibration sequence of {args.seq} ids in {args.ids}")
    return S, (E, F, U)


def h_in(s, e):
    """6.1: shrink the routed mean Gram toward the shared mean Gram, n_e / (n_e + tau)"""
    n = float(s["n"][e]); sh = s["sh"] / max(s["N"], 1)
    if n == 0: return sh.copy()
    a = n / (n + TAU)
    return a * (s["gi"][e].astype(np.float64) / n) + (1 - a) * sh


def h_mid(s, e):
    """the SwiGLU Gram of expert e; for an expert no calibration token reached, the mean over every routed
    pair (an identity there has another scale, and weights the layer's error report toward that expert)"""
    n = float(s["n"][e])
    if n: return s["gm"][e].astype(np.float64) / n
    if "gm_mean" not in s: s["gm_mean"] = s["gm"].sum(0, dtype=np.float64) / max(int(s["n"].sum()), 1)
    return s["gm_mean"].copy()


# ---- GPTQ with the block layouts (6.1 pass 2, step 3) ----
def fit_scale(X, lv, iters=3):
    """X [..., 32] -> s [...]: the scale with the least squared error of s * round(x / s) clipped to +-lv.
    Ternary: exact, the best support is the k largest |x| for some k, with s their mean |x|.
    Nine levels: least squares from a few starts."""
    if lv == 1:
        a = -np.sort(-np.abs(X), -1)
        cs = np.cumsum(a, -1, dtype=np.float64)
        k = np.arange(1, X.shape[-1] + 1)
        kb = (cs * cs / k).argmax(-1)
        return (np.take_along_axis(cs, kb[..., None], -1)[..., 0] / (kb + 1)).astype(np.float32)
    amax = np.abs(X).max(-1)
    best_s = amax / lv; best_e = np.full(amax.shape, np.inf, np.float32)
    for f in (1.0, 0.85, 0.7, 0.6, 0.5, 0.42):
        s = amax / lv * f
        for _ in range(iters):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.clip(np.rint(np.where(s[..., None] > 0, X / s[..., None], 0)), -lv, lv)
            num, den = (X * t).sum(-1), (t * t).sum(-1)
            s = np.where(den > 0, num / np.where(den > 0, den, 1), 0).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.clip(np.rint(np.where(s[..., None] > 0, X / s[..., None], 0)), -lv, lv)
        err = ((X - s[..., None] * t) ** 2).sum(-1)
        m = err < best_e; best_e = np.where(m, err, best_e); best_s = np.where(m, s, best_s)
    return np.abs(best_s).astype(np.float32)


def chol_upper_inv(H):
    """upper Cholesky factor of H^-1 for each [C, C] in H (float64), with damping; float32 out"""
    H = H.copy()
    d = np.einsum("eii->ei", H)
    dead = d <= 0
    for e, i in zip(*np.nonzero(dead)): H[e, i, i] = 1.0
    lam = DAMP * np.einsum("eii->ei", H).mean(-1)
    for k in range(6):
        try:
            Hd = H + (lam * 10 ** k)[:, None, None] * np.eye(H.shape[-1])
            Hi = np.linalg.inv(Hd)
            Hi = 0.5 * (Hi + Hi.transpose(0, 2, 1))
            return np.linalg.cholesky(Hi).transpose(0, 2, 1).astype(np.float32), dead
        except np.linalg.LinAlgError:
            log(f"damping x{10 ** (k + 1)}")
    raise SystemExit("refused: a Hessian stays singular")


def gptq(W, Uc, dead, lv):
    """W [e, R, C] float32 rotated rows; Uc [e, C, C] upper factor of H^-1. Returns d f16 [e, R, C/256],
    ls int8 [e, R, C/32], q int8 [e, R, C]. Groups of 32 share ls, runs of 256 share d (L-2b)."""
    W = W.copy(); e, R, Cn = W.shape
    for k, i in zip(*np.nonzero(dead)): W[k, :, i] = 0
    D = np.zeros((e, R, Cn // 256), np.float16); LS = np.zeros((e, R, Cn // 32), np.int8); Q = np.zeros((e, R, Cn), np.int8)
    for b in range(0, Cn, 256):
        W1 = W[:, :, b:b + 256]; U1 = Uc[:, b:b + 256, b:b + 256]
        s8 = fit_scale(W1.reshape(e, R, 8, 32), lv)
        dd = (s8.max(-1) * 1.05 / 127).astype(np.float16)
        dd = np.where(dd.astype(np.float32) * 127 < s8.max(-1), np.nextafter(dd, np.float16(np.inf)), dd).astype(np.float16)
        D[:, :, b // 256] = dd; df = dd.astype(np.float32)
        Esb = np.zeros((e, R, 256), np.float32)
        for g in range(8):
            c0 = 32 * g
            s = fit_scale(W1[:, :, c0:c0 + 32], lv)
            with np.errstate(divide="ignore", invalid="ignore"):
                ls = np.clip(np.rint(np.where(df > 0, s / df, 0)), 0, 127)
            LS[:, :, (b + c0) // 32] = ls.astype(np.int8)
            sc = (df * ls.astype(np.float32)).astype(np.float32)        # the law's d * ls, exact in binary32
            for j in range(c0, c0 + 32):
                w = W1[:, :, j]
                with np.errstate(divide="ignore", invalid="ignore"):
                    q = np.clip(np.rint(np.where(sc > 0, w / sc, 0)), -lv, lv)
                Q[:, :, b + j] = q.astype(np.int8)
                err = (w - q * sc) / U1[:, j, j][:, None]
                W1[:, :, j + 1:c0 + 32] -= err[:, :, None] * U1[:, None, j, j + 1:c0 + 32]
                Esb[:, :, j] = err
            if c0 + 32 < 256:
                W1[:, :, c0 + 32:] -= np.matmul(Esb[:, :, c0:c0 + 32], U1[:, c0:c0 + 32, c0 + 32:])
        if b + 256 < Cn:
            W[:, :, b + 256:] -= np.matmul(Esb, Uc[:, b:b + 256, b + 256:])
    return D, LS, Q


def polish(W, D, LS, Q, H, lv, sweeps):
    """6.1 pass 2 step 4, the discrete polish: coordinate descent on tr(E (H + lambda I) E^T), E = W - dequant,
    with GPTQ's damping, so a Hessian of few tokens cannot be fit in its null space.
    Each sweep visits every weight once and moves it one level toward lower loss when the move lowers it
    (the loss is quadratic, so the test is exact). Scales stay. Columns in blocks of 32: inside a block the
    gradient G = E H is kept current for the block's columns, after it for all. Returns Q and the moves."""
    e, R, Cn = Q.shape
    Hf = H.astype(np.float32)
    Hf += (DAMP * np.einsum("eii->ei", Hf).mean(-1))[:, None, None] * np.eye(Cn, dtype=np.float32)
    hd = np.einsum("eii->ei", Hf)
    sc = np.repeat(np.repeat(D.astype(np.float32), 8, -1) * LS.astype(np.float32), 32, -1).astype(np.float32)
    Q = Q.copy(); E = W - sc * Q.astype(np.float32); moved = 0
    for _ in range(sweeps):
        G = np.matmul(E, Hf)
        for b in range(0, Cn, 32):
            dE = np.zeros((e, R, 32), np.float32); Hb = Hf[:, b:b + 32, b:b + 32]
            for j in range(32):
                c = b + j
                g = G[:, :, c] + np.einsum("erk,ek->er", dE[:, :, :j], Hb[:, :j, j]) if j else G[:, :, c]
                s, step = sc[:, :, c], np.sign(g).astype(np.int8)
                ok = (s > 0) & (np.abs(Q[:, :, c] + step) <= lv) & (2 * np.abs(g) > s * hd[:, c][:, None])
                d = np.where(ok, step, 0).astype(np.int8)
                Q[:, :, c] += d
                dE[:, :, j] = -d.astype(np.float32) * s
                moved += int(ok.sum())
            E[:, :, b:b + 32] += dE
            G += np.matmul(dE, Hf[:, b:b + 32, :])
    return Q, moved


def dequant(D, LS, Q):
    e, R, Cn = Q.shape
    s = (np.repeat(D.astype(np.float32), 8, -1) * LS.astype(np.float32)).astype(np.float32)
    return (np.repeat(s, 32, -1) * Q.astype(np.float32)).astype(np.float32)


def rtn(W, lv, ttype=None):
    """plain rounding with the same scales and layout, no error feedback: the baseline GPTQ must beat"""
    e, R, Cn = W.shape
    X = W.reshape(e, R, Cn // 256, 8, 32)
    s = fit_scale(X, lv)
    d = (s.max(-1) / 127).astype(np.float16)
    d = np.where(d.astype(np.float32) * 127 < s.max(-1), np.nextafter(d, np.float16(np.inf)), d).astype(np.float16)
    df = d.astype(np.float32)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ls = np.clip(np.rint(np.where(df > 0, s / df, 0)), 0, 127)
    sc = (df * ls.astype(np.float32)).astype(np.float32)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.clip(np.rint(np.where(sc > 0, X / sc, 0)), -lv, lv)
    return (sc * q).reshape(e, R, Cn).astype(np.float32)


def proxy(Dw, H):
    """sum over experts of tr(Dw H Dw^T): the calibration output error of a weight error Dw"""
    return float(np.einsum("erc,erc->", np.matmul(Dw, H.astype(np.float32)), Dw, dtype=np.float64))


def blocks(ttype, D, LS, Q):
    e, R, Cn = Q.shape; nb = Cn // 256
    return C.encode(ttype, D.reshape(-1), LS.reshape(-1, 8), Q.reshape(-1, 256).astype(np.int32)).reshape(e, R, nb * C.BYTES[ttype])


def quant_tensors(Ws, stocks, Hs, ttype, chunk, tag, sweeps=0):
    """Ws: rotated BF16 [NE, R, Cn] tensors that read the same input (gate and up), stocks: the decoded stock
    tensors (rotated, any float type), Hs(e) -> [Cn, Cn]. One factor of H^-1 per expert serves them all.
    Returns the blocks [NE, R, row bytes] of each and a report per tensor: the calibration output error
    tr(dW H dW^T) relative to tr(W H W^T) for GPTQ, plain rounding and the stock file."""
    lv = C.LEVELS[ttype]; NE = Ws[0].shape[0]
    outs = [None] * len(Ws); reps = [dict(gptq=0.0, gptq0=0.0, rtn=0.0, stock=0.0, base=0.0, werr=0.0, wnorm=0.0, polish_moves=0) for _ in Ws]
    for e0 in range(0, NE, chunk):
        e1 = min(e0 + chunk, NE)
        H = np.stack([Hs(e) for e in range(e0, e1)])
        Uc, dead = chol_upper_inv(H)
        for i, (Wr, St) in enumerate(zip(Ws, stocks)):
            W = Wr[e0:e1]; r = reps[i]
            D, LS, Q = gptq(W, Uc, dead, lv)
            if sweeps:
                r["gptq0"] += proxy(dequant(D, LS, Q) - W, H)
                Q, nm = polish(W, D, LS, Q, H, lv, sweeps); r["polish_moves"] += nm
            Wq = dequant(D, LS, Q)
            b = blocks(ttype, D, LS, Q)
            if outs[i] is None: outs[i] = np.empty((NE,) + b.shape[1:], np.uint8)
            outs[i][e0:e1] = b
            r["gptq"] += proxy(Wq - W, H); r["base"] += proxy(W, H)
            r["werr"] += float(((Wq - W) ** 2).sum()); r["wnorm"] += float((W ** 2).sum())
            r["rtn"] += proxy(rtn(W, lv, ttype) - W, H)
            r["stock"] += proxy(St[e0:e1].astype(np.float32) - W, H)
        log(f"  {tag} experts {e1}/{NE}: output error " + "; ".join(
            f"gptq {r['gptq0'] / r['base'] if sweeps else r['gptq'] / r['base']:.5f} polished {r['gptq'] / r['base']:.5f} rtn {r['rtn'] / r['base']:.5f} stock {r['stock'] / r['base']:.5f}" for r in reps))
    for r in reps:
        if not sweeps: r["gptq0"] = r["gptq"]
        for k in ("gptq", "gptq0", "rtn", "stock"): r[k + "_rel"] = r[k] / r["base"] if r["base"] else 0.0
        r["weight_rel"] = r["werr"] / r["wnorm"]
    return outs, reps


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def gt_keys(w, src):
    w.kv("datum.gt.law_edition", G.U32, 3)
    w.kv("datum.gt.hadamard_block", G.U32, 64)
    w.kv("datum.gt.routed_hadamard", G.BOOL, True)
    w.kv("datum.gt.engram_hadamard", G.BOOL, True)
    w.kv("datum.gt.source_sha256", G.STR, src)


def stock_set(a):
    """keys and tensors of the stock set (the earlier file wins), and the file list in set order"""
    a.files = [a.model] + ([a.table] if a.table else [])
    kv, ts = {}, {}
    for f in reversed(a.files):
        k2, t2 = header(f); kv.update(k2); ts.update(t2)
    arch = kv["general.architecture"]
    n_mtp = int(kv.get(f"{arch}.nextn_predict_layers", 0))
    return kv, ts, arch, int(kv[f"{arch}.block_count"]) - n_mtp, n_mtp


def load_layer(a, up, ts, l, n_layer):
    """6.2 rule 2: the BF16 experts of layer l, checked against the stock ones, rotated"""
    files = a.files
    merged = f"blk.{l}.ffn_gate_up_exps.weight" in ts
    ngu, ndn = up_names(l, n_layer)
    gu = up.tensor(ngu)          # [NE, 2 F, E]
    dn = up.tensor(ndn)          # [NE, E, F]
    NE, F2, E = gu.shape; F = F2 // 2
    if dn.shape != (NE, E, F) or NE != a.n_expert: raise SystemExit(f"refused: upstream shapes {gu.shape} {dn.shape}")
    if merged:
        st = stock_rows(a.gtcal, f"blk.{l}.ffn_gate_up_exps.weight", files, 2 * F, E)
        sg, su = st[:, :F], st[:, F:]
    else:
        sg = stock_rows(a.gtcal, f"blk.{l}.ffn_gate_exps.weight", files, F, E)
        su = stock_rows(a.gtcal, f"blk.{l}.ffn_up_exps.weight", files, F, E)
    sd = stock_rows(a.gtcal, f"blk.{l}.ffn_down_exps.weight", files, E, F)
    c = {k: corr(x, y) for k, x, y in (("gate", gu[:, :F], sg), ("up", gu[:, F:], su), ("down", dn, sd))}
    for k, v in c.items():
        log(f"blk.{l} {k}: correlation with stock min {v.min():.5f} mean {v.mean():.5f}")
        if v.min() <= 0.98: raise SystemExit(f"refused: blk.{l} {k} expert {int(v.argmin())} correlates {v.min():.4f} with stock")
    return dict(merged=merged, E=E, F=F, names=[ngu, ndn],
                gate=rot(gu[:, :F]), up=rot(gu[:, F:]), down=rot(dn),
                sgate=rot(sg, np.float16), sup=rot(su, np.float16), sdown=rot(sd, np.float16),
                corr={k: [float(v.min()), float(v.mean())] for k, v in c.items()})


def overlay(path, src, tensors):
    wr = G.Writer(path, 64); gt_keys(wr, src)
    for t in tensors: wr.tensor(*t)
    wr.close()
    return sha256_file(path)


def quant_layer(a, l, w, s, src):
    """6.1 pass 2 for one layer: the overlay files and the report"""
    E, F = w["E"], w["F"]
    tg, tu = {"gt1": (C.GT1_XS, C.GT1_XS), "gt2": (C.GT2_XS, C.GT2_XS), "up2": (C.GT1_XS, C.GT2_XS)}[a.gate_up]
    if w["merged"] and tg != tu: raise SystemExit(f"refused: blk.{l} holds gate and up in one tensor; --gate-up up2 needs them apart")
    if tg == tu:
        (bg, bu), (rg, ru) = quant_tensors([w["gate"], w["up"]], [w["sgate"], w["sup"]], lambda e: h_in(s, e), tg, a.chunk, f"blk.{l} gate, up", a.polish)
    else:
        (bg,), (rg,) = quant_tensors([w["gate"]], [w["sgate"]], lambda e: h_in(s, e), tg, a.chunk, f"blk.{l} gate", a.polish)
        (bu,), (ru,) = quant_tensors([w["up"]], [w["sup"]], lambda e: h_in(s, e), tu, a.chunk, f"blk.{l} up", a.polish)
    (bd,), (rd,) = quant_tensors([w["down"]], [w["sdown"]], lambda e: h_mid(s, e), C.GT2_XS, a.chunk, f"blk.{l} down", a.polish)
    NE = bg.shape[0]
    if w["merged"]: t = [(f"blk.{l}.ffn_gate_up_exps.weight", [E, 2 * F, NE], tg, np.concatenate([bg, bu], 1).tobytes())]
    else: t = [(f"blk.{l}.ffn_gate_exps.weight", [E, F, NE], tg, bg.tobytes()), (f"blk.{l}.ffn_up_exps.weight", [E, F, NE], tu, bu.tobytes())]
    path = os.path.join(a.out, f"blk.{l}.gt.gguf")
    sha = overlay(path, src, t + [(f"blk.{l}.ffn_down_exps.weight", [F, E, NE], C.GT2_XS, bd.tobytes())])
    n = s["n"]
    rep = dict(layer=l, file=os.path.basename(path), sha256=sha, source_sha256=src, upstream=f"{REPO}@{a.rev}", upstream_names=w["names"],
               calibration=dict(ids_sha256=a.ids_sha, tokens=int(s["N"]), seq=a.seq, taps="card" if a.ptx else "cpu",
                                routed_min=int(n.min()), routed_median=int(np.median(n)), never_routed=int((n == 0).sum())),
               hessian="routed input Gram shrunk toward the shared Gram (tau 2048); down on stock h (stock gate and up), the mean SwiGLU Gram for an expert never routed",
               polish_sweeps=a.polish, linalg=blas(), correlation=w["corr"], gate_up_types=a.gate_up, gate=rg, up=ru, down=rd)
    if a.lite:
        (b1,), (r1,) = quant_tensors([w["down"]], [w["sdown"]], lambda e: h_mid(s, e), C.GT1_XS, a.chunk, f"blk.{l} down GT1", a.polish)
        p1 = os.path.join(a.out, f"blk.{l}.down1.gguf")
        rep["lite"] = dict(file=os.path.basename(p1), sha256=overlay(p1, src, [(f"blk.{l}.ffn_down_exps.weight", [F, E, NE], C.GT1_XS, b1.tobytes())]), down=r1)
    json.dump(rep, open(os.path.join(a.out, f"blk.{l}.json"), "w"), indent=1)
    log(f"blk.{l}: wrote {path}")


def cmd_layers(a):
    os.makedirs(a.out, exist_ok=True)
    kv, ts, arch, n_layer, n_mtp = stock_set(a)
    a.n_expert = int(kv[f"{arch}.expert_count"])
    layers = sorted(int(x) for x in a.layers.split(","))
    if layers[0] < 0 or layers[-1] >= n_layer + n_mtp: raise SystemExit(f"refused: layers 0 .. {n_layer + n_mtp - 1}")
    todo = [l for l in layers if not os.path.exists(os.path.join(a.out, f"blk.{l}.json"))]
    if a.ptx and not a.batch: raise SystemExit("refused: --ptx needs --batch")
    src = a.source_sha256 or sha256_file(a.model)
    a.ids_sha = sha256_file(a.ids)
    log("source sha256", src, f"; {len(todo)} of {len(layers)} layers to do")
    up = Upstream(a.rev, a.upstream)
    trunk = [l for l in todo if l < n_layer]
    groups = [trunk[i:i + a.group] for i in range(0, len(trunk), a.group)] + [[l] for l in todo if l >= n_layer]
    load = lambda g: {l: load_layer(a, up, ts, l, n_layer) for l in g}
    with concurrent.futures.ThreadPoolExecutor(1) as ex:        # the next group's fetch runs beside this group's compute
        nxt = ex.submit(load, groups[0]) if groups else None
        for i, g in enumerate(groups):
            W = nxt.result()                                         # 1. name map and the check, before any compute on g
            nxt = ex.submit(load, groups[i + 1]) if i + 1 < len(groups) else None
            S, _ = grams(a, g)                                       # 2. Grams, one tap pass for the group
            for l in g:                                              # 3. quantize, one overlay per layer
                quant_layer(a, l, W.pop(l), S.pop(l), src)


def cmd_pack(a):
    kvs, ts, _ = G.read(a.model)
    src = a.source_sha256 or sha256_file(a.model)
    keep = {int(x) for x in a.keep_gt2.split(",") if x != ""}
    stock = {"gate_up": set(), "down": set()}
    for spec in a.stock or []:
        part, _, ls = spec.partition(":")
        if part not in stock or not ls: raise SystemExit(f"refused: --stock {spec} (gate_up:LAYERS or down:LAYERS)")
        for x in ls.split(","):
            lo, _, hi = x.partition("-")
            stock[part] |= set(range(1 << 10)) if x == "all" else set(range(int(lo), int(hi or lo) + 1))
    def kept(name):     # a tensor this pack takes from the stock file by --stock
        b = name.split(".")
        if len(b) < 3 or b[0] != "blk" or not b[1].isdigit(): return False
        part = "down" if "ffn_down_exps" in b[2] else "gate_up" if b[2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps") else None
        return part is not None and int(b[1]) in stock[part]
    over, used = {}, set()
    for f in sorted(os.listdir(a.overlays)):
        m = f.split(".")
        if len(m) != 4 or m[0] != "blk" or m[3] != "gguf" or m[2] not in ("gt", "down1"): continue
        l = int(m[1])
        if m[2] == "down1" and (not a.lite or l in keep): continue
        okv, ots, _ = G.read(os.path.join(a.overlays, f)); okv = {k: v for k, _, v in okv}
        if okv.get("datum.gt.source_sha256") != src: raise SystemExit(f"refused: {f} was made from another stock file")
        for t in ots:
            if kept(t["name"]): continue
            if t["name"] not in over or m[2] == "down1": over[t["name"]] = (os.path.join(a.overlays, f), t)
    def copy(path, off, n):     # 8 MiB positioned reads; a network mount under memory pressure may refuse one (ENOMEM): retried
        def w(fo):
            fd = os.open(path, os.O_RDONLY)
            try:
                o = 0
                while o < n:
                    for k in range(6):
                        try: b = os.pread(fd, min(8 << 20, n - o), off + o); break
                        except OSError as e:
                            if e.errno != errno.ENOMEM or k == 5: raise
                            log(f"read refused (ENOMEM) at {off + o} of {path}; retry in {2 ** k} s"); time.sleep(2 ** k)
                    if not b: raise SystemExit(f"refused: {path} ends before byte {off + n}")
                    fo.write(b); o += len(b)
            finally:
                os.close(fd)
        return w
    wr = G.Writer(a.out, 64)
    for k, t, v in kvs:
        if k != "general.alignment" and not k.startswith("split.") and not k.startswith("datum.gt."): wr.kv(k, t, v)
    gt_keys(wr, src)
    types = {}
    for t in ts:
        if t["name"] in over:
            path, o = over[t["name"]]; used.add(t["name"])
            if o["ne"] != t["ne"]: raise SystemExit(f"refused: {t['name']} is {o['ne']} in {path}, {t['ne']} in stock")
            t = dict(o, path=path)
        elif "_exps." in t["name"] and not a.partial and not kept(t["name"]): raise SystemExit(f"refused: no overlay for {t['name']}")
        if t["bytes"] is None: raise SystemExit(f"refused: {t['name']} has type {t['type']}, unknown to gguf_lite")
        wr.tensor(t["name"], t["ne"], t["type"], copy(t.get("path", a.model), t["offset"], t["bytes"]), t["bytes"])
        types[t["type"]] = types.get(t["type"], 0) + t["bytes"]
    if set(over) - used: raise SystemExit(f"refused: overlay tensors absent from stock: {sorted(set(over) - used)[:4]}")
    wr.close()
    log("wrote", a.out, "; bytes by type:", {k: v for k, v in sorted(types.items())})
    print(sha256_file(a.out), os.path.basename(a.out))


def table_blocks(tt, x):
    """rows [n, 128] (rotated) -> GT*_E128 blocks: the best scale per run of 32, then one binary16 d per row
    with every ls <= 127, then the levels again on d * ls"""
    lv = C.LEVELS[tt]; n = x.shape[0]
    X = x.reshape(n, 4, 32)
    s = fit_scale(X, lv)
    d = (s.max(-1) / 127).astype(np.float16)
    d = np.where(d.astype(np.float32) * 127 < s.max(-1), np.nextafter(d, np.float16(np.inf)), d).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ls = np.clip(np.rint(np.where(df > 0, s / df, 0)), 0, 127)
    sc = (df * ls.astype(np.float32)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.clip(np.rint(np.where(sc[..., None] > 0, X / sc[..., None], 0)), -lv, lv)
    return C.encode(tt, d, ls.astype(np.int8), q.reshape(n, 128).astype(np.int32))


def table_rows(job):
    """one slice of the Q8_0 table -> its GT*_E128 bytes; rows are independent, so slices may run anywhere"""
    path, offset, rows, r0, r1, tt = job
    blk = np.asarray(np.memmap(path, np.uint8, "r", offset=offset, shape=(rows, 136))[r0:r1]).reshape(-1, 4, 34)
    d = blk[:, :, :2].copy().view(np.float16).astype(np.float32)
    q = blk[:, :, 2:].view(np.int8).astype(np.float32)
    return table_blocks(tt, rot((q * d).reshape(-1, 128))).tobytes()


def cmd_table(a):
    kv, ts = header(a.table)
    _, _, ds = G.read(a.table)
    t = ts["per_layer_token_embd.weight"]
    if t["type"] != 8: raise SystemExit(f"refused: the table is type {t['type']}, not Q8_0")
    n, rows = t["ne"][0], t["ne"][1]
    if n != 128: raise SystemExit("refused: table rows are not 128 wide")
    tt = int(a.type)
    src = a.source_sha256 or sha256_file(a.model)
    step = a.rows
    jobs = [(a.table, t["offset"], rows, r0, min(r0 + step, rows), tt) for r0 in range(0, rows, step)]
    def stream(f):
        if a.gtcal:     # the same bytes from src/gtcal.c, many times faster
            p, k = subprocess.Popen([a.gtcal, "table", str(tt), str(a.threads), a.table], stdout=subprocess.PIPE), 0
            while b := p.stdout.read(1 << 24): f.write(b); k += len(b)
            if p.wait() or k != G.nbytes(tt, [n, rows]): raise SystemExit("refused: gtcal table failed")
            return
        with concurrent.futures.ProcessPoolExecutor(a.threads) as ex:
            for i, b in enumerate(ex.map(table_rows, jobs)):
                f.write(b)
                if i % 64 == 0: log(f"table: {jobs[i][4]} of {rows} rows")
    wr = G.Writer(a.out, 64); gt_keys(wr, src)
    wr.tensor("per_layer_token_embd.weight", [n, rows], tt, stream, G.nbytes(tt, [n, rows]))
    wr.close()
    log("wrote", a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("layers")
    for k in ("--layers", "--ids", "--model", "--gtcal", "--out"): q.add_argument(k, required=True)
    q.add_argument("--table"); q.add_argument("--upstream"); q.add_argument("--ptx"); q.add_argument("--batch", type=int, default=0)
    q.add_argument("--threads", type=int, default=os.cpu_count() or 1); q.add_argument("--seq", type=int, default=2048)
    q.add_argument("--group", type=int, default=1); q.add_argument("--lite", action="store_true"); q.add_argument("--polish", type=int, default=0)
    q.add_argument("--rev", default="main"); q.add_argument("--chunk", type=int, default=16); q.add_argument("--source-sha256")
    q.add_argument("--gate-up", default="gt1", choices=["gt1", "gt2", "up2"])
    t = sp.add_parser("table")
    for k in ("--model", "--table", "--out"): t.add_argument(k, required=True)
    t.add_argument("--type", default="1003", choices=["1003", "1004", "1005"]); t.add_argument("--source-sha256")
    t.add_argument("--threads", type=int, default=os.cpu_count() or 1); t.add_argument("--rows", type=int, default=1 << 16)
    t.add_argument("--gtcal")
    k = sp.add_parser("pack")
    for x in ("--model", "--overlays", "--out"): k.add_argument(x, required=True)
    k.add_argument("--lite", action="store_true"); k.add_argument("--keep-gt2", default="0,1"); k.add_argument("--partial", action="store_true")
    k.add_argument("--source-sha256"); k.add_argument("--stock", action="append")
    a = p.parse_args()
    {"layers": cmd_layers, "table": cmd_table, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    main()
