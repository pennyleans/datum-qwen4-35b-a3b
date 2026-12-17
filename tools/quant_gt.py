#!/usr/bin/env python3
"""Edition 3 converter (spec section 6), the slice gate G0 needs: routed experts of chosen layers and the
n-gram table. Outside the law (6.2 rule 1): binary64 is allowed and the output need not repeat across
machines; the files it writes are pinned by SHA-256 afterwards. numpy only.

  quant_gt.py layers --layers 0,1 --ids CALIB.ids --model PART1.gguf --table TABLE.gguf_file
                     --gtcal BUILD/gtcal --out DIR [--threads N] [--seq 2048] [--rev REV]
      For each layer: fetch the BF16 experts of the upstream checkpoint by HTTP range (no file on disk),
      check each against the stock tensor of the same name (correlation > 0.98 per expert, else stop),
      gather rotated input and SwiGLU Grams from the stock model over CALIB.ids (one pass for all layers),
      quantize gate and up to GT1_XS and down to GT2_XS with error feedback (GPTQ), and write
      DIR/blk.L.gt.gguf, an overlay that goes in front of the stock files, and DIR/blk.L.json.
  quant_gt.py table --model PART1.gguf --table TABLE.gguf_file --out FILE [--type 1003|1004]
      The n-gram table from its Q8_0 rows: rotate each run of 64 by H_64 and round to GT1_E128 (or GT2_E128).

Every overlay carries datum.gt.law_edition 3, hadamard_block 64, routed_hadamard and engram_hadamard true,
and source_sha256 of PART1.gguf (--source-sha256 to skip hashing a file already hashed)."""
import argparse, hashlib, json, os, subprocess, sys, time, urllib.request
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
    def __init__(self, rev):
        self.rev = rev
        self.index = json.loads(get(HF.format(repo=REPO, rev=rev, path="model.safetensors.index.json")))["weight_map"]
        self.heads = {}

    def tensor(self, name):
        shard = self.index[name]
        url = HF.format(repo=REPO, rev=self.rev, path=shard)
        if shard not in self.heads:
            n = int.from_bytes(get(url, 0, 7), "little")
            self.heads[shard] = (8 + n, json.loads(get(url, 8, 8 + n - 1)))
        base, h = self.heads[shard]
        t = h[name]
        if t["dtype"] != "BF16": raise SystemExit(f"refused: {name} is {t['dtype']}, not BF16")
        a, b = t["data_offsets"]
        buf = bytearray(b - a); step = 64 << 20
        for o in range(0, b - a, step):
            e = min(o + step, b - a)
            buf[o:e] = get(url, base + a + o, base + a + e - 1)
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
    a = a.reshape(a.shape[0], -1).astype(np.float64); b = b.reshape(b.shape[0], -1).astype(np.float64)
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


# ---- Grams from the stock model (6.1 pass 1, one pass for every listed layer) ----
def rot(x, dtype=np.float32):
    """(1/8) H_64 on runs of 64 of the last axis, binary64 arithmetic, in slices of the first axis"""
    x = np.asarray(x); out = np.empty(x.shape, dtype); k = max(1, (1 << 25) // max(1, x[0].size))
    for i in range(0, x.shape[0], k): out[i:i + k] = C.fwht64_f64(x[i:i + k])
    return out


def grams(args, layers):
    cmd = [args.gtcal, "tap", ",".join(map(str, layers)), str(args.seq), str(args.threads), args.ids, args.model, args.table]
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
    return S, (E, F, U)


def h_in(s, e):
    """6.1: shrink the routed mean Gram toward the shared mean Gram, n_e / (n_e + tau)"""
    n = float(s["n"][e]); sh = s["sh"] / max(s["N"], 1)
    if n == 0: return sh.copy()
    a = n / (n + TAU)
    return a * (s["gi"][e].astype(np.float64) / n) + (1 - a) * sh


def h_mid(s, e):
    n = float(s["n"][e]); F = s["gm"].shape[1]
    return s["gm"][e].astype(np.float64) / n if n else np.eye(F)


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


def quant_tensors(Ws, stocks, Hs, ttype, chunk, tag):
    """Ws: rotated BF16 [NE, R, Cn] tensors that read the same input (gate and up), stocks: the decoded stock
    tensors (rotated, any float type), Hs(e) -> [Cn, Cn]. One factor of H^-1 per expert serves them all.
    Returns the blocks [NE, R, row bytes] of each and a report per tensor: the calibration output error
    tr(dW H dW^T) relative to tr(W H W^T) for GPTQ, plain rounding and the stock file."""
    lv = C.LEVELS[ttype]; NE = Ws[0].shape[0]
    outs = [None] * len(Ws); reps = [dict(gptq=0.0, rtn=0.0, stock=0.0, base=0.0, werr=0.0, wnorm=0.0) for _ in Ws]
    for e0 in range(0, NE, chunk):
        e1 = min(e0 + chunk, NE)
        H = np.stack([Hs(e) for e in range(e0, e1)])
        Uc, dead = chol_upper_inv(H)
        for i, (Wr, St) in enumerate(zip(Ws, stocks)):
            W = Wr[e0:e1]; r = reps[i]
            D, LS, Q = gptq(W, Uc, dead, lv)
            Wq = dequant(D, LS, Q)
            b = blocks(ttype, D, LS, Q)
            if outs[i] is None: outs[i] = np.empty((NE,) + b.shape[1:], np.uint8)
            outs[i][e0:e1] = b
            r["gptq"] += proxy(Wq - W, H); r["base"] += proxy(W, H)
            r["werr"] += float(((Wq - W) ** 2).sum()); r["wnorm"] += float((W ** 2).sum())
            r["rtn"] += proxy(rtn(W, lv, ttype) - W, H)
            r["stock"] += proxy(St[e0:e1].astype(np.float32) - W, H)
        log(f"  {tag} experts {e1}/{NE}: output error " + "; ".join(
            f"gptq {r['gptq'] / r['base']:.5f} rtn {r['rtn'] / r['base']:.5f} stock {r['stock'] / r['base']:.5f}" for r in reps))
    for r in reps:
        for k in ("gptq", "rtn", "stock"): r[k + "_rel"] = r[k] / r["base"] if r["base"] else 0.0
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


def cmd_layers(a):
    layers = sorted(int(x) for x in a.layers.split(","))
    os.makedirs(a.out, exist_ok=True)
    kv, ts = header(a.table)
    k2, t2 = header(a.model); kv.update(k2); ts.update(t2)        # the set's rule: the earlier file wins
    arch = kv["general.architecture"]
    a.n_expert = int(kv[f"{arch}.expert_count"])
    src = a.source_sha256 or sha256_file(a.model)
    log("source sha256", src)
    up = Upstream(a.rev)
    files = [a.model, a.table]
    # 1. name map and the correlation check, before any compute (6.2 rule 2)
    W = {}
    for l in layers:
        merged = f"blk.{l}.ffn_gate_up_exps.weight" in ts
        gu = up.tensor(f"model.language_model.layers.{l}.mlp.experts.gate_up_proj")      # [NE, 2 F, E]
        dn = up.tensor(f"model.language_model.layers.{l}.mlp.experts.down_proj")         # [NE, E, F]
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
        W[l] = dict(merged=merged, E=E, F=F,
                    gate=rot(gu[:, :F]), up=rot(gu[:, F:]), down=rot(dn),
                    sgate=rot(sg, np.float16), sup=rot(su, np.float16), sdown=rot(sd, np.float16),
                    corr={k: [float(v.min()), float(v.mean())] for k, v in c.items()})
        del gu, dn, sg, su, sd
    # 2. Grams, one pass of the stock model over the calibration ids
    S, _ = grams(a, layers)
    # 3. quantize and write one overlay per layer
    for l in layers:
        w, s = W[l], S[l]; E, F = w["E"], w["F"]
        (bg, bu), (rg, ru) = quant_tensors([w["gate"], w["up"]], [w["sgate"], w["sup"]], lambda e: h_in(s, e), C.GT1_XS, a.chunk, f"blk.{l} gate, up")
        (bd,), (rd,) = quant_tensors([w["down"]], [w["sdown"]], lambda e: h_mid(s, e), C.GT2_XS, a.chunk, f"blk.{l} down")
        path = os.path.join(a.out, f"blk.{l}.gt.gguf")
        wr = G.Writer(path, 64); gt_keys(wr, src)
        NE = bg.shape[0]
        if w["merged"]:
            wr.tensor(f"blk.{l}.ffn_gate_up_exps.weight", [E, 2 * F, NE], C.GT1_XS, np.concatenate([bg, bu], 1).tobytes())
        else:
            wr.tensor(f"blk.{l}.ffn_gate_exps.weight", [E, F, NE], C.GT1_XS, bg.tobytes())
            wr.tensor(f"blk.{l}.ffn_up_exps.weight", [E, F, NE], C.GT1_XS, bu.tobytes())
        wr.tensor(f"blk.{l}.ffn_down_exps.weight", [F, E, NE], C.GT2_XS, bd.tobytes())
        wr.close()
        n = s["n"]
        rep = dict(layer=l, file=os.path.basename(path), sha256=sha256_file(path), source_sha256=src, upstream=f"{REPO}@{a.rev}",
                   calibration=dict(ids_sha256=sha256_file(a.ids), tokens=int(s["N"]), seq=a.seq,
                                    routed_min=int(n.min()), routed_median=int(np.median(n)), never_routed=int((n == 0).sum())),
                   hessian="routed input Gram shrunk toward the shared Gram (tau 2048); down on stock h (IQ4_XS gate and up)",
                   correlation=w["corr"], gate=rg, up=ru, down=rd)
        json.dump(rep, open(os.path.join(a.out, f"blk.{l}.json"), "w"), indent=1)
        log(f"blk.{l}: wrote {path}")
        del S[l]["gi"]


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


def cmd_table(a):
    kv, ts = header(a.table)
    _, _, ds = G.read(a.table)
    t = ts["per_layer_token_embd.weight"]
    if t["type"] != 8: raise SystemExit(f"refused: the table is type {t['type']}, not Q8_0")
    n, rows = t["ne"][0], t["ne"][1]
    if n != 128: raise SystemExit("refused: table rows are not 128 wide")
    tt = int(a.type)
    src = a.source_sha256 or sha256_file(a.model)
    mm = np.memmap(a.table, np.uint8, "r", offset=t["offset"], shape=(rows, 136))
    step = 1 << 20
    def stream(f):
        for r0 in range(0, rows, step):
            blk = np.asarray(mm[r0:r0 + step]).reshape(-1, 4, 34)
            d = blk[:, :, :2].copy().view(np.float16).astype(np.float32)
            q = blk[:, :, 2:].view(np.int8).astype(np.float32)
            x = rot((q * d).reshape(-1, 128))
            f.write(table_blocks(tt, x).tobytes())
            if (r0 // step) % 8 == 0: log(f"table: {min(r0 + step, rows)} of {rows} rows")
    wr = G.Writer(a.out, 64); gt_keys(wr, src)
    wr.tensor("per_layer_token_embd.weight", [n, rows], tt, stream, G.nbytes(tt, [n, rows]))
    wr.close()
    log("wrote", a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("layers")
    for k in ("--layers", "--ids", "--model", "--table", "--gtcal", "--out"): q.add_argument(k, required=True)
    q.add_argument("--threads", type=int, default=os.cpu_count() or 1); q.add_argument("--seq", type=int, default=2048)
    q.add_argument("--rev", default="main"); q.add_argument("--chunk", type=int, default=16); q.add_argument("--source-sha256")
    t = sp.add_parser("table")
    for k in ("--model", "--table", "--out"): t.add_argument(k, required=True)
    t.add_argument("--type", default="1003", choices=["1003", "1004"]); t.add_argument("--source-sha256")
    a = p.parse_args()
    {"layers": cmd_layers, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
