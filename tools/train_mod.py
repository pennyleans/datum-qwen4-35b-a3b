#!/usr/bin/env python3
"""Mod trainer (LAW L-9), gear A: 00-fidelity block scales. Outside the law (like tools/quant_gt.py): binary64 is
allowed and the result need not repeat across machines; the mod it writes is pinned by SHA-256 afterwards.

  train_mod.py scales --layers L,... --ids CALIB.ids --model GT1.gguf [--table GT1-engram.gguf_file]
                      --gtcal BUILD/gtcal --out DIR [--threads N] [--seq 2048] [--ptx PTX --batch B]
                      [--rev REV | --upstream DIR | --teacher FILE.gguf] [--sweeps 2] [--name NAME] [--group 4] [--keep-grams]
      For each listed layer: taps of the GT1 model itself over CALIB.ids (gtcal tap, or tap-card on the card),
      so each Gram is of the inputs that layer meets downstream of the packed layers before it; the teacher's
      experts (the upstream BF16 checkpoint by HTTP range, as quant_gt.py, or the banks of --teacher), rotated by
      H_64 as the banks are; and the base's integer weights, which stay. Per row of every expert of gate, up and
      down, the 32-weight group scales s that minimize the calibration output error (w - s q) H (w - s q)^T
      (normal equations, one small system a row), then snapped to the law's record, d (binary16) per block and
      ls (-127 .. 127) per group, with SWEEPS passes of integer coordinate descent; a row keeps the base's scales
      when they score better. DIR/blk.L.scales.npz holds a layer's records (a stopped run resumes) and
      DIR/blk.L.scales.json its report: the output error relative to tr(W H W^T), base and refit, per tensor.
      Last, DIR/NAME.mod.gguf: one patch mod with scale_ids every expert of every listed layer, pinning the base.
      Taps run GROUP layers at a time (one pass each), since a layer's Grams take about 4.3 GiB. Each layer's Grams
      go to DIR/blk.L.grams/ after the pass (a run stopped in the refit resumes there) and are removed once its
      records are written, unless --keep-grams.
      --teacher may be the stock file: a group of 32 scales is fit in a 32-dimensional span a row, so the stock
      quantization's own error (about a tenth of a ternary layer's) reaches the scales only in that span.
The Grams are quant_gt.py's (routed input Gram shrunk toward the shared one, tau 2048; the SwiGLU Gram per
expert). numpy only. Never calibrate on an evaluation's text (the Mods' scrub list).
"""
import argparse, hashlib, json, os, shutil, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite as G
import gt_codec as C
import quant_gt as Q


def log(*a): print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def bank(path, ts, name, rows, cols):
    """(type, d [NE, rows, nb], ls [NE, rows, nb, 8], q [NE, rows, cols]) of a GT1_XS or GT2_XS bank"""
    t = ts[name]
    if t["type"] not in (C.GT1_XS, C.GT2_XS): raise SystemExit(f"refused: {name} is not GT1_XS or GT2_XS")
    nb = cols // 256; n = t["bytes"] // C.BYTES[t["type"]]
    with open(path, "rb") as f: f.seek(t["offset"]); raw = np.frombuffer(f.read(t["bytes"]), np.uint8)
    d, ls, w = C.fields(t["type"], raw.reshape(n, C.BYTES[t["type"]]))
    NE = n // (rows * nb)
    return t["type"], d.reshape(NE, rows, nb), ls.reshape(NE, rows, nb, 8), w.reshape(NE, rows, cols)


def refit(W, q, d0, ls0, H, sweeps, chunk=128):
    """one expert's tensor: W [R, Cn] teacher (rotated), q [R, Cn] integer weights, d0 [R, nb], ls0 [R, nb, 8],
    H [Cn, Cn]. Returns (d [R, nb] float16, ls [R, nb, 8] int8, base error, refit error), errors as tr(dW H dW^T)."""
    R, Cn = W.shape; Gn = Cn // 32
    Hf = H.astype(np.float64); B = H.astype(np.float32).reshape(Gn, 32, Cn)     # A in binary32 (relative error ~1e-7), 4x faster
    d_out = np.empty((R, Cn // 256), np.float16); ls_out = np.empty((R, Cn // 256, 8), np.int8)
    e_base = e_new = 0.0
    for r0 in range(0, R, chunk):
        r1 = min(r0 + chunk, R)
        qs = q[r0:r1].reshape(-1, Gn, 32).astype(np.float32); qg = qs.astype(np.float64)
        Cm = np.matmul(qs.transpose(1, 0, 2), B)                                # [G, r, Cn]: q_g H_g. by BLAS
        A = np.einsum("grhi,rhi->rgh", Cm.reshape(Gn, -1, Gn, 32), qs).astype(np.float64)   # [r, G, G]
        WH = W[r0:r1].astype(np.float64) @ Hf
        b = np.einsum("rgi,rgi->rg", qg, WH.reshape(-1, Gn, 32))
        c = np.einsum("rk,rk->r", WH, W[r0:r1].astype(np.float64))
        err = lambda s: c - 2 * np.einsum("rg,rg->r", b, s) + np.einsum("rg,rgh,rh->r", s, A, s)
        s0 = (d0[r0:r1].astype(np.float32)[..., None] * ls0[r0:r1].astype(np.float32)).astype(np.float64).reshape(-1, Gn)
        lam = 1e-9 * np.maximum(np.einsum("rgg->r", A) / Gn, 1e-30)
        s = np.linalg.solve(A + lam[:, None, None] * np.eye(Gn), b[..., None])[..., 0]
        # the record: d per block of 8 groups (binary16, rounded up so |ls| <= 127), ls per group
        sb = np.abs(s).reshape(-1, Cn // 256, 8).max(-1)
        d = (sb / 127).astype(np.float16)
        d = np.where(d.astype(np.float64) * 127 < sb, np.nextafter(d, np.float16(np.inf)), d).astype(np.float16)
        df = np.repeat(d.astype(np.float32).astype(np.float64), 8, -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ls = np.clip(np.rint(np.where(df > 0, s / df, 0)), -127, 127)
        for _ in range(sweeps):                     # integer coordinate descent on ls, d fixed
            for g in range(Gn):
                sg = (df * ls)
                rest = b[:, g] - np.einsum("rh,rh->r", A[:, g, :], sg) + A[:, g, g] * sg[:, g]
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = np.where((A[:, g, g] > 0) & (df[:, g] > 0), rest / (A[:, g, g] * df[:, g]), ls[:, g])
                ls[:, g] = np.clip(np.rint(t), -127, 127)
        sn = (df.astype(np.float32) * ls.astype(np.float32)).astype(np.float64)   # the law's d * ls, binary32
        eb, en = err(s0), err(sn)
        keep = en > eb                              # a row keeps the base's scales when they score better
        d = np.where(keep[:, None], d0[r0:r1], d); ls = np.where(keep[:, None], ls0[r0:r1].reshape(-1, Gn), ls)
        d_out[r0:r1] = d; ls_out[r0:r1] = ls.reshape(-1, Cn // 256, 8).astype(np.int8)
        e_base += float(eb.sum()); e_new += float(np.minimum(eb, en).sum())
    return d_out, ls_out, e_base, e_new


def records(d, ls):
    """[NE, R, nb] binary16 and [NE, R, nb, 8] int8 -> the I8 records [NE, R, nb * 10] (d, then ls[8])"""
    NE, R, nb = d.shape
    out = np.empty((NE, R, nb, 10), np.uint8)
    out[..., :2] = d.astype("<f2").view(np.uint8).reshape(NE, R, nb, 2)
    out[..., 2:] = ls.astype(np.int8).view(np.uint8)
    return out.reshape(NE, R, nb * 10)


def teacher(a, ts, l, n_layer, E, F, merged):
    """gate, up [NE, F, E] and down [NE, E, F], rotated as the banks are (float32)"""
    if a.teacher:
        tf = [a.teacher]; th = Q.header(a.teacher)[1]
        if f"blk.{l}.ffn_gate_up_exps.weight" in th:
            gu = Q.stock_rows(a.gtcal, f"blk.{l}.ffn_gate_up_exps.weight", tf, 2 * F, E); g, u = gu[:, :F], gu[:, F:]
        else:
            g = Q.stock_rows(a.gtcal, f"blk.{l}.ffn_gate_exps.weight", tf, F, E); u = Q.stock_rows(a.gtcal, f"blk.{l}.ffn_up_exps.weight", tf, F, E)
        dn = Q.stock_rows(a.gtcal, f"blk.{l}.ffn_down_exps.weight", tf, E, F)
    else:
        up = Q.Upstream(a.rev, a.upstream)
        ngu, ndn = Q.up_names(l, n_layer)
        gu = up.tensor(ngu); dn = up.tensor(ndn); g, u = gu[:, :F], gu[:, F:]
    return Q.rot(g), Q.rot(u), Q.rot(dn)


def cmd_scales(a):
    os.makedirs(a.out, exist_ok=True)
    a.files = [a.model] + ([a.table] if a.table else [])
    kv, ts = {}, {}
    for f in reversed(a.files):
        k2, t2 = Q.header(f); kv.update(k2); ts.update(t2)
    arch = kv["general.architecture"]; n_mtp = int(kv.get(f"{arch}.nextn_predict_layers", 0))
    n_layer = int(kv[f"{arch}.block_count"]) - n_mtp
    a.n_expert = NE = int(kv[f"{arch}.expert_count"])
    E = int(kv[f"{arch}.embedding_length"]); F = int(kv[f"{arch}.expert_feed_forward_length"])
    layers = sorted(int(x) for x in a.layers.split(","))
    if layers[0] < 0 or layers[-1] >= n_layer + n_mtp: raise SystemExit(f"refused: layers 0 .. {n_layer + n_mtp - 1}")
    base_sha = sha256_file(a.model)
    ids_sha = sha256_file(a.ids)
    todo = [l for l in layers if not os.path.exists(os.path.join(a.out, f"blk.{l}.scales.npz"))]
    for g0 in range(0, len(todo), a.group):              # Grams of GROUP layers at a time (about 4.3 GiB a layer)
        grp = todo[g0:g0 + a.group]
        need = [l for l in grp if not os.path.isdir(gdir(a, l))]
        if need:
            S = Q.grams(a, need)[0]
            for l in need: save_grams(a, l, S.pop(l))
            del S
        for l in grp:
            layer(a, ts, load_grams(a, l), l, n_layer, E, F, NE, base_sha, ids_sha)
            if not a.keep_grams: shutil.rmtree(gdir(a, l))
    write_mod(a, layers, NE, E, F, base_sha)


def gdir(a, l): return os.path.join(a.out, f"blk.{l}.grams")


def save_grams(a, l, s):
    """a layer's Grams on disk, so a run stopped in the refit resumes without the tap pass"""
    tmp = gdir(a, l) + ".part"
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    for k in ("sh", "gi", "gm", "n"): np.save(os.path.join(tmp, k + ".npy"), s[k])
    np.save(os.path.join(tmp, "N.npy"), np.array(s["N"]))
    os.rename(tmp, gdir(a, l))


def load_grams(a, l):
    d = gdir(a, l)
    s = {k: np.load(os.path.join(d, k + ".npy"), mmap_mode="r" if k in ("gi", "gm") else None) for k in ("sh", "gi", "gm", "n")}
    s["N"] = int(np.load(os.path.join(d, "N.npy")))
    return s


def layer(a, ts, s, l, n_layer, E, F, NE, base_sha, ids_sha):
    merged = f"blk.{l}.ffn_gate_up_exps.weight" in ts
    tg, tu, td = teacher(a, ts, l, n_layer, E, F, merged)
    if merged:
        ty, d, ls, q = bank(a.model, ts, f"blk.{l}.ffn_gate_up_exps.weight", 2 * F, E)
        parts = [("gate", ty, d[:, :F], ls[:, :F], q[:, :F], tg), ("up", ty, d[:, F:], ls[:, F:], q[:, F:], tu)]
    else:
        parts = [(nm,) + bank(a.model, ts, f"blk.{l}.ffn_{nm}_exps.weight", F, E) + (tw,) for nm, tw in (("gate", tg), ("up", tu))]
    parts.append(("down",) + bank(a.model, ts, f"blk.{l}.ffn_down_exps.weight", E, F) + (td,))
    rep, rec = dict(layer=l, base_sha256=base_sha, calibration=dict(ids_sha256=ids_sha, tokens=int(s["N"]), seq=a.seq,
                    taps="card" if a.ptx else "cpu", never_routed=int((s["n"] == 0).sum())), sweeps=a.sweeps), {}
    for nm, ty, d, ls, q, W in parts:
        dd, ll = np.empty_like(d), np.empty_like(ls); eb = en = base = 0.0
        for e in range(NE):
            H = Q.h_mid(s, e) if nm == "down" else Q.h_in(s, e)
            dd[e], ll[e], b0, b1 = refit(W[e], q[e], d[e], ls[e], H, a.sweeps)
            eb += b0; en += b1; base += float(np.einsum("rk,rk->", W[e].astype(np.float64) @ H, W[e].astype(np.float64)))
        rep[nm] = dict(type=int(ty), base_rel=eb / base, refit_rel=en / base, changed_rows=int((dd != d).any(-1).sum()))
        rec[nm] = records(dd, ll)
        log(f"blk.{l} {nm}: output error {eb / base:.6f} -> {en / base:.6f}")
    np.savez(os.path.join(a.out, f"blk.{l}.scales.npz"), **rec)
    json.dump(rep, open(os.path.join(a.out, f"blk.{l}.scales.json"), "w"), indent=1)


def write_mod(a, layers, NE, E, F, base_sha):
    name = a.name or "gt1-fidelity-scales"
    w = G.Writer(os.path.join(a.out, f"{name}.mod.gguf"), 64)
    w.kv("datum.gt.law_edition", G.U32, 3)
    w.kv("datum.mod.version", G.U32, 1)
    w.kv("datum.mod.name", G.STR, name)
    w.kv("datum.mod.base_sha256", G.STR, base_sha)
    w.kv("datum.mod.mode", G.STR, "patch")
    w.kv("datum.mod.layers", G.ARR, (G.U32, layers))
    for l in layers:
        z = np.load(os.path.join(a.out, f"blk.{l}.scales.npz"))
        w.tensor(f"blk.{l}.mod.scale_ids", [NE], 26, np.arange(NE, dtype=np.int32).tobytes(), nbytes_=4 * NE)
        for nm, n_in, rows in (("gate", E, F), ("up", E, F), ("down", F, E)):
            r = z[nm]
            w.tensor(f"blk.{l}.mod.ffn_{nm}_exps.scales", [10 * n_in // 256, rows, NE], 24, r.tobytes(), nbytes_=r.size)
    w.close()
    log(f"wrote {os.path.join(a.out, name + '.mod.gguf')}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scales")
    s.add_argument("--layers", required=True); s.add_argument("--ids", required=True); s.add_argument("--model", required=True)
    s.add_argument("--table"); s.add_argument("--gtcal", required=True); s.add_argument("--out", required=True)
    s.add_argument("--threads", type=int, default=os.cpu_count()); s.add_argument("--seq", type=int, default=2048)
    s.add_argument("--ptx"); s.add_argument("--batch", type=int, default=0)
    s.add_argument("--rev", default="main"); s.add_argument("--upstream"); s.add_argument("--teacher")
    s.add_argument("--sweeps", type=int, default=2); s.add_argument("--name"); s.add_argument("--group", type=int, default=4)
    s.add_argument("--keep-grams", action="store_true")
    a = p.parse_args()
    if a.ptx and not a.batch: raise SystemExit("refused: --ptx needs --batch")
    cmd_scales(a)


if __name__ == "__main__":
    main()
