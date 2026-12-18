#!/usr/bin/env python3
"""Probes of the n-gram table for Gate G0: an experiment, not a format of the law.
  ple_probe.py hits --model PART1.gguf --ids FILE --out HITS.npz
      Every table row each position looks up (as df_ple_rows), with its count. FILE holds one text per line,
      each from position 0, or one id per line for one text (as nll.py).
  ple_probe.py cover --rank CALIB.npz --test TEST.npz
      For the K rows CALIB hits most, the share of TEST's lookups they take, for each n and in all.
  ple_probe.py mix --table TABLE.gguf_file --rank CALIB.npz --keep K --rows TEST.npz [--type 1003|1004 | --levels L] --out FILE
      A Q8_0 table overlay that reads like a two-tier table: the K rows CALIB hits most keep their stock
      bytes, every other row is rounded to GT1_E128 (or GT2_E128) and written back as Q8_0 (one more rounding,
      about 1/250 of the row). Only TEST's rows are written; the rest of the file is a hole, so the overlay is
      good for scoring TEST's text and nothing else. --levels L rounds instead to 2L+1 levels in the same
      E128 layout (a binary16 d per row, an int8 scale per run of 32): a code the law does not have yet."""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite as G
import gt_codec as C
import quant_gt as Q

RB = 136    # Q8_0 bytes of a 128-wide row


def ple(model):
    kv = {k: v for k, _, v in G.read(model)[0]}
    a = kv["general.architecture"]
    arr = lambda k: np.array(kv[f"{a}.ple.{k}"][1], dtype=np.uint64)
    return dict(ng=int(kv[f"{a}.ple.ngram_size"]), per=int(kv[f"{a}.ple.heads_per_ngram"]), eos=int(kv[f"{a}.ple.eos_token_id"]),
                mult=arr("layer_multipliers"), off=arr("head_offsets"), vocab=arr("head_vocab_sizes"))


def texts(path):
    lines = [l.split() for l in open(path)]
    lines = [l for l in lines if l]
    if any(len(l) > 1 for l in lines): return [np.array(l, dtype=np.int64) for l in lines]
    return [np.array(sum(lines, []), dtype=np.int64)]


def rows(p, tok):
    """[heads, T] table rows of each position of one text, as df_ple_rows"""
    T = tok.size; eos = p["eos"]
    ctxt = [tok.astype(np.uint64)]; cut = np.zeros(T, bool)
    for s in range(1, p["ng"]):
        prev = np.full(T, -1, np.int64); prev[s:] = tok[:T - s]
        cut = cut | (prev < 0) | (prev == eos)
        ctxt.append(np.where(cut, eos, prev).astype(np.uint64))
    out = []
    with np.errstate(over="ignore"):
        for n in range(2, p["ng"] + 1):
            mixed = ctxt[0] * p["mult"][0]
            for j in range(1, n): mixed = mixed ^ (ctxt[j] * p["mult"][j])
            for g in range(p["per"]):
                h = (n - 2) * p["per"] + g
                out.append((mixed % p["vocab"][h] + p["off"][h]).astype(np.int64))
    return np.stack(out)


def cmd_hits(a):
    p = ple(a.model)
    r = np.concatenate([rows(p, t) for t in texts(a.ids)], axis=1)
    u, c = np.unique(r, return_counts=True)
    np.savez(a.out, rows=u, counts=c, lookups=np.array([r.shape[1]] * r.shape[0]), off=p["off"].astype(np.int64),
             vocab=p["vocab"].astype(np.int64), per=p["per"])
    print(f"{r.shape[1]} positions x {r.shape[0]} heads; {u.size} distinct rows; {a.out}")


def ranked(path):
    z = np.load(path)
    o = np.lexsort((z["rows"], -z["counts"]))     # most hits first, then the lower row
    return z["rows"][o], z["counts"][o]


def head_of(z, r):
    return np.searchsorted(z["off"], r, side="right") - 1


def cmd_cover(a):
    hot, _ = ranked(a.rank)
    t = np.load(a.test); per = int(t["per"])
    total = int(t["counts"].sum()); h = head_of(t, t["rows"]); nh = t["off"].size
    print(f"test: {total} lookups, {t['rows'].size} distinct rows; calibration ranks {hot.size} rows")
    ks = sorted({k for k in (10_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000) if k < hot.size} | {hot.size})
    print("keep K     extra MB (GT1, GT2)   share of test lookups: all  " + "  ".join(f"n={n}" for n in range(2, nh // per + 2)))
    for k in ks:
        m = np.isin(t["rows"], hot[:k]); c = t["counts"]
        by_n = [c[m & (h // per == n - 2)].sum() / max(1, c[h // per == n - 2].sum()) for n in range(2, nh // per + 2)]
        print(f"{k:>9}  {k * (RB - 32) / 1e6:8.0f} {k * (RB - 60) / 1e6:8.0f}   {c[m].sum() / total:30.4f}  " + "  ".join(f"{x:.3f}" for x in by_n))


def q8_encode(x):
    """float32 [n, 128] -> Q8_0 bytes [n, 136] (d = amax / 127 in binary16, q = round(x / d))"""
    X = x.reshape(-1, 4, 32).astype(np.float32)
    d = (np.abs(X).max(-1) / 127).astype(np.float16)
    df = d.astype(np.float32)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.clip(np.rint(np.where(df > 0, X / df, 0)), -127, 127).astype(np.int8)
    b = np.empty((X.shape[0], 4, 34), np.uint8)
    b[:, :, :2] = d.view(np.uint8).reshape(X.shape[0], 4, 2); b[:, :, 2:] = q.view(np.uint8)
    return b.reshape(-1, RB)


def q8_decode(b):
    b = b.reshape(-1, 4, 34)
    d = b[:, :, :2].copy().view(np.float16).astype(np.float32)
    return (b[:, :, 2:].view(np.int8).astype(np.float32) * d).reshape(-1, 128)


def recon(lv, x):
    """rotated rows [n, 128] -> their E128 rounding to 2 lv + 1 levels, as table_blocks then the law's decode"""
    X = x.reshape(-1, 4, 32)
    s = Q.fit_scale(X, lv)
    d = (s.max(-1) / 127).astype(np.float16)
    d = np.where(d.astype(np.float32) * 127 < s.max(-1), np.nextafter(d, np.float16(np.inf)), d).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ls = np.clip(np.rint(np.where(df > 0, s / df, 0)), 0, 127)
    sc = (df * ls.astype(np.float32)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.clip(np.rint(np.where(sc[..., None] > 0, X / sc[..., None], 0)), -lv, lv)
    return (np.repeat(sc, 32, 1).reshape(-1, 4, 32) * q.astype(np.float32)).astype(np.float32).reshape(-1, 128)


def cmd_mix(a):
    _, ts = Q.header(a.table); t = ts["per_layer_token_embd.weight"]
    if t["type"] != 8 or t["ne"][0] != 128: raise SystemExit("refused: the table is not Q8_0 rows of 128")
    n_rows = t["ne"][1]; tt = int(a.type)
    hot, _ = ranked(a.rank); keep = hot[:a.keep]
    want = np.load(a.rows)["rows"]
    mm = np.memmap(a.table, np.uint8, "r", offset=t["offset"], shape=(n_rows, RB))
    stock = np.asarray(mm[want])
    cold = ~np.isin(want, keep)
    x = q8_decode(stock[cold])
    if a.levels: back = C.fwht64(recon(a.levels, Q.rot(x))); tt = f"{2 * a.levels + 1} levels"
    else:
        blk = Q.table_blocks(tt, Q.rot(x))                              # the converter's rows, rotated
        back = C.fwht64(C.decode(tt, blk.reshape(x.shape[0], -1)))      # the engine's decode, rotated back
    out = stock.copy(); out[cold] = q8_encode(back)
    err = float(((back - x) ** 2).sum() / max(1e-30, (x ** 2).sum()))
    def stream(f):
        base = f.tell()
        for r, b in zip(want, out):
            f.seek(base + int(r) * RB); f.write(b.tobytes())
        f.truncate(base + n_rows * RB); f.seek(base + n_rows * RB)
    w = G.Writer(a.out, 64)
    w.tensor("per_layer_token_embd.weight", [128, n_rows], 8, stream, n_rows * RB)
    w.close()
    print(f"{a.out}: {want.size} rows written, {int(cold.sum())} rounded to {tt} (relative squared error {err:.4f}), "
          f"{want.size - int(cold.sum())} kept of the {keep.size} kept rows")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("hits")
    for k in ("--model", "--ids", "--out"): h.add_argument(k, required=True)
    c = sp.add_parser("cover")
    for k in ("--rank", "--test"): c.add_argument(k, required=True)
    m = sp.add_parser("mix")
    for k in ("--table", "--rank", "--rows", "--out"): m.add_argument(k, required=True)
    m.add_argument("--keep", type=int, required=True); m.add_argument("--type", default="1003", choices=["1003", "1004"])
    m.add_argument("--levels", type=int, default=0)
    a = p.parse_args()
    {"hits": cmd_hits, "cover": cmd_cover, "mix": cmd_mix}[a.cmd](a)


if __name__ == "__main__":
    main()
