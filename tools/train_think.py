#!/usr/bin/env python3
"""Mod trainer (LAW L-9), 05-think-compact: the routed experts of one layer, patched so the model closes its
thinking sooner. Outside the law (like tools/train_mod.py): float math in PyTorch, results that need not
repeat across machines; the mod it writes is pinned by SHA-256 afterwards and runs under the law.

Only layer L's FFN changes, and nothing upstream reads it (its output joins the residual streams, which go on
to later layers and the head), so the records of gtcal tap-res at layer L stay those of the base, and the logits
of a patched model are, position by position, head(res + FFN'(cur) * 2 sigmoid(inject)) through layers L + 1
and on. This trainer takes L as the last trunk layer, so the head follows directly: hc_mix with output_hc_*
and the output matrix (GRAPH.md "Trunk").

  train_think.py logits --gtcal BUILD/gtcal --taps FILE --out FILE.f32 [--mod M.mod.dpf] SET...
      The base logits (with --mod: under that patch mod's experts of the layer) the PyTorch forward gives for every record of FILE (gtcal tap-res at the last layer),
      binary32 rows of n_vocab, the layout of m2 --logits: a fidelity check against Datum's own.
  train_think.py check --gtcal BUILD/gtcal --taps FILE --ref FILE.f32 [--rows R] [--mod M.mod.dpf] SET...
      Compares those logits with Datum's (m2 or m3 --logits over the same positions, R the row of each
      record in it, default all): largest difference, mean difference, top-1 agreement.

  train_think.py plan --tok BUILD/tok --model MODEL --out DIR [--random R] OUT BENCH...
      The points to train at, from thinking-on answers of training slices (think.py prompts --train, never an
      evaluation's slice): DIR/plan.ids (prompt and answer, one a line), plan.at (the positions to tap) and
      plan.kinds. At each paragraph break inside the thinking (a piece of two or more newlines), closed or
      cut at the cap: when the letter the thinking named last is the reference's and a doubt follows (Wait,
      But, Hmm, Let me double-check ...), a close point (kind 1); when it is another letter and a doubt
      follows, or no letter is named yet, a keep break (kind 2: the thinking should go on); R random thinking
      positions an answer are keep points (kind 0, default 64). DIR/plan.json counts them and the think ids a
      close at the first close point would have saved.
  train_think.py train --gtcal BUILD/gtcal --taps FILE --kinds FILE --close ID --out DIR [--experts K]
                      [--steps N] [--flips K] [--beta B] [--warm W] [--every E] [--kl-budget B] [--alpha A]
                      [--close-weight W] [--break-weight W] [--name NAME] [--base-sha HEX] SET...
      KINDS gives, per line of the tap file, one kind a record (as plan writes them): kinds 0 and 2 keep the
      base's next-token distribution (KL to it; weights 1 and --break-weight, default 4), kind 1 closes the
      thinking (the target is the base's distribution with A of its mass moved to ID, the id of </think>;
      weight --close-weight, default 4). The K experts with the most routing weight at the close points (base
      routing) become trainable: their trits, on the base's own block scales (d and ls), move by flips ranked
      by gradient (at most FLIPS a step, default 2000, after WARM steps of gradient averaging, default 10; see
      Flipper); routing and everything else stay. A fourth of the lines with close points and a tenth of the
      rest are held out. Every EVERY steps (20) the trainer measures, held out, the KL at random keep points and
      at keep breaks, and the mean P(ID) at close points and at keep breaks; the mod keeps the step with the
      widest P(ID) at close points over keep breaks whose KL at random keep points stays within KL_BUDGET nats
      (--kl-budget, 0.02); none, no mod. DIR/NAME.mod.dpf: a patch mod of those K experts of the last trunk
      layer, pinning the model file (--base-sha, else hashed here).

SET: the model's files in Datum's order (GT1 then its n-gram table; the tiny fixtures: tiny_gt.gguf tiny.gguf).
Weights come through gtcal decode (any type Datum reads) and, for the routed banks, their GT fields as stored
(rotated by H_64 when the base has datum.gt.routed_hadamard)."""
import argparse, json, os, re, subprocess, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite as G
import gt_codec as C


def log(*a): print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Set:
    """the model's files: header keys (the first file's win, as in Datum) and where each tensor lies"""
    def __init__(self, paths):
        self.paths, self.kv, self.ts = paths, {}, {}
        for p in paths:
            kvs, ts, _ = G.read(p)
            for k, _t, v in kvs: self.kv.setdefault(k, v)
            for t in ts: self.ts.setdefault(t["name"], dict(t, path=p))
        a = "qwen4exp."
        self.E, self.hc, self.lr = self.kv[a + "embedding_length"], self.kv[a + "hyper_connection.count"], self.kv[a + "hyper_connection.low_rank"]
        self.NE, self.U, self.F = self.kv[a + "expert_count"], self.kv[a + "expert_used_count"], self.kv[a + "expert_feed_forward_length"]
        self.n_layer = self.kv[a + "block_count"] - self.kv.get(a + "nextn_predict_layers", 0)
        self.eps = float(np.float32(self.kv[a + "attention.layer_norm_rms_epsilon"]))
        self.expert_scale = float(np.float32(self.kv.get(a + "expert_weights_scale", 0.0)))
        self.rot = bool(self.kv.get("datum.gt.routed_hadamard", False))

    def decode(self, gtcal, name, cols):
        """tensor name as binary32 rows of cols, through gtcal decode (Datum's own decoders)"""
        p = subprocess.run([gtcal, "decode", name] + self.paths, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if p.returncode: raise SystemExit(f"refused: gtcal decode {name}: {p.stderr.decode().strip()}")
        return np.frombuffer(p.stdout, np.float32).reshape(-1, cols)

    def bank(self, name, rows, cols):
        """(type, d [NE, rows, nb], ls [NE, rows, nb, 8], w [NE, rows, cols]) of a GT1_XS or GT2_XS bank"""
        t = self.ts[name]
        if t["type"] not in (C.GT1_XS, C.GT2_XS): raise SystemExit(f"refused: {name} is not GT1_XS or GT2_XS")
        nb = cols // 256; n = t["bytes"] // C.BYTES[t["type"]]
        with open(t["path"], "rb") as f: f.seek(t["offset"]); raw = np.frombuffer(f.read(t["bytes"]), np.uint8)
        d, ls, w = C.fields(t["type"], raw.reshape(n, C.BYTES[t["type"]]))
        return t["type"], d.reshape(-1, rows, nb), ls.reshape(-1, rows, nb, 8), w.reshape(-1, rows, cols)


def act(x, coded):
    """L-4 activation codes when the weights are coded (every type but F32, F16, BF16): per run of 32,
    q = rne(x * 127 / amax) clamped to 127, as q * amax / 127; a straight-through gradient"""
    if not coded: return x
    v = x.reshape(*x.shape[:-1], -1, 32)
    amax = v.abs().amax(-1, keepdim=True)
    d = torch.where(amax < 2.0 ** -100, torch.zeros_like(amax), amax / 127)
    q = torch.where(amax < 2.0 ** -100, torch.zeros_like(v), torch.clamp(torch.round(v * (127 / amax.clamp_min(2.0 ** -100))), -127, 127))
    return x + ((q * d).reshape(x.shape) - x).detach()


def fwht64(x):
    """(1/8) H_64 on each run of 64 of the last axis (gt_codec.fwht64, in torch)"""
    sh = x.shape
    v = x.reshape(-1, sh[-1] // 64, 64)
    h = 1
    while h < 64:
        v = v.reshape(v.shape[0], v.shape[1], 64 // (2 * h), 2, h)
        v = torch.stack((v[..., 0, :] + v[..., 1, :], v[..., 0, :] - v[..., 1, :]), -2)
        h *= 2
    return v.reshape(sh) * 0.125


class Layer:
    """the last trunk layer's FFN and the head, as torch tensors on dev"""
    def __init__(self, s, gtcal, dev):
        L, E, F, NE = s.n_layer - 1, s.E, s.F, s.NE
        self.s, self.L, self.dev = s, L, dev
        t = lambda a: torch.from_numpy(np.array(a, np.float32)).to(dev)
        self.coded = lambda name: s.ts[name]["type"] not in (0, 1, 30)
        self.router = t(s.decode(gtcal, f"blk.{L}.ffn_gate_inp.weight", E))                  # [NE, E]
        merged = f"blk.{L}.ffn_gate_up_exps.weight" in s.ts
        self.bank = {}
        if merged:
            ty, d, ls, w = s.bank(f"blk.{L}.ffn_gate_up_exps.weight", 2 * F, E)
            self.bank["gate"] = (ty, d[:, :F], ls[:, :F], w[:, :F]); self.bank["up"] = (ty, d[:, F:], ls[:, F:], w[:, F:])
        else:
            for nm in ("gate", "up"): self.bank[nm] = s.bank(f"blk.{L}.ffn_{nm}_exps.weight", F, E)
        self.bank["down"] = s.bank(f"blk.{L}.ffn_down_exps.weight", E, F)
        self.W = {nm: t(dequant(*b)) for nm, b in self.bank.items()}                          # [NE, rows, cols]
        self.rot_in = self.rot_mid = s.rot                                                     # both banks are edition 3 here
        Fs = s.kv["qwen4exp.expert_shared_feed_forward_length"]
        self.sh_gate = t(s.decode(gtcal, f"blk.{L}.ffn_gate_shexp.weight", E))               # [Fs, E]
        self.sh_up = t(s.decode(gtcal, f"blk.{L}.ffn_up_shexp.weight", E))
        self.sh_down = t(s.decode(gtcal, f"blk.{L}.ffn_down_shexp.weight", Fs))              # [E, Fs]
        self.sh_g = t(s.decode(gtcal, f"blk.{L}.ffn_gate_inp_shexp.weight", E))              # [1, E]
        self.c_router, self.c_sg = self.coded(f"blk.{L}.ffn_gate_inp.weight"), self.coded(f"blk.{L}.ffn_gate_inp_shexp.weight")
        self.c_sh = [self.coded(f"blk.{L}.ffn_{nm}_shexp.weight") for nm in ("gate", "up", "down")]
        hcd = s.hc * E
        self.h_norm = t(s.decode(gtcal, "output_hc_norm.weight", hcd)).reshape(s.hc, E)
        self.h_down = t(s.decode(gtcal, "output_hc_down.weight", hcd))                       # [lr, hcd]
        self.h_up = t(s.decode(gtcal, "output_hc_up.weight", s.lr))                          # [hcd, lr]
        o = "output.weight" if "output.weight" in s.ts else "token_embd.weight"
        self.out = t(s.decode(gtcal, o, E))                                                    # [V, E]
        self.c_hd, self.c_hu, self.c_out = self.coded("output_hc_down.weight"), self.coded("output_hc_up.weight"), self.coded(o)

    def mod(self, path):
        """a patch mod's experts of this layer as {expert: (gate, up, down)} (its whole experts only)"""
        kvs, ts, _ = G.read(path)
        T = {t["name"]: t for t in ts}
        L, E, F = self.L, self.s.E, self.s.F
        ids = T.get(f"blk.{L}.mod.expert_ids")
        if ids is None: return {}
        def raw(t, n=None):
            with open(path, "rb") as f: f.seek(t["offset"]); return np.frombuffer(f.read(n or t["bytes"]), np.uint8)
        e = raw(ids, 4 * ids["ne"][0]).view(np.int32).tolist()
        W = {}
        for nm, rows, cols in (("gate", F, E), ("up", F, E), ("down", E, F)):
            t = T[f"blk.{L}.mod.ffn_{nm}_exps.weight"]
            W[nm] = torch.from_numpy(C.decode(t["type"], raw(t).reshape(-1, C.BYTES[t["type"]])).reshape(len(e), rows, cols)).to(self.dev)
        return {x: (W["gate"][k], W["up"][k], W["down"][k]) for k, x in enumerate(e)}

    def route(self, cur):
        """picks [N, U] and weights [N, U] as df_model.c's ffn: softmax over all, top U, renormalized"""
        s = self.s
        pr = torch.softmax(act(cur, self.c_router) @ self.router.T, -1)
        w, pick = torch.topk(pr, s.U, -1)
        w = w / w.sum(-1, keepdim=True).clamp_min(6.103515625e-5)
        if s.expert_scale not in (0.0, 1.0): w = w * s.expert_scale
        return pick, w

    def expert(self, W, cur, xr):
        """one expert's output for rows cur [n, E]; W: (gate [F, E], up [F, E], down [E, F])"""
        x = act(xr if self.rot_in else cur, True)
        h = torch.nn.functional.silu(x @ W[0].T) * (x @ W[1].T)
        return act(fwht64(h) if self.rot_mid else h, True) @ W[2].T

    def ffn(self, cur, patch=None):
        """the FFN's output [N, E]; patch: {expert: (gate, up, down)} replacing base experts"""
        pick, w = self.route(cur)
        xr = fwht64(cur) if self.rot_in else cur
        acc = torch.zeros_like(cur)
        for e in torch.unique(pick).tolist():
            n, a = (pick == e).nonzero(as_tuple=True)
            W = patch[e] if patch and e in patch else (self.W["gate"][e], self.W["up"][e], self.W["down"][e])
            acc = acc.index_put((n,), self.expert(W, cur[n], xr[n]) * w[n, a][:, None], accumulate=True)
        h = torch.nn.functional.silu(act(cur, self.c_sh[0]) @ self.sh_gate.T) * (act(cur, self.c_sh[1]) @ self.sh_up.T)
        return acc + (act(h, self.c_sh[2]) @ self.sh_down.T) * torch.sigmoid(act(cur, self.c_sg) @ self.sh_g.T)

    def head(self, res):
        """logits [N, V] from the residual streams [N, hc, E] (hc_mix with the head's weights, no inject)"""
        s = self.s
        xn = res * torch.rsqrt((res * res).mean(-1, keepdim=True) + s.eps) * self.h_norm
        lo = torch.nn.functional.silu((act(xn.reshape(len(res), -1), self.c_hd) @ self.h_down.T) / s.hc)
        gate = (act(lo, self.c_hu) @ self.h_up.T).reshape(res.shape)
        return act((xn * torch.sigmoid(gate)).sum(1) / s.hc, self.c_out) @ self.out.T

    def logits(self, res, inject, cur, patch=None):
        return self.head(res + self.ffn(cur, patch)[:, None, :] * (2 * torch.sigmoid(inject))[:, :, None])


def dequant(ty, d, ls, w):
    """the law's decode of a bank's GT fields: (d * ls) * w per run of 32 -> float32 [NE, rows, cols]"""
    s = (d.astype(np.float32)[..., None] * ls.astype(np.float32)).astype(np.float32)        # [NE, rows, nb, 8]
    return (np.repeat(s.reshape(*s.shape[:2], -1), 32, -1) * w.astype(np.float32)).astype(np.float32)


def taps(path, s):
    """the records of a gtcal tap-res file: per line (res [n, hc, E], inject [n, hc], cur [n, E])"""
    with open(path, "rb") as f:
        head = f.readline().split()
        if head[0] != b"GTRES1": raise SystemExit(f"refused: {path} is not a gtcal tap-res file")
        E, hc, n_lines, L = map(int, head[1:])
        if (E, hc, L) != (s.E, s.hc, s.n_layer - 1): raise SystemExit(f"refused: {path} taps layer {L}; the trainer takes the last trunk layer, {s.n_layer - 1}")
        r = hc * E + hc + E
        out = []
        for _ in range(n_lines):
            n = int(np.frombuffer(f.read(4), np.int32)[0])
            x = np.frombuffer(f.read(4 * r * n), np.float32).reshape(n, r)
            out.append((x[:, :hc * E].reshape(n, hc, E), x[:, hc * E:hc * E + hc], x[:, hc * E + hc:]))
    return out


def cmd_logits(a, check=False):
    s = Set(a.set)
    lay = Layer(s, a.gtcal, a.dev)
    patch = lay.mod(a.mod) if a.mod else None
    rows = []
    with torch.no_grad():
        for res, inj, cur in taps(a.taps, s):
            if len(cur): rows.append(lay.logits(torch.from_numpy(res).to(a.dev), torch.from_numpy(inj).to(a.dev), torch.from_numpy(cur).to(a.dev), patch).cpu().numpy())
    got = np.concatenate(rows) if rows else np.zeros((0, len(lay.out)), np.float32)
    if not check:
        got.astype(np.float32).tofile(a.out); log(f"{len(got)} rows of logits to {a.out}"); return
    ref = np.fromfile(a.ref, np.float32).reshape(-1, got.shape[1])
    if a.rows: ref = ref[[int(x) for x in open(a.rows).read().split()]]
    if len(ref) != len(got): raise SystemExit(f"refused: {len(got)} records, {len(ref)} reference rows")
    d = np.abs(got - ref)
    top = float((got.argmax(1) == ref.argmax(1)).mean())
    print(f"rows {len(got)}: largest difference {d.max():.3g}, mean {d.mean():.3g}, logit scale {np.abs(ref).mean():.3g}, top-1 agreement {top:.4f}")


def kinds(path, recs):
    """per tap line, an int array of one kind a record"""
    K = [np.array(l.split(), np.int64) for l in open(path) if l.strip()]
    if len(K) != len(recs) or any(len(k) != len(r[2]) for k, r in zip(K, recs)):
        raise SystemExit(f"refused: {path} needs one kind a record on a line for each tap line")
    return K


DOUBT = re.compile(r"\s*(Wait|But\b|Hmm|Actually|Alternatively|However|Hold on|Let me (double|re|check|verify|make sure|confirm|think again)|To be (sure|thorough|safe)|Double-check|Just to)")


NAMES = [re.compile(p, re.I) for p in (
    r"answer\s*(?:is|would be|should be|must be|:)\s*(?:option\s*)?\**\(?(?-i:([ABCD]))\)?\b",
    r"\b(?:option|choice)\s*\(?(?-i:([ABCD]))\)?\s*(?:is|seems|looks)\s*(?:the\s*)?(?:correct|right|best)",
    r"\bso\s*(?:it'?s\s*|the\s*answer\s*is\s*)?\(?(?-i:([ABCD]))\)\s*[.\n]")]


def last_named(text):
    """the letter the thinking named last as its answer, or None (letters in capitals only)"""
    best = (-1, None)
    for p in NAMES:
        for m in p.finditer(text): best = max(best, (m.end(), m.group(1)))
    return best[1]


def cmd_plan(a):
    import random
    import think as TH
    A = TH.Answers(a.tok, a.model)
    brk = {i for i, p in enumerate(A.pieces) if p.strip(b"\n") == b"" and p.count(b"\n") >= 2}
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(0)
    lines, ats, kds, st = [], [], [], dict(answers=0, correct=0, unclosed=0, with_close=0, with_close_unclosed=0, close=0, keep=0, keep_break=0, keep_wrong=0, saved_ids=0, think_ids=0)
    for bench in a.benches:
        if not bench.startswith("osci-"): raise SystemExit(f"refused: {bench}: plan takes training slices (osci-N) only")
        P = [l.split() for l in open(os.path.join(a.dir, bench + ".ids")) if l.strip()]
        T = [l.rstrip("\n").split("\t") for l in open(os.path.join(a.dir, bench + ".tasks")) if l.strip()]
        R = A.read(a.dir, bench, len(P))
        Aid = [[int(x) for x in l.split()] for l in open(os.path.join(a.dir, bench + ".answers")) if l.strip()]
        for p, (_, gold), r, ans in zip(P, T, R, Aid):
            st["answers"] += 1
            k = r["think_ids"]
            if r["closed"]:
                m = re.findall(r"Answer\s*:\s*\$?\(?([ABCD])\b", r["answer"])
                st["correct"] += bool(m) and m[-1] == gold
            else: st["unclosed"] += 1
            st["think_ids"] += k
            at, kd, first = [], [], None
            for j in range(k):
                if ans[j] not in brk: continue
                L = last_named(A.text(ans[:j + 1]))
                if L is None: at.append(j); kd.append(2); continue
                if not DOUBT.match(A.text(ans[j + 1:j + 24])): continue
                at.append(j); kd.append(1 if L == gold else 2)
                if L == gold: first = j if first is None else first
                else: st["keep_wrong"] += 1
            for j in rng.sample(range(k), min(a.random, k)):
                if j not in at: at.append(j); kd.append(0)
            if not at: continue
            o = sorted(range(len(at)), key=lambda i: at[i])
            lines.append(" ".join(p) + " " + " ".join(map(str, ans)))
            ats.append(" ".join(str(len(p) + at[i]) for i in o)); kds.append(" ".join(str(kd[i]) for i in o))
            st["close"] += kd.count(1); st["keep_break"] += kd.count(2); st["keep"] += kd.count(0) + kd.count(2)
            if first is not None: st["with_close"] += 1; st["with_close_unclosed"] += not r["closed"]; st["saved_ids"] += k - first
    for nm, rows in (("plan.ids", lines), ("plan.at", ats), ("plan.kinds", kds)):
        with open(os.path.join(a.out, nm), "w") as f: f.write("\n".join(rows) + "\n")
    st["saved_fraction"] = st["saved_ids"] / max(st["think_ids"], 1)
    with open(os.path.join(a.out, "plan.json"), "w") as f: json.dump(st, f, indent=1)
    log(json.dumps(st))


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


class Patch(torch.nn.Module):
    """K experts' trits t (integers held as floats, the gradient's leaves) on the base's scales s = d * ls (per run
    of 32): W = t * s"""
    def __init__(self, lay, ids):
        super().__init__()
        self.ids, self.lay = ids, lay
        self.s, self.t, self.lv, self.t0 = {}, torch.nn.ParameterDict(), {}, {}
        for nm in ("gate", "up", "down"):
            ty, d, ls, w = lay.bank[nm]
            sc = (d[ids].astype(np.float32)[..., None] * ls[ids].astype(np.float32)).astype(np.float32)
            self.s[nm] = torch.from_numpy(np.repeat(sc.reshape(*sc.shape[:2], -1), 32, -1)).to(lay.dev)
            self.t0[nm] = torch.from_numpy(w[ids].astype(np.float32)).to(lay.dev)
            self.t[nm] = torch.nn.Parameter(self.t0[nm].clone())
            self.lv[nm] = C.LEVELS[ty]

    def weights(self):
        W = {nm: self.t[nm] * self.s[nm] for nm in ("gate", "up", "down")}
        return {e: (W["gate"][k], W["up"][k], W["down"][k]) for k, e in enumerate(self.ids)}

    def moved(self):
        return sum(int((self.t[nm] != self.t0[nm]).sum()) for nm in self.t)


class Flipper:
    """Trit flips ranked by gradient: each trit keeps an average (BETA) of its loss gradient, and each step the
    FLIPS trits whose move by one level against it promises the largest loss decrease (first order: the
    gradient's size, since a level is a unit of t) move, within the type's levels; their averages restart.
    Trits move a few at a time and the strongest first, where a shared step size moves them all together."""
    def __init__(self, patch, flips, beta):
        self.p, self.k, self.beta = patch, flips, beta
        self.m = {nm: torch.zeros_like(t) for nm, t in patch.t.items()}

    @torch.no_grad()
    def step(self, flip=True):
        score = {}
        for nm, t in self.p.t.items():
            self.m[nm].mul_(self.beta).add_(t.grad, alpha=1 - self.beta); t.grad = None
            ok = (t - torch.sign(self.m[nm])).abs() <= self.p.lv[nm]
            score[nm] = torch.where(ok, self.m[nm].abs(), torch.zeros_like(t))
        if not flip: return 0
        allsc = torch.cat([v.reshape(-1) for v in score.values()])
        k = min(self.k, int((allsc > 0).sum()))
        if not k: return 0
        thr = torch.topk(allsc, k).values[-1].clamp_min(1e-30)
        n = 0
        for nm, t in self.p.t.items():
            sel = score[nm] >= thr
            t.sub_(torch.where(sel, torch.sign(self.m[nm]), torch.zeros_like(t)))
            self.m[nm][sel] = 0; n += int(sel.sum())
        return n


def cmd_train(a):
    s = Set(a.set)
    lay = Layer(s, a.gtcal, a.dev)
    recs = taps(a.taps, s); kd = kinds(a.kinds, recs)
    dev, V = a.dev, len(lay.out)
    cat = lambda i: [torch.from_numpy(np.concatenate([recs[j][i] for j in range(len(recs)) if len(recs[j][2])])).to(dev)]
    res, inj, cur = (cat(i)[0] for i in range(3))
    kind = torch.from_numpy(np.concatenate(kd)).to(dev)
    line = torch.from_numpy(np.concatenate([np.full(len(k), j) for j, k in enumerate(kd)])).to(dev)
    has_close = torch.zeros(len(kd), dtype=torch.bool, device=dev).index_fill_(0, line[kind == 1].unique(), True)
    rank = torch.zeros(len(kd), dtype=torch.long, device=dev)          # a line's rank among lines like it
    for c in (False, True):
        sel = torch.nonzero(has_close == c).reshape(-1); rank[sel] = torch.arange(len(sel), device=dev)
    held_line = torch.where(has_close, rank % 4 == 3, rank % 10 == 9)    # a fourth of the lines with close points, a tenth of the rest
    held = held_line[line]
    log(f"{len(cur)} records ({int((kind == 1).sum())} close points), {int(held.sum())} held out")
    with torch.no_grad():
        pick, w = lay.route(cur)
        mass = torch.zeros(s.NE, device=dev).index_add_(0, pick[kind == 1].reshape(-1), w[kind == 1].reshape(-1))
        ids = sorted(torch.argsort(mass, descending=True)[:a.experts].tolist())
        cover = float(torch.isin(pick[kind == 1], torch.tensor(ids, device=dev)).any(-1).float().mean()) if (kind == 1).any() else 0.0
        log(f"experts {ids}: {cover:.3f} of the close points route to one of them")
    patch = Patch(lay, ids)
    flipper = Flipper(patch, a.flips, a.beta)

    def loss_of(idx, W):
        lp = torch.log_softmax(lay.logits(res[idx], inj[idx], cur[idx], W), -1)
        with torch.no_grad(): p0 = torch.softmax(lay.logits(res[idx], inj[idx], cur[idx]), -1)     # the base, recomputed (a cache would be V a record)
        k = kind[idx] == 1
        t = torch.where(k[:, None], (1 - a.alpha) * p0, p0)
        t[k, a.close] += a.alpha
        kl = (t * (torch.log(t.clamp_min(1e-30)) - lp)).sum(-1)
        wt = torch.where(k, torch.full_like(kl, a.close_weight), torch.where(kind[idx] == 2, torch.full_like(kl, a.break_weight), torch.ones_like(kl)))
        return (kl * wt).sum() / wt.sum(), kl, lp

    def report(tag):
        """held out: KL at random keep points and at keep breaks; mean P(close) at close points and at keep breaks"""
        with torch.no_grad():
            W = patch.weights(); kl, pc, n = [0.0] * 3, [0.0] * 3, [0] * 3
            for i in range(0, len(cur), a.batch):
                idx = torch.arange(i, min(i + a.batch, len(cur)), device=dev)
                idx = idx[held[idx]]
                if not len(idx): continue
                _, k_, lp = loss_of(idx, W)
                for c in range(3):
                    m = kind[idx] == c
                    kl[c] += float(k_[m].sum()); pc[c] += float(lp[m, a.close].exp().sum()); n[c] += int(m.sum())
            kl = [x / max(y, 1) for x, y in zip(kl, n)]; pc = [x / max(y, 1) for x, y in zip(pc, n)]
            log(f"{tag}: held out KL at random keep points {kl[0]:.5f} nats ({n[0]}), at keep breaks {kl[2]:.5f} ({n[2]}); "
                f"P(close) at close points {pc[1]:.4f} ({n[1]}), at keep breaks {pc[2]:.4f}")
            return kl[0], pc[1] - pc[2]

    best = (report("base")[1], 0, {nm: t.detach().clone() for nm, t in patch.t.items()})
    train = torch.nonzero(~held).reshape(-1)
    g = torch.Generator(device="cpu").manual_seed(0)
    for step in range(1, a.steps + 1):
        idx = train[torch.randint(len(train), (a.batch,), generator=g).to(dev)]
        loss, _, _ = loss_of(idx, patch.weights())
        loss.backward(); flipper.step(flip=step > a.warm)
        if step % max(a.steps // 10, 1) == 0:
            log(f"step {step}: loss {loss.item():.5f}, trits moved {patch.moved()}")
        if step % a.every == 0:
            kl, gap = report(f"step {step}")
            if kl <= a.kl_budget and gap > best[0]: best = (gap, step, {nm: t.detach().clone() for nm, t in patch.t.items()})
    with torch.no_grad():
        for nm, t in best[2].items(): patch.t[nm].copy_(t)
    if not best[1]: raise SystemExit(f"refused: no step kept held-out KL at random keep points within {a.kl_budget} nats and widened P(close) at close points over keep breaks; no mod written")
    log(f"kept step {best[1]}: the widest held-out P(close) at close points over keep breaks ({best[0]:.4f}) with KL at random keep points within {a.kl_budget} nats")
    report("patched")
    write_mod(a, s, lay, patch, ids)


def write_mod(a, s, lay, patch, ids):
    os.makedirs(a.out, exist_ok=True)
    L, E, F, K = lay.L, s.E, s.F, len(ids)
    path = os.path.join(a.out, f"{a.name}.mod.dpf")
    w = G.Writer(path, 64)
    w.kv("datum.gt.law_edition", G.U32, 3)
    w.kv("datum.mod.version", G.U32, 1)
    w.kv("datum.mod.name", G.STR, a.name)
    w.kv("datum.mod.base_sha256", G.STR, a.base_sha or sha256_file(s.paths[0]))
    w.kv("datum.mod.mode", G.STR, "patch")
    w.kv("datum.mod.layers", G.ARR, (G.U32, [L]))
    w.tensor(f"blk.{L}.mod.expert_ids", [K], 26, np.array(ids, np.int32).tobytes(), nbytes_=4 * K)
    for nm, rows, cols in (("gate", F, E), ("up", F, E), ("down", E, F)):
        ty, d, ls, _ = lay.bank[nm]
        t = patch.t[nm].detach().cpu().numpy().astype(np.int32)
        nb = cols // 256
        raw = C.encode(ty, d[ids].reshape(-1).astype(np.float16), ls[ids].reshape(-1, 8), t.reshape(-1, 256))
        w.tensor(f"blk.{L}.mod.ffn_{nm}_exps.weight", [cols, rows, K], ty, raw.tobytes(), nbytes_=raw.size)
    w.close()
    log(f"wrote {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nm in ("logits", "check"):
        q = sub.add_parser(nm)
        q.add_argument("--gtcal", required=True); q.add_argument("--taps", required=True); q.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
        q.add_argument("--batch", type=int, default=256); q.add_argument("--mod")
        if nm == "logits": q.add_argument("--out", required=True)
        else: q.add_argument("--ref", required=True); q.add_argument("--rows")
        q.add_argument("set", nargs="+")
    q = sub.add_parser("plan")
    q.add_argument("--tok", required=True); q.add_argument("--model", required=True); q.add_argument("--out", required=True)
    q.add_argument("--random", type=int, default=64); q.add_argument("dir"); q.add_argument("benches", nargs="+")
    q = sub.add_parser("train")
    q.add_argument("--gtcal", required=True); q.add_argument("--taps", required=True); q.add_argument("--kinds", required=True)
    q.add_argument("--close", type=int, required=True); q.add_argument("--out", required=True)
    q.add_argument("--experts", type=int, default=16); q.add_argument("--steps", type=int, default=300)
    q.add_argument("--batch", type=int, default=256); q.add_argument("--flips", type=int, default=2000)
    q.add_argument("--beta", type=float, default=0.95); q.add_argument("--warm", type=int, default=10)
    q.add_argument("--every", type=int, default=20); q.add_argument("--kl-budget", type=float, default=0.02)
    q.add_argument("--alpha", type=float, default=0.5); q.add_argument("--close-weight", type=float, default=4.0)
    q.add_argument("--break-weight", type=float, default=4.0)
    q.add_argument("--name", default="05-think-compact"); q.add_argument("--base-sha")
    q.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    q.add_argument("set", nargs="+")
    a = p.parse_args()
    if a.cmd == "logits": cmd_logits(a)
    elif a.cmd == "check": cmd_logits(a, check=True)
    elif a.cmd == "train": cmd_train(a)
    elif a.cmd == "plan": cmd_plan(a)


if __name__ == "__main__":
    main()
