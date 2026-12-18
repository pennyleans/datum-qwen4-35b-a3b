#!/usr/bin/env python3
"""Mod trainer (LAW L-9), 05-think-compact: routed experts of the last trunk layers, patched so the model closes
its thinking sooner. Outside the law (like tools/train_mod.py): float math in PyTorch, results that need not
repeat across machines; the mod it writes is pinned by SHA-256 afterwards and runs under the law.

Only FFNs change, and the records of gtcal tap-res stay those of the base: a layer's taps come before its FFN,
and the taps of earlier layers do not read the patched ones. The residual streams only add (hc_combine), so a
change of the last trunk layer's FFN reaches the head exactly: head(res + FFN'(cur) * 2 sigmoid(inject)), the
head being hc_mix with output_hc_* and the output matrix (GRAPH.md "Trunk"). A change of an earlier layer
reaches it by the same path plus the later layers' answer to it, which this trainer leaves out.

  train_think.py logits --gtcal BUILD/gtcal --taps FILE --out FILE.f32 [--mod M.mod.dpf] SET...
      The base logits (with --mod: under that patch mod's experts of the layer) the PyTorch forward gives for every record of FILE (gtcal tap-res at the last layer),
      binary32 rows of n_vocab, the layout of m2 --logits: a fidelity check against Datum's own.
  train_think.py check --gtcal BUILD/gtcal --taps FILE --ref FILE.f32 [--rows R] [--mod M.mod.dpf] SET...
      Compares those logits with Datum's (m2 or m3 --logits over the same positions, R the row of each
      record in it, default all): largest difference, mean difference, top-1 agreement.

  train_think.py plan --tok BUILD/tok --model MODEL --out DIR [--random R] OUT BENCH...
      The points to train at by the doubt rule, from thinking-on answers of training slices (think.py prompts
      --train, never an evaluation's slice): DIR/plan.ids (prompt and answer, one a line), plan.at (the
      positions to tap), plan.kinds and plan.next (the target token a point). At each paragraph break inside
      the thinking (a piece of two or more newlines), closed or cut at the cap: when the letter the thinking
      named last is the reference's and a doubt follows (Wait, But, Hmm, Let me double-check ...), a close
      point (kind 1, target </think>); when it is another letter and a doubt follows, or no letter is named
      yet, a break (kind 2, target the token drawn next); R random thinking positions an answer are keep points
      (kind 0, default 64). DIR/plan.json counts them and the think ids a close at the first close point saves.
  train_think.py best --tok BUILD/tok --model MODEL --out DIR [--random R] OUT BENCH...
      The same files from several draws of the same training questions (BENCHES with the same tasks, drawn
      with other seeds): per question the shortest closed draw whose last 'Answer: X' is the reference, none
      when no draw is; its position before </think> (kind 1), its paragraph breaks inside the thinking (kind 2)
      and R random positions of the whole answer (kind 0), plan.next the token that draw took next.
  train_think.py train --gtcal BUILD/gtcal --taps FILE --kinds FILE --next FILE --close ID --out DIR
                      [--experts K] [--max-mb M] [--steps N] [--flips K] [--beta B] [--warm W] [--every E]
                      [--kl-budget B] [--alpha A] [--close-weight W] [--break-weight W] [--name NAME]
                      [--base-sha HEX] SET...
      FILE: gtcal tap-res records of one layer or several (the last trunk layer last). Kind 0 keeps the base's
      next-token distribution (KL to it, weight 1); kinds 1 and 2 move A of its mass to the plan.next token
      (weights --close-weight and --break-weight, default 4). In each tapped layer the K experts (default 8)
      with the most routing weight at the decision points (kinds 1 and 2, base routing) become trainable, so
      long as the mod stays within M MiB (64): their trits, on the base's own block scales (d and ls), move by
      flips ranked by gradient (at most FLIPS a step, default 2000, after WARM steps of gradient averaging,
      default 10; see Flipper); routing and everything else stay. A patched model's logits are taken as
      head(R + sum over the layers of (FFN'(cur) - FFN(cur)) * 2 sigmoid(inject)), R the base's streams after
      the last layer: exact for the last layer, the direct path to the head for an earlier one (see cmd_train).
      A fourth of the lines are held out. Every EVERY steps (20) the trainer measures, held out, the KL at keep
      points, the log-probability gain of the plan.next tokens at decision points and the mean P(ID) at close
      points and at breaks; the mod keeps the step with the largest gain whose KL stays within KL_BUDGET nats
      (--kl-budget, 0.02); none, no mod. DIR/NAME.mod.dpf: a patch mod of those experts of every tapped layer,
      pinning the model file (--base-sha, else hashed here).

SET: the model's files in Datum's order (GT1 then its n-gram table; the tiny fixtures: tiny_gt.gguf tiny.gguf).
Weights come through gtcal decode (any type Datum reads) and, for the routed banks, their GT fields as stored
(rotated by H_64 when the base has datum.gt.routed_hadamard)."""
import argparse, json, os, re, subprocess, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite as G
import think as TH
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

    def bank(self, name, rows, cols, r0=0, r1=None):
        """rows r0 .. r1 of each expert of a GT1_XS or GT2_XS bank of [NE, rows, cols], read expert by expert"""
        t = self.ts[name]
        if t["type"] not in (C.GT1_XS, C.GT2_XS): raise SystemExit(f"refused: {name} is not GT1_XS or GT2_XS")
        return Bank(t, rows, cols, r0, rows if r1 is None else r1)


class Bank:
    """A routed bank in its file (a memory map), decoded only for the experts asked: a whole bank's integer fields
    would take 4 bytes a weight, 3.2 GB a layer of this model."""
    def __init__(self, t, rows, cols, r0, r1):
        self.ty, self.cols, self.r0, self.r1, self.nb = t["type"], cols, r0, r1, cols // 256
        self.n_exp = t["bytes"] // (C.BYTES[self.ty] * rows * self.nb)
        self.raw = np.memmap(t["path"], np.uint8, "r", t["offset"], t["bytes"]).reshape(self.n_exp, rows * self.nb, C.BYTES[self.ty])

    def get(self, ids):
        """(d [k, rows, nb], ls [k, rows, nb, 8], w [k, rows, cols]) of the experts ids, rows r0 .. r1"""
        b = np.ascontiguousarray(self.raw[np.asarray(ids)][:, self.r0 * self.nb:self.r1 * self.nb]).reshape(-1, C.BYTES[self.ty])
        d, ls, w = C.fields(self.ty, b)
        k, r = len(ids), self.r1 - self.r0
        return d.reshape(k, r, self.nb), ls.reshape(k, r, self.nb, 8), w.reshape(k, r, self.cols)

    def dequant(self, ids):
        return dequant(self.ty, *self.get(ids))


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
    """layer L's FFN (default the last trunk layer) and the head, as torch tensors on dev; full=False: the router
    and the routed banks' GT fields only (a layer whose chosen experts train)"""
    def __init__(self, s, gtcal, dev, L=None, full=True):
        L = s.n_layer - 1 if L is None else L
        E, F, NE = s.E, s.F, s.NE
        self.s, self.L, self.dev = s, L, dev
        t = lambda a: torch.from_numpy(np.array(a, np.float32)).to(dev)
        self.coded = lambda name: s.ts[name]["type"] not in (0, 1, 30)
        self.router = t(s.decode(gtcal, f"blk.{L}.ffn_gate_inp.weight", E))                  # [NE, E]
        merged = f"blk.{L}.ffn_gate_up_exps.weight" in s.ts
        self.bank = {}
        if merged:
            self.bank["gate"] = s.bank(f"blk.{L}.ffn_gate_up_exps.weight", 2 * F, E, 0, F)
            self.bank["up"] = s.bank(f"blk.{L}.ffn_gate_up_exps.weight", 2 * F, E, F, 2 * F)
        else:
            for nm in ("gate", "up"): self.bank[nm] = s.bank(f"blk.{L}.ffn_{nm}_exps.weight", F, E)
        self.bank["down"] = s.bank(f"blk.{L}.ffn_down_exps.weight", E, F)
        self.rot_in = self.rot_mid = s.rot                                                     # both banks are edition 3 here
        self.c_router = self.coded(f"blk.{L}.ffn_gate_inp.weight")
        if not full: return
        self.W = {}                                                                            # [NE, rows, cols]
        for nm, b in self.bank.items():
            self.W[nm] = torch.empty(NE, b.r1 - b.r0, b.cols, device=dev)
            for e0 in range(0, NE, 16): self.W[nm][e0:e0 + 16] = t(b.dequant(range(e0, min(e0 + 16, NE))))
        Fs = s.kv["qwen4exp.expert_shared_feed_forward_length"]
        self.sh_gate = t(s.decode(gtcal, f"blk.{L}.ffn_gate_shexp.weight", E))               # [Fs, E]
        self.sh_up = t(s.decode(gtcal, f"blk.{L}.ffn_up_shexp.weight", E))
        self.sh_down = t(s.decode(gtcal, f"blk.{L}.ffn_down_shexp.weight", Fs))              # [E, Fs]
        self.sh_g = t(s.decode(gtcal, f"blk.{L}.ffn_gate_inp_shexp.weight", E))              # [1, E]
        self.c_sg = self.coded(f"blk.{L}.ffn_gate_inp_shexp.weight")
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
    """the records of a gtcal tap-res file (GTRES1, one layer; GTRES2, several): (layers, per line (res [n, hc, E]
    of the last layer, inject [n, k, hc], cur [n, k, E] of each layer)); the last layer must be the last trunk layer"""
    with open(path, "rb") as f:
        head = f.readline().split()
        if head[0] not in (b"GTRES1", b"GTRES2"): raise SystemExit(f"refused: {path} is not a gtcal tap-res file")
        E, hc, n_lines = map(int, head[1:4])
        Ls = [int(head[4])] if head[0] == b"GTRES1" else [int(x) for x in head[5:5 + int(head[4])]]
        if (E, hc, Ls[-1]) != (s.E, s.hc, s.n_layer - 1): raise SystemExit(f"refused: {path} taps up to layer {Ls[-1]}; the trainer takes the last trunk layer, {s.n_layer - 1}")
        k = len(Ls); r = k * (hc + E) + hc * E
        out = []
        for _ in range(n_lines):
            n = int(np.frombuffer(f.read(4), np.int32)[0])
            x = np.frombuffer(f.read(4 * r * n), np.float32).reshape(n, r)
            if k == 1: out.append((x[:, :hc * E].reshape(n, hc, E), x[:, hc * E:hc * E + hc].reshape(n, 1, hc), x[:, hc * E + hc:].reshape(n, 1, E)))
            else:
                y = x[:, :k * (hc + E)].reshape(n, k, hc + E)
                out.append((x[:, k * (hc + E):].reshape(n, hc, E), y[:, :, :hc], y[:, :, hc:]))
    return Ls, out


def cmd_logits(a, check=False):
    s = Set(a.set)
    lay = Layer(s, a.gtcal, a.dev)
    patch = lay.mod(a.mod) if a.mod else None
    rows = []
    Ls, recs = taps(a.taps, s)
    if len(Ls) != 1: raise SystemExit("refused: logits and check take a one-layer tap file (GTRES1)")
    with torch.no_grad():
        for res, inj, cur in recs:
            if len(cur): rows.append(lay.logits(torch.from_numpy(res).to(a.dev), torch.from_numpy(inj[:, 0]).to(a.dev), torch.from_numpy(cur[:, 0]).to(a.dev), patch).cpu().numpy())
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
    """per tap line, an int array of one value a record (plan.kinds, plan.next)"""
    K = [np.array(l.split(), np.int64) for l in open(path) if l.strip()]
    if len(K) != len(recs) or any(len(k) != len(r[2]) for k, r in zip(K, recs)):
        raise SystemExit(f"refused: {path} needs one value a record on a line for each tap line")
    return K


def cmd_plan(a):
    import random
    A = TH.Answers(a.tok, a.model)
    brk = {i for i, p in enumerate(A.pieces) if p.strip(b"\n") == b"" and p.count(b"\n") >= 2}
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(0)
    lines, ats, kds, nxs, st = [], [], [], [], dict(answers=0, correct=0, unclosed=0, with_close=0, with_close_unclosed=0, close=0, keep=0, keep_break=0, keep_wrong=0, saved_ids=0, think_ids=0)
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
                L = TH.last_named(A.text(ans[:j + 1]))
                if L is None: at.append(j); kd.append(2); continue
                if not TH.DOUBT.match(A.text(ans[j + 1:j + 24])): continue
                at.append(j); kd.append(1 if L == gold else 2)
                if L == gold: first = j if first is None else first
                else: st["keep_wrong"] += 1
            for j in rng.sample(range(k), min(a.random, k)):
                if j not in at: at.append(j); kd.append(0)
            if not at: continue
            o = sorted(range(len(at)), key=lambda i: at[i])
            lines.append(" ".join(p) + " " + " ".join(map(str, ans)))
            ats.append(" ".join(str(len(p) + at[i]) for i in o)); kds.append(" ".join(str(kd[i]) for i in o))
            nxs.append(" ".join(str(A.close if kd[i] == 1 else ans[at[i] + 1] if at[i] + 1 < len(ans) else -1) for i in o))
            st["close"] += kd.count(1); st["keep_break"] += kd.count(2); st["keep"] += kd.count(0) + kd.count(2)
            if first is not None: st["with_close"] += 1; st["with_close_unclosed"] += not r["closed"]; st["saved_ids"] += k - first
    for nm, rows in (("plan.ids", lines), ("plan.at", ats), ("plan.kinds", kds), ("plan.next", nxs)):
        with open(os.path.join(a.out, nm), "w") as f: f.write("\n".join(rows) + "\n")
    st["saved_fraction"] = st["saved_ids"] / max(st["think_ids"], 1)
    with open(os.path.join(a.out, "plan.json"), "w") as f: json.dump(st, f, indent=1)
    log(json.dumps(st))


def cmd_best(a):
    """the points to train at from several draws of the same training questions: per question the shortest
    closed draw whose last 'Answer: X' is the reference (verified), none when no draw is; its position before
    </think> (kind 1), its paragraph breaks inside the thinking (kind 2) and R random positions of the whole
    answer (kind 0); plan.next holds the token the draw took next at each"""
    import random
    A = TH.Answers(a.tok, a.model)
    brk = {i for i, p in enumerate(A.pieces) if p.strip(b"\n") == b"" and p.count(b"\n") >= 2}
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(0)
    by = {}                                     # task -> [(think ids, draw order, prompt, answer ids)] of right draws
    st = dict(questions=0, draws=0, closed=0, right=0, with_right=0, close=0, breaks=0, keep=0, think_ids_first=0, think_ids_chosen=0)
    first = {}
    for d, bench in enumerate(a.benches):
        if not bench.startswith("osci-"): raise SystemExit(f"refused: {bench}: best takes training slices (osci-...) only")
        P = [l.split() for l in open(os.path.join(a.dir, bench + ".ids")) if l.strip()]
        T = [l.rstrip("\n").split("\t") for l in open(os.path.join(a.dir, bench + ".tasks")) if l.strip()]
        R = A.read(a.dir, bench, len(P))
        Aid = [[int(x) for x in l.split()] for l in open(os.path.join(a.dir, bench + ".answers")) if l.strip()]
        for n, (p, (task, gold), r, ans) in enumerate(zip(P, T, R, Aid)):
            st["draws"] += 1; st["closed"] += r["closed"]
            first.setdefault(task, r["think_ids"]); by.setdefault(task, [])
            m = re.findall(r"Answer\s*:\s*\$?\(?([ABCD])\b", r["answer"]) if r["closed"] else []
            if m and m[-1] == gold: st["right"] += 1; by[task].append((r["think_ids"], d, n, p, ans))
    lines, ats, kds, nxs = [], [], [], []
    for task in sorted(by):
        st["questions"] += 1; st["think_ids_first"] += first[task]
        if not by[task]: st["think_ids_chosen"] += first[task]; continue
        k, _, _, p, ans = min(by[task])
        st["with_right"] += 1; st["think_ids_chosen"] += k
        at = {k - 1: 1}
        for j in range(k - 1):
            if ans[j] in brk: at[j] = 2
        for j in rng.sample(range(len(ans) - 1), min(a.random, len(ans) - 1)): at.setdefault(j, 0)
        o = sorted(at)
        lines.append(" ".join(p) + " " + " ".join(map(str, ans)))
        ats.append(" ".join(str(len(p) + j) for j in o)); kds.append(" ".join(str(at[j]) for j in o))
        nxs.append(" ".join(str(ans[j + 1]) for j in o))
        st["close"] += 1; st["breaks"] += sum(v == 2 for v in at.values()); st["keep"] += sum(v == 0 for v in at.values())
    if not lines: raise SystemExit("refused: no question has a right closed draw")
    for nm, rows in (("plan.ids", lines), ("plan.at", ats), ("plan.kinds", kds), ("plan.next", nxs)):
        with open(os.path.join(a.out, nm), "w") as f: f.write("\n".join(rows) + "\n")
    st["saved_fraction"] = 1 - st["think_ids_chosen"] / max(st["think_ids_first"], 1)
    with open(os.path.join(a.out, "plan.json"), "w") as f: json.dump(st, f, indent=1)
    log(json.dumps(st))


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


class Patch(torch.nn.Module):
    """per layer L of lays, its chosen experts' trits t (integers held as floats, the gradient's leaves) on the
    base's scales s = d * ls (per run of 32): W = t * s. Keys name + "_" + L (gate_39)."""
    def __init__(self, lays, ids):
        super().__init__()
        self.ids, self.lays = ids, lays
        self.s, self.t, self.lv, self.t0 = {}, torch.nn.ParameterDict(), {}, {}
        for L, lay in lays.items():
            for nm in ("gate", "up", "down"):
                b = lay.bank[nm]; d, ls, w = b.get(ids[L])
                k = f"{nm}_{L}"
                sc = (d.astype(np.float32)[..., None] * ls.astype(np.float32)).astype(np.float32)
                self.s[k] = torch.from_numpy(np.repeat(sc.reshape(*sc.shape[:2], -1), 32, -1)).to(lay.dev)
                self.t0[k] = torch.from_numpy(w.astype(np.float32)).to(lay.dev)
                self.t[k] = torch.nn.Parameter(self.t0[k].clone())
                self.lv[k] = C.LEVELS[b.ty]

    def weights(self, base=False):
        """{L: {expert: (gate, up, down)}}, the patched weights (base: the base's)"""
        out = {}
        for L in self.lays:
            W = {nm: (self.t0 if base else self.t)[f"{nm}_{L}"] * self.s[f"{nm}_{L}"] for nm in ("gate", "up", "down")}
            out[L] = {e: (W["gate"][k], W["up"][k], W["down"][k]) for k, e in enumerate(self.ids[L])}
        return out

    def moved(self):
        return sum(int((self.t[k] != self.t0[k]).sum()) for k in self.t)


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
            if t.grad is None: t.grad = torch.zeros_like(t)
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


def mod_bytes(s, lays, k):
    """bytes of a patch mod's tensors with k experts in each of lays"""
    E, F = s.E, s.F
    return sum(k * (rows * cols // 256) * C.BYTES[lay.bank[nm].ty] for lay in lays.values()
               for nm, rows, cols in (("gate", F, E), ("up", F, E), ("down", E, F)))


def cmd_train(a):
    """The FFNs of the tapped layers (the last trunk layer and any before it) change in K experts each. The
    logits of a patched model are taken as head(R + sum over layers of (FFN'(cur) - FFN(cur)) * 2 sigmoid(inject)),
    R the base's residual streams after the last layer: exact for the last layer, and for an earlier one its
    change's direct path to the head (the residual streams only add; the later layers' answer to the change
    is left out). The mod is judged on the dev slices, run by Datum, so that approximation does not reach a grade."""
    s = Set(a.set)
    Ls, recs = taps(a.taps, s)
    kd = kinds(a.kinds, recs); nx = kinds(a.next, recs)
    dev = a.dev
    keep = [j for j in range(len(recs)) if len(recs[j][2])]
    cat = lambda i: torch.from_numpy(np.concatenate([recs[j][i] for j in keep])).to(dev)
    res, inj, cur = cat(0), cat(1), cat(2)                                  # [N, hc, E], [N, k, hc], [N, k, E]
    del recs
    kind = torch.from_numpy(np.concatenate([kd[j] for j in keep])).to(dev)
    nxt = torch.from_numpy(np.concatenate([nx[j] for j in keep])).to(dev)
    kind = torch.where((kind > 0) & (nxt < 0), torch.zeros_like(kind), kind)                  # no next token: a keep point
    line = torch.from_numpy(np.concatenate([np.full(len(kd[j]), j) for j in keep])).to(dev)
    held = (line % 4 == 3)                                                                       # a fourth of the lines
    last = Layer(s, a.gtcal, dev)
    with torch.no_grad():                                                  # R: the base's streams after the last layer
        R = torch.empty_like(res)
        for i in range(0, len(res), a.batch):
            sl = slice(i, i + a.batch)
            R[sl] = res[sl] + last.ffn(cur[sl, -1])[:, None, :] * (2 * torch.sigmoid(inj[sl, -1]))[:, :, None]
    del res, last.W
    if dev == "cuda": torch.cuda.empty_cache()
    head = last.head
    lays = {L: (last if L == Ls[-1] else Layer(s, a.gtcal, dev, L, full=False)) for L in Ls}
    dec = (kind > 0) & ~held
    log(f"layers {Ls}: {len(cur)} records ({int((kind == 1).sum())} close points, {int((kind == 2).sum())} breaks), {int(held.sum())} held out")
    pick, gw, ids, mass_of = {}, {}, {}, {}
    with torch.no_grad():
        for j, L in enumerate(Ls):
            pick[L], gw[L] = lays[L].route(cur[:, j])
            mass = mass_of[L] = torch.zeros(s.NE, device=dev).index_add_(0, pick[L][dec].reshape(-1), gw[L][dec].reshape(-1))
            ids[L] = sorted(torch.argsort(mass, descending=True)[:a.experts].tolist())
            cover = float(torch.isin(pick[L][kind > 0], torch.tensor(ids[L], device=dev)).any(-1).float().mean())
            log(f"layer {L}: experts {ids[L]}; {cover:.3f} of the decision points route to one of them")
    K = a.experts
    while K > 0 and mod_bytes(s, lays, K) > a.max_mb * 2 ** 20: K -= 1
    if not K: raise SystemExit(f"refused: one expert in each of {len(Ls)} layers is over --max-mb {a.max_mb}")
    if K < a.experts:
        log(f"{a.experts} experts a layer would make a {mod_bytes(s, lays, a.experts) / 2 ** 20:.1f} MiB mod, over --max-mb {a.max_mb}: {K} a layer")
        ids = {L: sorted(sorted(e, key=lambda x: -float(mass_of[L][x]))[:K]) for L, e in ids.items()}
    log(f"mod tensors {mod_bytes(s, lays, K) / 2 ** 20:.1f} MiB")
    patch = Patch(lays, ids)
    flipper = Flipper(patch, a.flips, a.beta)
    W0 = patch.weights(base=True)

    def streams(idx, W):
        out = R[idx]
        for j, L in enumerate(Ls):
            lay, c = lays[L], cur[idx, j]
            xr = fwht64(c) if lay.rot_in else c
            P, G = pick[L][idx], gw[L][idx]
            d = torch.zeros_like(c)
            for e in ids[L]:
                n_, k_ = (P == e).nonzero(as_tuple=True)
                if not len(n_): continue
                with torch.no_grad(): f0 = lay.expert(W0[L][e], c[n_], xr[n_])
                d = d.index_put((n_,), (lay.expert(W[L][e], c[n_], xr[n_]) - f0) * G[n_, k_][:, None], accumulate=True)
            out = out + d[:, None, :] * (2 * torch.sigmoid(inj[idx, j]))[:, :, None]
        return out

    def loss_of(idx, W):
        lp = torch.log_softmax(head(streams(idx, W)), -1)
        with torch.no_grad(): p0 = torch.softmax(head(R[idx]), -1)          # the base, recomputed (a cache would be V a record)
        k = kind[idx]
        t = torch.where((k > 0)[:, None], (1 - a.alpha) * p0, p0)
        r = torch.nonzero(k > 0).reshape(-1)
        t[r, nxt[idx][r]] += a.alpha
        kl = (t * (torch.log(t.clamp_min(1e-30)) - lp)).sum(-1)
        wt = torch.where(k == 1, torch.full_like(kl, a.close_weight), torch.where(k == 2, torch.full_like(kl, a.break_weight), torch.ones_like(kl)))
        return (kl * wt).sum() / wt.sum(), kl, lp, p0

    def report(tag):
        """held out: KL to the base at keep points; the mean log-probability gain of the draw's next token at
        decision points (close and breaks); mean P(close) at close points and at breaks"""
        with torch.no_grad():
            W = patch.weights(); kl0, gain, n0, nd, pc, n = 0.0, 0.0, 0, 0, [0.0, 0.0, 0.0], [0, 0, 0]
            for i in range(0, len(cur), a.batch):
                idx = torch.arange(i, min(i + a.batch, len(cur)), device=dev)
                idx = idx[held[idx]]
                if not len(idx): continue
                _, kl, lp, p0 = loss_of(idx, W)
                k = kind[idx]
                m = k == 0; kl0 += float(kl[m].sum()); n0 += int(m.sum())
                m = k > 0
                if m.any():
                    r = torch.nonzero(m).reshape(-1); y = nxt[idx][r]
                    gain += float((lp[r, y] - torch.log(p0[r, y].clamp_min(1e-30))).sum()); nd += len(r)
                for c in (1, 2):
                    m = k == c; pc[c] += float(lp[m, a.close].exp().sum()); n[c] += int(m.sum())
            kl0 /= max(n0, 1); gain /= max(nd, 1); pc = [x / max(y, 1) for x, y in zip(pc, n)]
            log(f"{tag}: held out KL at keep points {kl0:.5f} nats ({n0}); log-prob gain at decision points {gain:+.5f} ({nd}); "
                f"P(close) at close points {pc[1]:.4f} ({n[1]}), at breaks {pc[2]:.4f} ({n[2]})")
            return kl0, gain

    report("base")
    best = (0.0, 0, None)
    train = torch.nonzero(~held).reshape(-1)
    g = torch.Generator(device="cpu").manual_seed(0)
    for step in range(1, a.steps + 1):
        idx = train[torch.randint(len(train), (a.batch,), generator=g).to(dev)]
        loss = loss_of(idx, patch.weights())[0]
        loss.backward(); flipper.step(flip=step > a.warm)
        if step % max(a.steps // 10, 1) == 0:
            log(f"step {step}: loss {loss.item():.5f}, trits moved {patch.moved()}")
        if step % a.every == 0:
            kl, gain = report(f"step {step}")
            if kl <= a.kl_budget and gain > max(best[0], 1e-6) and patch.moved():
                best = (gain, step, {nm: t.detach().clone() for nm, t in patch.t.items()})
    if not best[1]: raise SystemExit(f"refused: no step kept held-out KL at keep points within {a.kl_budget} nats and raised the held-out log-probability of the draws' decisions; no mod written")
    with torch.no_grad():
        for nm, t in best[2].items(): patch.t[nm].copy_(t)
    log(f"kept step {best[1]}: the largest held-out log-probability gain at decision points ({best[0]:+.5f}) with KL at keep points within {a.kl_budget} nats")
    report("patched")
    write_mod(a, s, lays, patch, ids)


def cmd_probe(a):
    """Datum's logits under the mod (m3 or m2 --logits, a pipe or a file) for some lines of the tap file, against
    the trainer's: at those lines' records, the base's, the trainer's and Datum's log-probability of the plan.next
    token at decision points, P(close) at close points and at breaks, KL to the base at keep points, and the
    correlation of the two changes of the logits. Datum's rows come line by line, every position of each line."""
    s = Set(a.set)
    Ls, recs = taps(a.taps, s)
    kd = kinds(a.kinds, recs); nx = kinds(a.next, recs)
    at = [[int(x) for x in l.split()] for l in open(a.at) if l.strip()]
    lens = [len(l.split()) for l in open(a.ids) if l.strip()]
    lines = [int(x) for x in a.lines.split(",")]
    dev = a.dev
    last = Layer(s, a.gtcal, dev)
    lays = {L: (last if L == Ls[-1] else Layer(s, a.gtcal, dev, L, full=False)) for L in Ls}
    patch = {L: lay.mod(a.mod) for L, lay in lays.items()}
    V = len(last.out)
    tot = dict(records=0, decision=0, keep=0, close=0, breaks=0)
    acc = {k: 0.0 for k in ("lp_base", "lp_pred", "lp_real", "pc_close_base", "pc_close_pred", "pc_close_real",
                            "pc_break_base", "pc_break_pred", "pc_break_real", "kl_pred", "kl_real")}
    dr_all, dp_all = [], []
    f = open(a.logits, "rb")
    for ln in lines:
        res, inj, cur = (torch.from_numpy(x.copy()).to(dev) for x in recs[ln])
        want = {p: i for i, p in enumerate(at[ln])}
        real = torch.empty(len(want), V, device=dev)
        for pos in range(lens[ln]):
            row = f.read(4 * V)
            if len(row) != 4 * V: raise SystemExit(f"refused: the logits end inside line {ln} (position {pos} of {lens[ln]})")
            if pos in want: real[want[pos]] = torch.from_numpy(np.frombuffer(row, np.float32).copy()).to(dev)
        with torch.no_grad():
            R = res + last.ffn(cur[:, -1])[:, None, :] * (2 * torch.sigmoid(inj[:, -1]))[:, :, None]
            o = R.clone()
            for j, L in enumerate(Ls):
                lay, c, P = lays[L], cur[:, j], patch[L]
                if not P: continue
                xr = fwht64(c) if lay.rot_in else c
                pk, g = lay.route(c); d = torch.zeros_like(c)
                for e, W in P.items():
                    n_, k_ = (pk == e).nonzero(as_tuple=True)
                    if not len(n_): continue
                    W0 = tuple(torch.from_numpy(lay.bank[nm].dequant([e])[0]).to(dev) for nm in ("gate", "up", "down"))
                    d = d.index_put((n_,), (lay.expert(W, c[n_], xr[n_]) - lay.expert(W0, c[n_], xr[n_])) * g[n_, k_][:, None], accumulate=True)
                o = o + d[:, None, :] * (2 * torch.sigmoid(inj[:, j]))[:, :, None]
            lb, lpd = last.head(R), last.head(o)
            dr_all.append((real - lb).reshape(-1)[::97].cpu()); dp_all.append((lpd - lb).reshape(-1)[::97].cpu())
            L0, L1, L2 = (torch.log_softmax(x, -1) for x in (lb, lpd, real))
            k = torch.from_numpy(kd[ln]).to(dev); y = torch.from_numpy(nx[ln]).to(dev)
            k = torch.where((k > 0) & (y < 0), torch.zeros_like(k), k)
            tot["records"] += len(k)
            r = torch.nonzero(k > 0).reshape(-1); tot["decision"] += len(r)
            for nm, Lx in (("base", L0), ("pred", L1), ("real", L2)):
                acc["lp_" + nm] += float(Lx[r, y[r]].sum())
                acc["pc_close_" + nm] += float(Lx[k == 1, a.close].exp().sum()); acc["pc_break_" + nm] += float(Lx[k == 2, a.close].exp().sum())
            m = k == 0; tot["keep"] += int(m.sum()); tot["close"] += int((k == 1).sum()); tot["breaks"] += int((k == 2).sum())
            p0 = L0[m].exp()
            acc["kl_pred"] += float((p0 * (L0[m] - L1[m])).sum()); acc["kl_real"] += float((p0 * (L0[m] - L2[m])).sum())
    if f.read(1): raise SystemExit("refused: the logits hold more rows than the lines")
    dr, dp = torch.cat(dr_all).double(), torch.cat(dp_all).double()
    out = dict(lines=lines, **tot,
               logprob_gain_pred=(acc["lp_pred"] - acc["lp_base"]) / max(tot["decision"], 1),
               logprob_gain_real=(acc["lp_real"] - acc["lp_base"]) / max(tot["decision"], 1),
               kl_keep_pred=acc["kl_pred"] / max(tot["keep"], 1), kl_keep_real=acc["kl_real"] / max(tot["keep"], 1),
               **{f"p_close_at_{w}_{nm}": acc[f"pc_{w}_{nm}"] / max(tot["close" if w == "close" else "breaks"], 1)
                  for w in ("close", "break") for nm in ("base", "pred", "real")},
               change_correlation=float(torch.corrcoef(torch.stack([dr, dp]))[0, 1]),
               change_norm_ratio_real_over_pred=float(dr.norm() / dp.norm().clamp_min(1e-30)))
    with open(a.out, "w") as g_: json.dump(out, g_, indent=1)
    log(json.dumps(out))


def write_mod(a, s, lays, patch, ids):
    os.makedirs(a.out, exist_ok=True)
    E, F = s.E, s.F
    path = os.path.join(a.out, f"{a.name}.mod.dpf")
    w = G.Writer(path, 64)
    w.kv("datum.gt.law_edition", G.U32, 3)
    w.kv("datum.mod.version", G.U32, 1)
    w.kv("datum.mod.name", G.STR, a.name)
    w.kv("datum.mod.base_sha256", G.STR, a.base_sha or sha256_file(s.paths[0]))
    w.kv("datum.mod.mode", G.STR, "patch")
    w.kv("datum.mod.layers", G.ARR, (G.U32, sorted(lays)))
    for L in sorted(lays):
        lay, e = lays[L], ids[L]; K = len(e)
        w.tensor(f"blk.{L}.mod.expert_ids", [K], 26, np.array(e, np.int32).tobytes(), nbytes_=4 * K)
        for nm, rows, cols in (("gate", F, E), ("up", F, E), ("down", E, F)):
            b = lay.bank[nm]; d, ls, _ = b.get(e); ty = b.ty
            t = patch.t[f"{nm}_{L}"].detach().cpu().numpy().astype(np.int32)
            raw = C.encode(ty, d.reshape(-1).astype(np.float16), ls.reshape(-1, 8), t.reshape(-1, 256))
            w.tensor(f"blk.{L}.mod.ffn_{nm}_exps.weight", [cols, rows, K], ty, raw.tobytes(), nbytes_=raw.size)
    w.close()
    log(f"wrote {path} ({os.path.getsize(path)} bytes)")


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
    q = sub.add_parser("best")
    q.add_argument("--tok", required=True); q.add_argument("--model", required=True); q.add_argument("--out", required=True)
    q.add_argument("--random", type=int, default=64); q.add_argument("dir"); q.add_argument("benches", nargs="+")
    q = sub.add_parser("probe")
    q.add_argument("--gtcal", required=True); q.add_argument("--taps", required=True); q.add_argument("--kinds", required=True)
    q.add_argument("--next", required=True); q.add_argument("--at", required=True); q.add_argument("--ids", required=True)
    q.add_argument("--lines", required=True); q.add_argument("--mod", required=True); q.add_argument("--logits", required=True)
    q.add_argument("--close", type=int, required=True); q.add_argument("--out", required=True)
    q.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    q.add_argument("set", nargs="+")
    q = sub.add_parser("train")
    q.add_argument("--gtcal", required=True); q.add_argument("--taps", required=True); q.add_argument("--kinds", required=True)
    q.add_argument("--next", required=True); q.add_argument("--close", type=int, required=True); q.add_argument("--out", required=True)
    q.add_argument("--experts", type=int, default=8); q.add_argument("--max-mb", type=float, default=64.0); q.add_argument("--steps", type=int, default=300)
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
    elif a.cmd == "best": cmd_best(a)
    elif a.cmd == "probe": cmd_probe(a)


if __name__ == "__main__":
    main()
