#!/usr/bin/env python3
"""Held-out NLL of the upstream BF16 checkpoint on the ids Datum scores, for the gap of a Datum file to BF16.
usage: heldout_bf16.py MODEL_DIR IDS [NAME=NLL.npz ...]
MODEL_DIR is a local copy of Qwen/Qwen4-35B-A3B (transformers with qwen4_moe, torch with a card that holds
the BF16 weights). IDS holds one sequence of ids a line (tools/gt_corpus.py, calib.ids); each sequence is
scored alone from position 0, every position but the last, as tools/g0.sh does, so position k of the result
pairs with position k of a Datum receipt (receipts/r3/heldout-nll*.npz). Prints one JSON receipt: the mean,
the SHA-256 of the per-position NLL (float64), per-sequence means, and for each NAME the paired difference
NAME - BF16 with its standard error by position and by sequence. Not part of the law: BF16 on a card is
not bit-exact, so the digest is a record, not a pin."""
import hashlib, json, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM

model_dir, ids_path = sys.argv[1], sys.argv[2]
seqs = [list(map(int, l.split())) for l in open(ids_path)]
ids_sha = hashlib.sha256(open(ids_path, "rb").read()).hexdigest()
t0 = time.time()
m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda")
m.eval()
t1 = time.time()
per = []
with torch.no_grad():
    for s in seqs:
        x = torch.tensor([s], device="cuda")
        lp = torch.log_softmax(m(input_ids=x).logits[0, :-1].float(), dim=-1)
        per.append((-lp.gather(1, x[0, 1:, None])[:, 0]).double().cpu().numpy())
t2 = time.time()
nll = np.concatenate(per)
rep = dict(ids_sha256=ids_sha, sequences=len(seqs), positions=int(nll.size), bf16_nll=float(nll.mean()),
           bf16_digest=hashlib.sha256(nll.tobytes()).hexdigest(), per_sequence=[float(p.mean()) for p in per],
           torch=torch.__version__, device=torch.cuda.get_device_name(0), load_s=round(t1 - t0, 1), score_s=round(t2 - t1, 1))
for a in sys.argv[3:]:
    name, path = a.split("=", 1)
    o = np.load(path)["nll"]
    if o.size != nll.size:
        rep[name] = f"refused: {o.size} positions, not {nll.size}"
        continue
    d = o - nll
    k = [len(s) - 1 for s in seqs]
    dt = np.array([x.mean() for x in np.split(d, np.cumsum(k)[:-1])])
    rep[name] = dict(nll=float(o.mean()), minus_bf16=float(d.mean()), se_positions=float(d.std(ddof=1) / np.sqrt(d.size)),
                     se_sequences=float(dt.std(ddof=1) / np.sqrt(dt.size)))
print(json.dumps(rep, indent=1))
