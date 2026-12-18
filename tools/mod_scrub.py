#!/usr/bin/env python3
"""Scrub for the Mods (LAW L-9): no training or calibration sequence may hold an evaluation question. Python standard
library only.

  mod_scrub.py --eval A.ids [B.ids ...] --scan C.ids [D.ids ...] [--n 13] [--common 5] [--json OUT] [--clean OUT.ids]
      Every --eval file is one prompt a line of model ids (tools/think.py prompts, both the dev slices and
      --holdout, so the 540 held-out questions are on the list too); every --scan file is one sequence a line
      (tools/gt_corpus.py calib.ids, a training set). The index holds each run of N ids of an eval prompt that
      appears in at most COMMON prompts and touches no id of a run shared by more: such runs are chat layout or a
      bench's fixed instructions, not a question, and a run that crosses from them into a question's first words
      is no question either (a training slice in a bench's layout shares those). A scan sequence hits when any of
      its runs is in the index. Prints each hit (file, line, the eval prompt it shares most runs with, how many)
      and a summary; --json writes the receipt (SHA-256 of every file,
      counts, hits); --clean writes the scan sequences without the hits, in order. Exit status 1 when anything hit.
The ids come from the model's own tokenizer on both sides, so a question copied into other text keeps its inner runs.
"""
import argparse, collections, hashlib, json, sys


def lines(path):
    with open(path) as f: return [tuple(map(int, l.split())) for l in f if l.strip()]


def sha(path):
    with open(path, "rb") as f: return hashlib.sha256(f.read()).hexdigest()


def runs(q, n):
    return {q[i:i + n] for i in range(len(q) - n + 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", nargs="+", required=True); p.add_argument("--scan", nargs="+", required=True)
    p.add_argument("--n", type=int, default=13); p.add_argument("--common", type=int, default=5)
    p.add_argument("--json"); p.add_argument("--clean")
    a = p.parse_args()
    seen = collections.defaultdict(set)                # run -> eval prompts holding it, as (file, line)
    E = [(f, i, q) for f in a.eval for i, q in enumerate(lines(f), 1)]
    n_eval = len(E)
    for f, i, q in E:
        for r in runs(q, a.n): seen[r].add((f, i))
    common = {r for r, w in seen.items() if len(w) > a.common}
    index = collections.defaultdict(set)               # runs wholly outside the common text of their prompt
    for f, i, q in E:
        lay = [False] * len(q)                         # ids under a common run: layout or a bench's instructions
        for k in range(len(q) - a.n + 1):
            if q[k:k + a.n] in common: lay[k:k + a.n] = [True] * a.n
        for k in range(len(q) - a.n + 1):
            if not any(lay[k:k + a.n]): index[q[k:k + a.n]].add((f, i))
    hits, kept, n_scan = [], [], 0
    for f in a.scan:
        for i, q in enumerate(lines(f), 1):
            n_scan += 1
            c = collections.Counter(w for r in runs(q, a.n) if r in index for w in index[r])
            if c:
                (ef, el), k = c.most_common(1)[0]
                hits.append(dict(file=f, line=i, eval_file=ef, eval_line=el, runs=k))
                print(f"hit {f}:{i} shares {k} runs of {a.n} ids with {ef}:{el}")
            else:
                kept.append(q)
    print(f"{n_scan} sequences scanned, {len(hits)} hit; index {len(index)} runs of {a.n} ids from {n_eval} eval prompts "
          f"({len(common)} common runs and the runs that touch them left out)")
    if a.clean:
        with open(a.clean, "w") as f:
            for q in kept: f.write(" ".join(map(str, q)) + "\n")
    if a.json:
        rep = dict(n=a.n, common=a.common, eval={f: sha(f) for f in a.eval}, scan={f: sha(f) for f in a.scan},
                   eval_prompts=n_eval, index_runs=len(index), common_runs=len(common),
                   sequences=n_scan, hits=hits)
        if a.clean: rep["clean"] = {a.clean: sha(a.clean)}
        with open(a.json, "w") as f: json.dump(rep, f, indent=1)
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
