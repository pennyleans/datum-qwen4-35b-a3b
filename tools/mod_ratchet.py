#!/usr/bin/env python3
"""Paired ratchet for the Mods (LAW L-9): a Mod against its base on the same dev slices, the same prompts and the
same seeds (tools/think.sh: prompt n draws with SEED + n, so each pair of answers shares its random stream and
differs only by the Mod). Python standard library only.

  mod_ratchet.py BASE_DIR MOD_DIR [--json OUT]
      For each BENCH.grade.json (tools/think.py grade) present in both: per task the pair (base, mod) of grades
      and think ids; the paired change in accuracy with its standard error, the tasks won and lost, and the
      paired change in think ids (median of the per-task ratios, mean difference). Omniscience is paired on its
      index (correct +1, incorrect -1, partial or not attempted 0), so an abstention that replaces a wrong answer
      counts, and also gives the change in its AA v5.0.2 points (10 accuracy + 5 (1 - hallucination)). A Mod is
      promoted when no slice loses more than 1 standard error, no slice's think ids grow, and either some slice
      gains at least 2 standard errors or every slice thinks at most 0.9 times as long (a speed Mod);
      the summary line says PROMOTE or HOLD, and why. The thresholds stand until DM-4's gate weights replace them.
Never tune on the 540-question Omniscience holdout: it runs once, after a Mod is promoted on the dev slices.
"""
import json, math, os, statistics, sys


def load(d, bench):
    with open(os.path.join(d, bench + ".grade.json")) as f: return json.load(f)


def pair(b, m):
    bt = {t["task"]: t for t in b["tasks"]}; mt = {t["task"]: t for t in m["tasks"]}
    if set(bt) != set(mt): raise SystemExit("refused: the two grade files hold different tasks")
    ks = sorted(bt)
    idx = "hallucination" in b["totals"]
    score = (lambda g: (g == "correct") - (g == "incorrect")) if idx else (lambda g: int(g == "correct"))
    n = len(ks); diff = [score(mt[k]["grade"]) - score(bt[k]["grade"]) for k in ks]
    win = sum(x > 0 for x in diff); loss = sum(x < 0 for x in diff); mean = sum(diff) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in diff) / (n - 1) / n) if n > 1 else 0.0
    ratio = [(mt[k]["think_ids"] + 1) / (bt[k]["think_ids"] + 1) for k in ks]
    out = dict(n=n, metric="index" if idx else "accuracy", base_accuracy=b["totals"]["accuracy"],
               mod_accuracy=m["totals"]["accuracy"], delta=mean, se=se,
               won=win, lost=loss, think_ratio_median=statistics.median(ratio),
               think_delta_mean=sum(mt[k]["think_ids"] - bt[k]["think_ids"] for k in ks) / n)
    if "aa_points" in b["totals"]: out["aa_points_delta"] = m["totals"]["aa_points"] - b["totals"]["aa_points"]
    return out


def main():
    a = sys.argv[1:]
    js = a[a.index("--json") + 1] if "--json" in a else None
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] != "--json")]
    if len(pos) != 2: raise SystemExit(__doc__)
    names = lambda d: {f[:-11] for f in os.listdir(d) if f.endswith(".grade.json")}
    benches = sorted(names(pos[0]) & names(pos[1]))
    if not benches: raise SystemExit("refused: no grade file in both")
    res = {b: pair(load(pos[0], b), load(pos[1], b)) for b in benches}
    for b, r in res.items(): print(b, json.dumps(r))
    gain = [b for b, r in res.items() if r["se"] and r["delta"] >= 2 * r["se"] or (not r["se"] and r["delta"] > 0)]
    drop = [b for b, r in res.items() if r["delta"] < -(r["se"] or 1e-9)]
    longer = [b for b, r in res.items() if r["think_ratio_median"] > 1.0]
    fast = all(r["think_ratio_median"] <= 0.9 for r in res.values())
    ok = (bool(gain) or fast) and not drop and not longer
    why = (f"gain on {gain or 'none'}; every slice 0.9x thinking or less: {'yes' if fast else 'no'}; "
           f"losses beyond 1 SE on {drop or 'none'}; longer thinking on {longer or 'none'}")
    print(("PROMOTE: " if ok else "HOLD: ") + why)
    if js:
        with open(js, "w") as f: json.dump(dict(benches=res, promote=ok, why=why, base=pos[0], mod=pos[1]), f, indent=1)


if __name__ == "__main__":
    main()
