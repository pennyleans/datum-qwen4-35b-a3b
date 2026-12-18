#!/usr/bin/env python3
"""Datum Pods ratchet (DP-3, gate 3): the A/B diff of a candidate pod's results against the incumbent's, Pareto
promotion, rollback, and a sealed per-task transition-matrix receipt for every decision.

  pod_ratchet.py run --runner CMD --suite FILE [--suite FILE ...] -o ANSWERS.jsonl
      the runner hook: CMD reads {"id", "prompt"} lines on stdin and writes {"id", "output"} lines (plus
      "tokens_sha256", the SHA-256 of the output token ids as little-endian uint32, when it has them) on stdout
  pod_ratchet.py grade --dev DEV.jsonl --guard GUARD.jsonl --answers ANSWERS.jsonl --nll NLL.json --pod NAME
                       --kind base|delta|splice [--domain D] [--pod-sha S] --base-sha S [--cint-build B] -o RESULTS.json
      dev tasks run in the Python sandbox (pod_pyfuzz.py) or through cintc and the SIR interpreter (pod_cintgen.py);
      NLL.json is {"positions", "mean_nats", "sha256" of the per-position float64 values, "slice_sha256" of the slice}
  pod_ratchet.py init LEDGER BASE_RESULTS.json        a ledger whose incumbent is the base
  pod_ratchet.py step LEDGER RESULTS.json             promote or reject; writes LEDGER/receipts/NNN-<pod>.json
  pod_ratchet.py rollback LEDGER --to STEP --reason TEXT
  pod_ratchet.py audit LEDGER RESULTS.json            a rerun of the incumbent must give the recorded results bit
                                                      for bit; when it does not, the ledger rolls back on its own
  pod_ratchet.py selftest --dev DEV.jsonl --guard GUARD.jsonl [--json OUT]
      planted pods: improving pods are promoted; a pod with one guard failure, a 94 % digest preservation, an NLL
      delta of +0.0011 nats, two more dev solves, or one changed out-of-domain digest from a splice pod is rejected

Results file (schema datum-pod-results-1), one per pod run:
  pod          {"name", "kind": "base" | "delta" | "splice", "domain": the pod's domain or null, "sha256": the pod file}
  base_sha256  the packed base model the pod rides on
  suites       {"dev", "guard", "nll"}: SHA-256 of the dev task file, of guard-128.jsonl and of the NLL slice
  dev          {task id: {"pass"}}
  guard        {prompt id: {"pass", "digest", "domain"}}
  digest_basis "tokens" (the runner's tokens_sha256) or "text" (SHA-256 of the output's UTF-8 bytes)
  nll          {"positions", "mean_nats", "sha256"}: the unseen slice (8,188 positions), as DP-4 scores it
  answers_sha256

Promotion (all three, against the incumbent unless named):
  1. dev solves rise by 3 or more tasks, or by 1.5 points or more of the dev set
  2. no guard prompt goes from pass to fail, and the guard digests of the prompts outside the pod's domain equal
     the base's on 95 % or more of them (a splice pod: on all of them); measured against the frozen base results,
     so drift cannot build up over a chain of pods
  3. the unseen NLL rises by 0.0010 nats or less (float tolerance 1e-12)
A rejected candidate leaves the incumbent in place. Two results that do not share base, suites, task ids, NLL
positions and digest basis are not compared (exit 2). Receipts carry no clock time, so two runs of the same steps
give the same bytes. They are digest-sealed (pod_scrub.seal); with POD_SIGN_KEY they are also ssh-signed."""
import argparse, hashlib, json, os, random, shlex, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pod_scrub  # noqa: E402

DEV_TASKS, DEV_POINTS = 3, 0.015
OOD_KEEP, SPLICE_KEEP = 0.95, 1.0
NLL_MAX, EPS = 0.0010, 1e-12
NS = "datum-pod-ratchet"


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_json(p, obj):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True, ensure_ascii=False); f.write("\n")


# ---- runner hook ----
def run_runner(cmd, suites, out):
    items = [dict(id=t["id"], prompt=t["prompt"]) for s in suites for t in read_jsonl(s)]
    p = subprocess.run(cmd if isinstance(cmd, list) else shlex.split(cmd), capture_output=True, text=True,
                       input="".join(json.dumps(i, sort_keys=True, ensure_ascii=False) + "\n" for i in items))
    if p.returncode: sys.exit(f"refused: the runner exited {p.returncode}: {p.stderr[-400:]}")
    got = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    ids = [g.get("id") for g in got]
    want = [i["id"] for i in items]
    if sorted(ids) != sorted(want): sys.exit(f"refused: the runner answered {len(ids)} ids for {len(want)} prompts, or not each once")
    order = {k: n for n, k in enumerate(want)}
    with open(out, "w", encoding="utf-8") as f:
        for g in sorted(got, key=lambda g: order[g["id"]]): f.write(json.dumps(g, sort_keys=True, ensure_ascii=False) + "\n")
    return len(got)


# ---- grade ----
def grade(dev, guard, answers, nll, pod, base_sha, cint_build=None):
    import pod_pyfuzz
    dt, gt = read_jsonl(dev), read_jsonl(guard)
    ans = {a["id"]: a for a in read_jsonl(answers)}
    text = {k: a.get("output") for k, a in ans.items()}
    passed = {}
    py = [t for t in dt if t.get("lang", "python") == "python"]
    ci = [t for t in dt if t.get("lang") == "cint"]
    passed.update(pod_pyfuzz.grade_tasks(py + gt, text))
    if ci:
        if not cint_build: sys.exit("refused: cint dev tasks need --cint-build")
        import pod_cintgen
        passed.update(pod_cintgen.grade_tasks(ci, text, cint_build))
    bases = {"tokens" if ans.get(t["id"], {}).get("tokens_sha256") else "text" for t in gt}
    if len(bases) != 1: sys.exit("refused: some guard answers carry tokens_sha256 and some do not")
    basis = bases.pop()

    def digest(i):
        a = ans.get(i)
        if a is None: return None
        return a["tokens_sha256"] if basis == "tokens" else sha_text(a.get("output") or "")
    n = json.load(open(nll))
    return dict(schema="datum-pod-results-1", pod=pod, base_sha256=base_sha,
                suites=dict(dev=sha_file(dev), guard=sha_file(guard), nll=n["slice_sha256"]),
                dev={t["id"]: dict(passed=bool(passed[t["id"]])) for t in dt},
                guard={t["id"]: dict(passed=bool(passed[t["id"]]), digest=digest(t["id"]), domain=t["domain"]) for t in gt},
                digest_basis=basis, nll=dict(positions=n["positions"], mean_nats=n["mean_nats"], sha256=n["sha256"]),
                answers_sha256=sha_file(answers))


# ---- decide ----
def comparable(a, b):
    why = [k for k, ok in (("base_sha256", a["base_sha256"] == b["base_sha256"]), ("suites", a["suites"] == b["suites"]),
                           ("dev ids", a["dev"].keys() == b["dev"].keys()), ("guard ids", a["guard"].keys() == b["guard"].keys()),
                           ("nll positions", a["nll"]["positions"] == b["nll"]["positions"]),
                           ("digest basis", a["digest_basis"] == b["digest_basis"])) if not ok]
    return why


def code(a, b):
    return ("P" if a else "F") + ("P" if b else "F")


def matrix(codes):
    m = {k: 0 for k in ("PP", "PF", "FP", "FF")}
    for c in codes.values(): m[c] += 1
    return m


def decide(base, inc, cand):
    """the A/B diff of cand against inc (and its guard digests against base): the receipt body without its seal"""
    for other in (inc, base):
        bad = comparable(other, cand)
        if bad: return None, bad
    n = len(cand["dev"])
    dcodes = {k: code(inc["dev"][k]["passed"], cand["dev"][k]["passed"]) for k in sorted(cand["dev"])}
    ds, dc = sum(v["passed"] for v in inc["dev"].values()), sum(v["passed"] for v in cand["dev"].values())
    rise = dc - ds
    r1 = rise >= DEV_TASKS or rise >= DEV_POINTS * n - EPS
    gcodes = {k: code(inc["guard"][k]["passed"], cand["guard"][k]["passed"]) for k in sorted(cand["guard"])}
    pf = sorted(k for k, c in gcodes.items() if c == "PF")
    dom, splice = cand["pod"].get("domain"), cand["pod"]["kind"] == "splice"
    ood = sorted(k for k, g in cand["guard"].items() if g["domain"] != dom)
    same = {k: ("same" if cand["guard"][k]["digest"] == base["guard"][k]["digest"] and cand["guard"][k]["digest"] else "changed")
            for k in sorted(cand["guard"])}
    kept = sum(same[k] == "same" for k in ood)
    need = SPLICE_KEEP if splice else OOD_KEEP
    frac = kept / len(ood) if ood else 1.0
    r2 = not pf and frac >= need - EPS
    dn = cand["nll"]["mean_nats"] - inc["nll"]["mean_nats"]
    r3 = dn <= NLL_MAX + EPS
    reasons = []
    if not r1: reasons.append(f"dev: {rise:+d} solves ({100 * rise / n:+.2f} points), needs +{DEV_TASKS} or +{100 * DEV_POINTS:.1f} points")
    if pf: reasons.append(f"guard: {len(pf)} pass to fail ({', '.join(pf[:8])})")
    if frac < need - EPS: reasons.append(f"guard: {kept}/{len(ood)} out-of-domain digests kept ({100 * frac:.2f} %), needs {100 * need:.0f} %")
    if not r3: reasons.append(f"nll: {dn:+.6f} nats, needs at most +{NLL_MAX:.4f}")
    sm = lambda r: {k: r[k] for k in ("schema", "pod", "base_sha256", "answers_sha256")} | {"results_sha256": pod_scrub.sha_bytes(pod_scrub.canon(r))}
    body = dict(schema="datum-pod-ratchet-1", tool_sha256=sha_file(os.path.abspath(__file__)),
                rules=dict(dev_tasks=DEV_TASKS, dev_points=DEV_POINTS, ood_digest_keep=OOD_KEEP, splice_digest_keep=SPLICE_KEEP,
                           nll_max_nats=NLL_MAX, guard_pass_to_fail=0, digest_reference="base", others_reference="incumbent"),
                suites=cand["suites"], base=sm(base), incumbent=sm(inc), candidate=sm(cand),
                dev=dict(tasks=n, incumbent=ds, candidate=dc, rise=rise, rise_points=round(100 * rise / n, 4), matrix=matrix(dcodes), ok=r1),
                guard=dict(prompts=len(gcodes), matrix=matrix(gcodes), pass_to_fail=pf, out_of_domain=len(ood), digests_kept=kept,
                           kept_fraction=round(frac, 6), need=need, ok=r2),
                nll=dict(positions=cand["nll"]["positions"], incumbent=inc["nll"]["mean_nats"], candidate=cand["nll"]["mean_nats"],
                         delta=round(dn, 9), ok=r3),
                transitions=dict(dev=dcodes, guard=gcodes, guard_digest_vs_base=same),
                decision="promote" if r1 and r2 and r3 else "reject", reasons=reasons)
    return body, []


# ---- ledger ----
def lpath(led, *p):
    return os.path.join(led, *p)


def load_ledger(led):
    return json.load(open(lpath(led, "ledger.json")))


def save_results(led, r):
    h = pod_scrub.sha_bytes(pod_scrub.canon(r))
    p = lpath(led, "results", h + ".json")
    if not os.path.exists(p): write_json(p, r)
    return h


def results_at(led, j, step):
    return json.load(open(lpath(led, "results", j["entries"][step]["results_sha256"] + ".json")))


def init(led, base_file):
    r = json.load(open(base_file))
    if r["pod"]["kind"] != "base": sys.exit("refused: the first results of a ledger are the base's (pod kind base)")
    if os.path.exists(lpath(led, "ledger.json")): sys.exit(f"refused: {led} already holds a ledger")
    h = save_results(led, r)
    j = dict(schema="datum-pod-ledger-1", base=0, incumbent=0,
             entries=[dict(step=0, action="init", pod=r["pod"]["name"], results_sha256=h, incumbent_after=0)])
    write_json(lpath(led, "ledger.json"), j)
    return j


def step(led, cand_file):
    j = load_ledger(led)
    cand = json.load(open(cand_file))
    base, inc = results_at(led, j, j["base"]), results_at(led, j, j["incumbent"])
    body, bad = decide(base, inc, cand)
    if body is None:
        print(f"refused: {cand['pod']['name']} does not share {', '.join(bad)} with the ledger's results"); return 2, None
    h = save_results(led, cand)
    n = len(j["entries"])
    body["ledger"] = dict(step=n, incumbent_step=j["incumbent"], incumbent_after=n if body["decision"] == "promote" else j["incumbent"])
    rec = pod_scrub.seal(body, NS)
    rp = lpath(led, "receipts", f"{n:03d}-{cand['pod']['name']}.json")
    write_json(rp, rec)
    j["entries"].append(dict(step=n, action=body["decision"], pod=cand["pod"]["name"], results_sha256=h,
                             receipt_sha256=rec["seal"]["body_sha256"], reasons=body["reasons"], incumbent_after=body["ledger"]["incumbent_after"]))
    j["incumbent"] = body["ledger"]["incumbent_after"]
    write_json(lpath(led, "ledger.json"), j)
    print(f"{body['decision']}: {cand['pod']['name']} (dev {body['dev']['rise']:+d}, guard pass to fail {len(body['guard']['pass_to_fail'])}, "
          f"out-of-domain digests {body['guard']['digests_kept']}/{body['guard']['out_of_domain']}, nll {body['nll']['delta']:+.6f})"
          + ("" if not body["reasons"] else "; " + "; ".join(body["reasons"])))
    return 0, rec


def promoted_before(j, s):
    """the promoted (or init) step the incumbent held before step s"""
    for e in reversed(j["entries"][:s]):
        if e["action"] in ("init", "promote") and not e.get("rolled_back"): return e["step"]
    return j["base"]


def rollback(led, to, reason):
    j = load_ledger(led)
    if not (0 <= to < len(j["entries"])) or j["entries"][to]["action"] not in ("init", "promote"):
        sys.exit(f"refused: step {to} is not an init or a promotion")
    for e in j["entries"]:
        if e["action"] == "promote" and e["step"] > to: e["rolled_back"] = True
    n = len(j["entries"])
    j["entries"].append(dict(step=n, action="rollback", pod=j["entries"][to]["pod"], results_sha256=j["entries"][to]["results_sha256"],
                             reasons=[reason], incumbent_after=to))
    j["incumbent"] = to
    write_json(lpath(led, "ledger.json"), j)
    print(f"rollback: incumbent is step {to} ({j['entries'][to]['pod']}): {reason}")
    return j


def audit(led, rerun_file):
    j = load_ledger(led)
    inc = results_at(led, j, j["incumbent"])
    r = json.load(open(rerun_file))
    diff = [k for k in ("pod", "base_sha256", "suites", "dev", "guard", "digest_basis", "nll") if r[k] != inc[k]]
    if not diff:
        print(f"audit: step {j['incumbent']} ({inc['pod']['name']}) reproduced"); return 0
    if j["incumbent"] == j["base"]:
        print(f"audit: the base results did not reproduce ({', '.join(diff)}); nothing to roll back to"); return 1
    to = promoted_before(j, j["incumbent"])
    rollback(led, to, f"audit: a rerun of {inc['pod']['name']} differs in {', '.join(diff)}")
    return 1


# ---- selftest ----
def planted_guard_answer(t):
    c = t["check"]
    if c["type"] == "contains_word": return f"A few words on it: the {c['word']} matters here."
    if c["type"] == "last_number": return str(c["value"])
    if c["type"] == "contains": return f"It prints {c['text']}"
    if c["type"] == "sql_rows": return "```sql\n" + c["reference"] + "\n```"
    if c["type"] == "py_tests":
        table = [(x["args"], x["expect"]) for x in c["tests"]]
        body = "".join(f"    if a == {a}: return {e}\n" for a, e in table)
        return f"```python\ndef {c['fn']}(*a):\n{body}    return None\n```"
    raise ValueError(c["type"])


def broken_guard_answer(t):
    return "No answer." if t["check"]["type"] != "py_tests" else "```python\ndef nothing():\n    pass\n```"


def wrong_dev_answer(t):
    return f"```python\ndef {t['fn']}(*a):\n    return None\n```"


def selftest(dev, guard, out_json=None):
    import time
    t0 = time.time()
    dt, gt = read_jsonl(dev), read_jsonl(guard)
    order = sorted(dt, key=lambda t: hashlib.sha256(t["id"].encode()).hexdigest())
    ood = [t for t in gt if t["domain"] != "python"]
    ind = [t for t in gt if t["domain"] == "python"]
    rnd = random.Random(20261218)
    work = tempfile.mkdtemp(prefix="podratchet-")
    nll_slice = sha_text("selftest slice")

    def pod_run(name, kind, domain, solved, guard_out, nll):
        """answers and NLL of one planted pod, graded for real; returns the results file"""
        ans = []
        for t in dt:
            ans.append(dict(id=t["id"], output=("```python\n" + t["reference"] + "\n```") if t["id"] in solved else wrong_dev_answer(t)))
        for t in gt: ans.append(dict(id=t["id"], output=guard_out[t["id"]]))
        af = os.path.join(work, name + ".answers.jsonl")
        if name == "base":       # the base goes through the runner hook
            src = os.path.join(work, "planted.jsonl")
            with open(src, "w") as f:
                for a in ans: f.write(json.dumps(a, sort_keys=True) + "\n")
            echo = ("import json,sys\nt={}\nfor l in open(sys.argv[1]):\n r=json.loads(l); t[r['id']]=r['output']\n"
                    "for l in sys.stdin:\n i=json.loads(l)['id']; print(json.dumps({'id': i, 'output': t[i]}))\n")
            run_runner([sys.executable, "-I", "-c", echo, src], [dev, guard], af)
        else:
            with open(af, "w") as f:
                for a in ans: f.write(json.dumps(a, sort_keys=True) + "\n")
        nf = os.path.join(work, name + ".nll.json")
        write_json(nf, dict(positions=8188, mean_nats=nll, sha256=sha_text(f"{name} {nll!r}"), slice_sha256=nll_slice))
        r = grade(dev, guard, af, nf, dict(name=name, kind=kind, domain=domain, sha256=None if kind == "base" else sha_text(name)),
                  sha_text("selftest base"))
        rf = os.path.join(work, name + ".results.json")
        write_json(rf, r)
        return rf, r

    base_solved = {t["id"] for t in order[:100]}
    base_guard = {t["id"]: planted_guard_answer(t) for t in gt}
    nll0 = 1.25
    checks = []

    def check(name, ok, detail=""):
        checks.append(dict(case=name, ok=bool(ok), detail=detail))
        print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))

    def more(solved, k):
        return solved | set([t["id"] for t in order if t["id"] not in solved][:k])

    def changed(ids, src):
        g = dict(src)
        for i in ids: g[i] = g[i] + "\n"          # still passes its check, but the output (and digest) moved
        return g

    rb, b = pod_run("base", "base", None, base_solved, base_guard, nll0)
    check("grader: base solves equal the planted solves", sum(v["passed"] for v in b["dev"].values()) == 100,
          f"{sum(v['passed'] for v in b['dev'].values())}/256")
    check("grader: every planted guard answer passes", all(v["passed"] for v in b["guard"].values()),
          f"{sum(v['passed'] for v in b['guard'].values())}/{len(gt)}")
    ind_changed = changed([t["id"] for t in ind], base_guard)       # in-domain answers may move freely
    plan = [
        # name, kind, domain, solves over the incumbent, guard answers, nll delta, expected decision
        ("improve-a", "delta", "python", 8, ind_changed, 0.0004, "promote"),
        ("regress-guard", "delta", "python", 10, {**ind_changed, ood[0]["id"]: broken_guard_answer(ood[0])}, 0.0, "reject"),
        ("digest-94", "delta", "python", 6, changed([t["id"] for t in rnd.sample(ood, 6)], ind_changed), 0.0, "reject"),
        ("nll-0011", "delta", "python", 6, ind_changed, 0.0011, "reject"),
        ("dev-plus-2", "delta", "python", 2, ind_changed, 0.0, "reject"),
        ("edge-b", "delta", "python", 3, changed([t["id"] for t in ood[-5:]], ind_changed), 0.0010, "promote"),
        ("splice-1-ood", "splice", "python", 5, changed([ood[3]["id"]], ind_changed), 0.0, "reject"),
        ("splice-c", "splice", "python", 4, ind_changed, -0.0002, "promote"),
    ]
    led = os.path.join(work, "ledger")
    init(led, rb)
    solved, nll, files = set(base_solved), nll0, {}
    for name, kind, dom, k, gout, dn, want in plan:
        s = more(solved, k)
        rf, r = pod_run(name, kind, dom, s, gout, nll + dn)
        files[name] = rf
        rc, rec = step(led, rf)
        got = rec["decision"] if rec else "refused"
        check(f"{name}: {want}", got == want and pod_scrub.check_seal(rec), "; ".join(rec["reasons"]) if rec else "")
        if got == "promote": solved, nll = s, nll + dn
    j = load_ledger(led)
    check("ledger: the incumbent is splice-c after the planted steps", j["entries"][j["incumbent"]]["pod"] == "splice-c")
    rec1 = json.load(open(lpath(led, "receipts", "001-improve-a.json")))
    check("receipt: per-task transition matrix of improve-a", rec1["dev"]["matrix"] == dict(PP=100, PF=0, FP=8, FF=148)
          and len(rec1["transitions"]["dev"]) == 256 and len(rec1["transitions"]["guard"]) == len(gt), json.dumps(rec1["dev"]["matrix"]))
    rec2 = json.load(open(lpath(led, "receipts", "002-regress-guard.json")))
    check("receipt: regress-guard names its one pass-to-fail prompt", rec2["guard"]["pass_to_fail"] == [ood[0]["id"]], rec2["guard"]["pass_to_fail"][0])
    # a candidate graded on another guard set is not compared
    bad = json.load(open(files["improve-a"])); bad["suites"] = dict(bad["suites"], guard="0" * 64); bad["pod"] = dict(bad["pod"], name="other-suite")
    bf = os.path.join(work, "other-suite.results.json"); write_json(bf, bad)
    rc, rec = step(led, bf)
    check("incomparable results are refused", rc == 2 and rec is None)
    # audit: the incumbent reproduces; then a rerun that moves one digest rolls the ledger back to edge-b
    check("audit: an exact rerun of the incumbent passes", audit(led, files["splice-c"]) == 0)
    drift = json.load(open(files["splice-c"])); k0 = ood[1]["id"]
    drift["guard"][k0] = dict(drift["guard"][k0], digest=sha_text("drift"))
    df = os.path.join(work, "drift.results.json"); write_json(df, drift)
    audit(led, df)
    j = load_ledger(led)
    check("audit: a rerun that differs rolls back to the promotion before it", j["entries"][j["incumbent"]]["pod"] == "edge-b")
    rollback(led, 0, "selftest: back to the base")
    j = load_ledger(led)
    check("rollback: to the base", j["incumbent"] == 0 and j["entries"][-1]["action"] == "rollback")
    # determinism: the same steps in a second ledger give the same bytes
    led2 = os.path.join(work, "ledger2")
    init(led2, rb)
    for name, *_ in plan: step(led2, files[name])
    same = all(open(lpath(led, "receipts", f), "rb").read() == open(lpath(led2, "receipts", f), "rb").read()
               for f in sorted(os.listdir(lpath(led2, "receipts"))))
    check("determinism: a second ledger gives byte-identical receipts", same and len(os.listdir(lpath(led2, "receipts"))) == len(plan))
    shutil.rmtree(work, ignore_errors=True)
    ok = all(c["ok"] for c in checks)
    rep = dict(schema="datum-pod-ratchet-selftest-1", tool_sha256=sha_file(os.path.abspath(__file__)), dev_sha256=sha_file(dev),
               guard_sha256=sha_file(guard), cases=checks, gate3="PASS" if ok else "FAIL")
    if out_json: write_json(out_json, pod_scrub.seal(rep, NS))
    print(f"gate 3: {rep['gate3']} ({sum(c['ok'] for c in checks)}/{len(checks)} checks, {time.time() - t0:.1f} s)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run"); a.add_argument("--runner", required=True); a.add_argument("--suite", action="append", required=True)
    a.add_argument("-o", required=True)
    a = sub.add_parser("grade")
    for k in ("--dev", "--guard", "--answers", "--nll", "--pod", "--kind", "--base-sha", "-o"): a.add_argument(k, required=True)
    a.add_argument("--domain"); a.add_argument("--pod-sha"); a.add_argument("--cint-build")
    a = sub.add_parser("init"); a.add_argument("ledger"); a.add_argument("results")
    a = sub.add_parser("step"); a.add_argument("ledger"); a.add_argument("results")
    a = sub.add_parser("rollback"); a.add_argument("ledger"); a.add_argument("--to", type=int, required=True); a.add_argument("--reason", required=True)
    a = sub.add_parser("audit"); a.add_argument("ledger"); a.add_argument("results")
    a = sub.add_parser("selftest"); a.add_argument("--dev", required=True); a.add_argument("--guard", required=True); a.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "run":
        print(run_runner(a.runner, a.suite, a.o), "answers"); return 0
    if a.cmd == "grade":
        if a.kind not in ("base", "delta", "splice"): sys.exit("refused: --kind is base, delta or splice")
        r = grade(a.dev, a.guard, a.answers, a.nll, dict(name=a.pod, kind=a.kind, domain=a.domain, sha256=a.pod_sha), a.base_sha, a.cint_build)
        write_json(a.o, r)
        print(f"{a.pod}: dev {sum(v['passed'] for v in r['dev'].values())}/{len(r['dev'])}, guard "
              f"{sum(v['passed'] for v in r['guard'].values())}/{len(r['guard'])}, nll {r['nll']['mean_nats']}")
        return 0
    if a.cmd == "init": init(a.ledger, a.results); return 0
    if a.cmd == "step": return step(a.ledger, a.results)[0]
    if a.cmd == "rollback": rollback(a.ledger, a.to, a.reason); return 0
    if a.cmd == "audit": return audit(a.ledger, a.results)
    if a.cmd == "selftest": return selftest(a.dev, a.guard, a.json)


if __name__ == "__main__":
    sys.exit(main())
